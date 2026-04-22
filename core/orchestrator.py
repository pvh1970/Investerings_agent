"""
Orkestrering: koordinerer alle agenter i den daglige kj\u00f8ringsloopen.
Bruker en sekvensbasert workflow (LangGraph-inspirert, men uten krav om LangGraph).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from agents.fundamental_analyst import FundamentalAnalyst, FundamentalSignal
from agents.macro_analyst import MacroAnalyst, MarketRegime, _neutral_regime
from agents.market_scanner import MarketScanner, ScannerCandidate
from agents.portfolio_manager import PortfolioManager, TradeDecision, get_portfolio_manager
from agents.risk_manager import RiskManager, get_risk_manager
from agents.sentiment_analyst import SentimentAnalyst, SentimentSignal
from agents.technical_analyst import TechnicalAnalyst, TechnicalSignal
from core.memory import TradingMemory, TradeRecord, create_memory
from core.portfolio import Portfolio
from data.market_data import MarketDataClient, get_client
from execution.ohlc_fill_simulator import OHLCFillSimulator
from execution.paper_broker import PaperBroker, PendingOrder, OrderStatus
from reports.trade_log import TradeLogger

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    timestamp: str
    mode: str                             # "paper" | "live"
    candidates_scanned: int
    decisions: List[TradeDecision]
    orders_executed: int
    orders_rejected: int
    portfolio_summary: dict
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0


class Orchestrator:
    """
    Koordinerer daglig kj\u00f8ring av investeringsagenten.

    Workflow:
    1. MarketScanner: finn kandidater fra Oslo B\u00f8rs
    2. Per kandidat: teknisk + fundamental + sentiment analyse
    3. RiskManager: assess hvert potensielt kj\u00f8p
    4. PortfolioManager (LLM): ta endelige beslutninger
    5. PaperBroker: utf\u00f8r handler
    6. Memory: logg og l\u00e6r
    7. Stop-loss-sjekk p\u00e5 eksisterende posisjoner
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        broker: Optional[PaperBroker] = None,
        memory: Optional[TradingMemory] = None,
        data_client: Optional[MarketDataClient] = None,
    ):
        self.config = config or {}
        self._start_capital = self.config.get("portfolio", {}).get("start_capital_nok", 100_000.0)

        self.data_client = data_client or get_client()
        self.broker = broker or PaperBroker(start_capital_nok=self._start_capital)
        self.memory = memory or create_memory(
            self.config.get("reports", {}).get("learning_log", "reports/memory.duckdb")
        )
        self.trade_logger = TradeLogger(
            log_path=self.config.get("reports", {}).get("trade_log", "reports/trade_log.json")
        )

        # Agenter
        self.scanner = MarketScanner(data_client=self.data_client)
        self.tech_analyst = TechnicalAnalyst(data_client=self.data_client)
        self.fund_analyst = FundamentalAnalyst(data_client=self.data_client)
        self.sent_analyst = SentimentAnalyst()
        self.macro_analyst = MacroAnalyst(data_client=self.data_client)
        self.risk_manager = get_risk_manager(self.config)
        self.portfolio_manager = get_portfolio_manager(self.config)
        self.fill_simulator = OHLCFillSimulator()

        # Portefølje peak-verdi for drawdown-sporing
        self._peak_value = self._start_capital
        self._peak_prices: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Hoved-kjøring
    # ------------------------------------------------------------------

    def run(self, mode: str = "paper") -> RunResult:
        """
        Kjør en komplett analyse- og handlerunde.
        """
        start_time = time.time()
        timestamp = datetime.now().isoformat()
        errors: List[str] = []

        logger.info("=" * 60)
        logger.info("Investeringsagent kj\u00f8ring — %s (%s)", timestamp[:16], mode.upper())
        logger.info("=" * 60)

        # --- 1. Stop-loss på eksisterende posisjoner ---
        self._check_existing_positions(errors)

        # --- 2. Skann markedet ---
        candidates = self._scan_market(errors)

        if not candidates:
            logger.warning("Ingen kandidater funnet — avslutter")
            return RunResult(
                timestamp=timestamp, mode=mode,
                candidates_scanned=0, decisions=[], orders_executed=0,
                orders_rejected=0,
                portfolio_summary=self.broker.portfolio.summary(),
                errors=errors,
                duration_seconds=round(time.time() - start_time, 1),
            )

        # --- 3. Makroregime ---
        candidate_tickers = [c.ticker for c in candidates]
        market_regime = self._run_macro_analysis(candidate_tickers, timestamp[:10], errors)
        logger.info("Makroregime: %s | Kelly: %.2fx", market_regime.regime.value, market_regime.kelly_multiplier())

        # --- 4. Analyser kandidater ---
        enriched = self._analyze_candidates(candidates, errors)

        # --- 5. Hent porteføljedata ---
        portfolio = self.broker.portfolio
        current_value = portfolio.total_value_nok
        self._peak_value = max(self._peak_value, current_value)

        portfolio_summary = portfolio.summary()
        risk_summary = self.risk_manager.portfolio_risk_summary(
            portfolio=portfolio,
            current_prices={
                t: portfolio.positions[t].current_price_nok
                for t in portfolio.positions
            },
            peak_value=self._peak_value,
        )

        # Sjekk drawdown-grense
        dd_check = self.risk_manager.check_portfolio_drawdown(current_value, self._peak_value)
        if dd_check and "STOPP" in dd_check:
            logger.warning(dd_check)
            errors.append(dd_check)
            return RunResult(
                timestamp=timestamp, mode=mode,
                candidates_scanned=len(candidates),
                decisions=[], orders_executed=0, orders_rejected=0,
                portfolio_summary=portfolio_summary,
                errors=errors,
                duration_seconds=round(time.time() - start_time, 1),
            )

        # --- 5. LLM beslutninger ---
        lessons = self.memory.get_all_lessons()
        decisions = self._make_decisions(
            enriched=enriched,
            portfolio_summary=portfolio_summary,
            risk_summary=risk_summary,
            lessons=lessons,
            errors=errors,
            market_regime=market_regime,
        )

        # --- 6. Utfør godkjente handler ---
        executed, rejected = self._execute_decisions(decisions, portfolio, errors)

        # --- 7. Oppdater peak-priser ---
        self._update_peak_prices()

        # --- 8. Logg og lær ---
        self._log_run(decisions, executed)

        duration = round(time.time() - start_time, 1)
        logger.info(
            "Kj\u00f8ring ferdig: %d handler utf\u00f8rt, %d avvist (%.1fs)",
            executed, rejected, duration,
        )

        return RunResult(
            timestamp=timestamp, mode=mode,
            candidates_scanned=len(candidates),
            decisions=decisions,
            orders_executed=executed,
            orders_rejected=rejected,
            portfolio_summary=self.broker.portfolio.summary(),
            errors=errors,
            duration_seconds=duration,
        )

    # ------------------------------------------------------------------
    # To-fase arkitektur: signal-fase + fill-fase
    # ------------------------------------------------------------------

    def run_signal_phase(
        self,
        mode: str = "paper",
        analysis_date: Optional[str] = None,
    ) -> RunResult:
        """
        Signal-fase (kjøres én gang per dag, f.eks. 08:00 eller kvelden før).

        Genererer kjøps-/salgs-signaler og legger ventende limitordrer i kø.
        Ingen umiddelbar handelsutførelse — ordrer venter på fill-sjekk.
        """
        from datetime import date, timedelta
        start_time = time.time()
        today = analysis_date or date.today().isoformat()
        next_day = (date.fromisoformat(today) + timedelta(days=1)).isoformat()
        timestamp = datetime.now().isoformat()
        errors: List[str] = []

        logger.info("=" * 60)
        logger.info("SIGNAL-FASE — %s", today)
        logger.info("=" * 60)

        self._check_existing_positions(errors)
        candidates = self._scan_market(errors)

        if not candidates:
            logger.warning("Ingen kandidater funnet — avslutter signal-fase")
            return RunResult(
                timestamp=timestamp, mode=mode, candidates_scanned=0,
                decisions=[], orders_executed=0, orders_rejected=0,
                portfolio_summary=self.broker.portfolio.summary(),
                errors=errors, duration_seconds=round(time.time() - start_time, 1),
            )

        candidate_tickers = [c.ticker for c in candidates]
        market_regime = self._run_macro_analysis(candidate_tickers, today, errors)
        kelly_mult = market_regime.kelly_multiplier()
        logger.info("Makroregime: %s | Kelly: %.2fx", market_regime.regime.value, kelly_mult)

        enriched = self._analyze_candidates(candidates, errors)

        portfolio = self.broker.portfolio
        current_value = portfolio.total_value_nok
        self._peak_value = max(self._peak_value, current_value)
        portfolio_summary = portfolio.summary()
        risk_summary = self.risk_manager.portfolio_risk_summary(
            portfolio=portfolio,
            current_prices={t: portfolio.positions[t].current_price_nok for t in portfolio.positions},
            peak_value=self._peak_value,
        )

        dd_check = self.risk_manager.check_portfolio_drawdown(current_value, self._peak_value)
        if dd_check and "STOPP" in dd_check:
            logger.warning(dd_check)
            errors.append(dd_check)
            return RunResult(
                timestamp=timestamp, mode=mode, candidates_scanned=len(candidates),
                decisions=[], orders_executed=0, orders_rejected=0,
                portfolio_summary=portfolio_summary, errors=errors,
                duration_seconds=round(time.time() - start_time, 1),
            )

        lessons = self.memory.get_all_lessons()
        decisions = self._make_decisions(enriched, portfolio_summary, risk_summary, lessons, errors, market_regime)

        queued = self._queue_decisions_as_pending(
            decisions, portfolio, kelly_mult, today, next_day, errors
        )

        self._log_run(decisions, 0)
        duration = round(time.time() - start_time, 1)
        actionable = len([d for d in decisions if d.action in ("BUY", "SELL")])
        logger.info(
            "Signal-fase ferdig: %d beslutninger, %d i kø (%.1fs)",
            len(decisions), queued, duration,
        )

        return RunResult(
            timestamp=timestamp, mode=mode,
            candidates_scanned=len(candidates),
            decisions=decisions,
            orders_executed=0,
            orders_rejected=actionable - queued,
            portfolio_summary=self.broker.portfolio.summary(),
            errors=errors,
            duration_seconds=duration,
        )

    def run_fill_phase(
        self,
        trade_date: Optional[str] = None,
        mode: str = "paper",
    ) -> RunResult:
        """
        Fill-fase (kjøres etter børsslutt, f.eks. 17:30).

        Henter OHLC-data for handelsdagen og sjekker om ventende limitordrer
        ble fylt. Fylt ordrer utføres i porteføljen.
        """
        from datetime import date
        start_time = time.time()
        today = trade_date or date.today().isoformat()
        timestamp = datetime.now().isoformat()
        errors: List[str] = []

        logger.info("=" * 60)
        logger.info("FILL-FASE — %s", today)
        logger.info("=" * 60)

        self.broker.expire_pending_orders(today)
        pending = self.broker.get_pending_orders()

        if not pending:
            logger.info("Ingen ventende ordrer å sjekke")
            return RunResult(
                timestamp=timestamp, mode=mode, candidates_scanned=0,
                decisions=[], orders_executed=0, orders_rejected=0,
                portfolio_summary=self.broker.portfolio.summary(),
                errors=errors, duration_seconds=round(time.time() - start_time, 1),
            )

        executed = 0
        not_filled = 0

        for po in pending:
            ohlc = self.fill_simulator.fetch_day_ohlc(po.ticker, today)
            if ohlc is None:
                logger.warning("Ingen OHLC for %s på %s — ordren forblir pending", po.ticker, today)
                not_filled += 1
                continue

            if po.action == "BUY":
                result = self.fill_simulator.check_buy_fill(
                    po.ticker, today, po.shares, po.limit_price, ohlc
                )
                if result.filled:
                    order = self.broker.buy(
                        ticker=po.ticker,
                        amount_nok=po.amount_nok,
                        price_nok=result.fill_price,
                        reasoning=f"[Limit fill @ {result.fill_price:.2f}] {po.reasoning}",
                    )
                    if order.status == OrderStatus.FILLED:
                        self.broker.remove_pending_order(po.ticker, "BUY")
                        self._record_trade_in_memory_from_pending(po, order)
                        executed += 1
                        logger.info("BUY fylt: %s @ %.2f NOK", po.ticker, result.fill_price)
                    else:
                        errors.append(f"BUY markedsfylt men megler avviste: {po.ticker}")
                        not_filled += 1
                else:
                    logger.debug(
                        "BUY ikke fylt: %s (limit %.2f, dagets low %.2f)",
                        po.ticker, po.limit_price, ohlc.get("low", 0),
                    )
                    not_filled += 1

            elif po.action == "SELL":
                result = self.fill_simulator.check_sell_fill(
                    po.ticker, today, po.shares, po.limit_price, ohlc
                )
                if result.filled:
                    order = self.broker.sell(
                        ticker=po.ticker,
                        price_nok=result.fill_price,
                        reasoning=f"[Limit fill @ {result.fill_price:.2f}] {po.reasoning}",
                        sell_all=True,
                    )
                    if order.status == OrderStatus.FILLED:
                        self.broker.remove_pending_order(po.ticker, "SELL")
                        self._record_trade_in_memory_from_pending(po, order)
                        executed += 1
                        logger.info("SELL fylt: %s @ %.2f NOK", po.ticker, result.fill_price)
                    else:
                        errors.append(f"SELL markedsfylt men megler avviste: {po.ticker}")
                        not_filled += 1
                else:
                    logger.debug(
                        "SELL ikke fylt: %s (limit %.2f, dagets high %.2f)",
                        po.ticker, po.limit_price, ohlc.get("high", 0),
                    )
                    not_filled += 1

        self._update_peak_prices()
        duration = round(time.time() - start_time, 1)
        logger.info("Fill-fase ferdig: %d fylt, %d ikke fylt (%.1fs)", executed, not_filled, duration)

        return RunResult(
            timestamp=timestamp, mode=mode,
            candidates_scanned=0,
            decisions=[],
            orders_executed=executed,
            orders_rejected=not_filled,
            portfolio_summary=self.broker.portfolio.summary(),
            errors=errors,
            duration_seconds=duration,
        )

    # ------------------------------------------------------------------
    # Interne steg
    # ------------------------------------------------------------------

    def _check_existing_positions(self, errors: List[str]) -> None:
        """Sjekk stop-loss på alle eksisterende posisjoner."""
        portfolio = self.broker.portfolio
        if not portfolio.positions:
            return

        tickers = list(portfolio.positions.keys())
        prices_raw = self.data_client.get_bulk_quotes(tickers, delay_seconds=0.2)
        prices = {t: q.price for t, q in prices_raw.items()}

        # Oppdater markedsverdier
        self.broker.update_prices(prices)

        # Sjekk stop-loss og trailing stop
        triggers = self.risk_manager.check_stop_losses(
            portfolio=portfolio,
            current_prices=prices,
            peak_prices=self._peak_prices,
        )

        for ticker, reason, price in triggers:
            logger.warning("STOP-LOSS: %s — %s", ticker, reason)
            order = self.broker.sell(
                ticker=ticker,
                price_nok=price,
                reasoning=f"Automatisk stop-loss: {reason}",
                sell_all=True,
            )
            if order.status == OrderStatus.FILLED:
                self.trade_logger.log_stop_loss(ticker, reason, order)
                logger.info("SOLGT (stop-loss) %s @ %.2f NOK", ticker, price)
            else:
                errors.append(f"Stop-loss salg feilet for {ticker}")

    def _scan_market(self, errors: List[str]) -> List[ScannerCandidate]:
        """Skann Oslo Børs for interessante kandidater."""
        try:
            candidates = self.scanner.scan()
            logger.info("Scanner: %d kandidater funnet", len(candidates))

            # Filtrer mot eksisterende posisjoner (inkluder alltid de vi eier)
            existing = list(self.broker.portfolio.positions.keys())
            max_new = self.config.get("scanner", {}).get("max_candidates", 30)
            filtered = self.scanner.filter_by_existing_positions(
                candidates, existing, max_new=max_new
            )
            return filtered
        except Exception as e:
            errors.append(f"Scanner feil: {str(e)[:100]}")
            logger.error("Scanner feil: %s", e)
            return []

    def _analyze_candidates(
        self, candidates: List[ScannerCandidate], errors: List[str]
    ) -> List[dict]:
        """Analyser kandidater med alle agenter."""
        enriched = []
        for c in candidates:
            ticker = c.ticker
            try:
                tech: Optional[TechnicalSignal] = self.tech_analyst.analyze(ticker)
                time.sleep(0.05)
                fund: Optional[FundamentalSignal] = self.fund_analyst.analyze(ticker)
                time.sleep(0.05)

                # Sentiment er tregere (nettskraping) — kjør kun hvis enabled
                sent: Optional[SentimentSignal] = None
                if self.config.get("sentiment", {}).get("enabled", True):
                    sent = self.sent_analyst.analyze(ticker)
                    time.sleep(0.1)

                enriched.append({
                    "ticker": ticker,
                    "name": c.name,
                    "price_nok": c.price_nok,
                    "change_pct_1d": c.change_pct_1d,
                    "volume_mnok": round(c.volume_nok / 1_000_000, 1),
                    "sector": c.sector,
                    "scan_score": c.scan_score,
                    "technical": self.tech_analyst.to_dict(tech) if tech else {},
                    "fundamental": self.fund_analyst.to_dict(fund) if fund else {},
                    "sentiment": self.sent_analyst.to_dict(sent) if sent else {},
                    "_tech_score": tech.raw_score if tech else 0.0,
                    "_fund_score": fund.raw_score if fund else 0.0,
                    "_sent_score": sent.score if sent else 0.0,
                })
                logger.debug(
                    "Analysert %s: tech=%s, fund=%s, sent=%s",
                    ticker,
                    tech.signal if tech else "N/A",
                    fund.signal if fund else "N/A",
                    sent.signal if sent else "N/A",
                )
            except Exception as e:
                errors.append(f"Analyse feil for {ticker}: {str(e)[:80]}")
                logger.error("Analyse feil for %s: %s", ticker, e)

        return enriched

    def _make_decisions(
        self,
        enriched: List[dict],
        portfolio_summary: dict,
        risk_summary: dict,
        lessons: List[str],
        errors: List[str],
        market_regime=None,
    ) -> List[TradeDecision]:
        """La LLM ta beslutninger for alle kandidater."""
        decisions = []
        for item in enriched:
            try:
                decision = self.portfolio_manager.decide(
                    ticker=item["ticker"],
                    current_price=item["price_nok"],
                    technical_data=item["technical"],
                    fundamental_data=item["fundamental"],
                    sentiment_data=item["sentiment"],
                    portfolio_summary=portfolio_summary,
                    risk_summary=risk_summary,
                    lessons_learned=lessons,
                    market_regime=market_regime,
                )
                decisions.append(decision)
            except Exception as e:
                errors.append(f"LLM beslutning feil for {item['ticker']}: {str(e)[:80]}")
                logger.error("LLM feil for %s: %s", item["ticker"], e)

        return decisions

    def _execute_decisions(
        self,
        decisions: List[TradeDecision],
        portfolio: Portfolio,
        errors: List[str],
    ) -> tuple[int, int]:
        """Utfør godkjente handlebeslutninger."""
        executed = 0
        rejected = 0

        for decision in decisions:
            ticker = decision.ticker
            try:
                if decision.action == "BUY":
                    result = self._execute_buy(decision, portfolio, errors)
                    if result:
                        executed += 1
                    else:
                        rejected += 1

                elif decision.action == "SELL":
                    result = self._execute_sell(decision, errors)
                    if result:
                        executed += 1
                    else:
                        rejected += 1

                # HOLD og WATCH krever ingen handling
                elif decision.action in ("HOLD", "WATCH"):
                    logger.debug("%s: %s (konfidens: %.0f%%)",
                                 ticker, decision.action, decision.confidence * 100)

            except Exception as e:
                errors.append(f"Ordre feil for {ticker}: {str(e)[:80]}")
                logger.error("Ordre feil for %s: %s", ticker, e)

        return executed, rejected

    def _execute_buy(
        self, decision: TradeDecision, portfolio: Portfolio, errors: List[str]
    ) -> bool:
        """Gjennomfør et kjøp etter risikovurdering."""
        ticker = decision.ticker

        # Finn nåværende pris
        quote = self.data_client.get_quote(ticker)
        if not quote:
            errors.append(f"Ingen kurs for {ticker}")
            return False

        # Risikovurdering
        risk_assessment = self.risk_manager.assess_buy(
            ticker=ticker,
            current_price=quote.price,
            portfolio=portfolio,
            llm_confidence=decision.confidence,
            technical_score=0.0,
            fundamental_score=0.0,
            sentiment_score=0.0,
        )

        if not risk_assessment.approved:
            logger.info(
                "AVVIST kjøp %s: %s",
                ticker, "; ".join(risk_assessment.reasons)
            )
            return False

        # Beregn beløp (bruk LLM size_pct, kappet til risk managers anbefaling)
        total_value = self.broker.portfolio.total_value_nok
        llm_amount = total_value * (decision.size_pct / 100)
        amount = min(llm_amount, risk_assessment.recommended_amount_nok)
        amount = max(amount, 0)

        if amount < 1000:  # Minimum ordrestørrelse
            logger.info("Beløp for lite for %s: %.0f NOK", ticker, amount)
            return False

        # Utfør ordre
        order = self.broker.buy(
            ticker=ticker,
            amount_nok=amount,
            price_nok=quote.price,
            reasoning=decision.reasoning[:200],
        )

        if order.status == OrderStatus.FILLED:
            self.trade_logger.log_buy(ticker, order, decision)
            self._record_trade_in_memory(ticker, "BUY", order, decision)
            logger.info(
                "KJ\u00d8PT %s: %.0f NOK @ %.2f (konfidens: %.0f%%)",
                ticker, amount, quote.price, decision.confidence * 100,
            )
            return True

        return False

    def _execute_sell(self, decision: TradeDecision, errors: List[str]) -> bool:
        """Gjennomfør et salg."""
        ticker = decision.ticker

        if ticker not in self.broker.portfolio.positions:
            return False

        quote = self.data_client.get_quote(ticker)
        if not quote:
            errors.append(f"Ingen kurs for {ticker} ved salg")
            return False

        order = self.broker.sell(
            ticker=ticker,
            price_nok=quote.price,
            reasoning=decision.reasoning[:200],
            sell_all=True,
        )

        if order.status == OrderStatus.FILLED:
            self.trade_logger.log_sell(ticker, order, decision)
            self._record_trade_in_memory(ticker, "SELL", order, decision)
            logger.info(
                "SOLGT %s @ %.2f NOK | Gevinst: %.0f NOK",
                ticker, quote.price, order.realized_gain_nok,
            )
            return True

        return False

    def _run_macro_analysis(
        self, candidates: List[str], analysis_date: str, errors: List[str]
    ) -> MarketRegime:
        """Kjør makroanalyse — faller tilbake til nøytralt regime ved feil."""
        try:
            return self.macro_analyst.analyze(candidates, analysis_date=analysis_date)
        except Exception as e:
            errors.append(f"Makroanalyse feil: {str(e)[:80]}")
            logger.error("Makroanalyse feil: %s", e)
            return _neutral_regime(analysis_date)

    def _queue_decisions_as_pending(
        self,
        decisions: List[TradeDecision],
        portfolio: Portfolio,
        kelly_multiplier: float,
        created_date: str,
        expires_date: str,
        errors: List[str],
    ) -> int:
        """
        Konverter LLM-beslutninger til ventende limitordrer.

        BUY: limit = nåværende markedspris (fyller om kursen er handlet i dag)
        SELL: limit = nåværende markedspris

        Posisjonsstørrelse skaleres med kelly_multiplier fra makroanalysen.
        """
        queued = 0
        for decision in decisions:
            ticker = decision.ticker
            try:
                if decision.action == "BUY":
                    quote = self.data_client.get_quote(ticker)
                    if not quote:
                        errors.append(f"Ingen kurs for {ticker}")
                        continue

                    risk_assessment = self.risk_manager.assess_buy(
                        ticker=ticker,
                        current_price=quote.price,
                        portfolio=portfolio,
                        llm_confidence=decision.confidence,
                        technical_score=0.0,
                        fundamental_score=0.0,
                        sentiment_score=0.0,
                    )
                    if not risk_assessment.approved:
                        logger.info("AVVIST kø-kjøp %s: %s", ticker, "; ".join(risk_assessment.reasons))
                        continue

                    total_value = portfolio.total_value_nok
                    llm_amount = total_value * (decision.size_pct / 100)
                    amount = min(llm_amount, risk_assessment.recommended_amount_nok) * kelly_multiplier
                    amount = max(amount, 0)

                    if amount < 1000:
                        logger.info("Beløp for lite for kø-kjøp %s: %.0f NOK", ticker, amount)
                        continue

                    shares = amount / quote.price
                    pending = PendingOrder(
                        ticker=ticker,
                        action="BUY",
                        shares=round(shares, 4),
                        limit_price=round(quote.price, 2),
                        amount_nok=round(amount, 2),
                        created_date=created_date,
                        expires_date=expires_date,
                        reasoning=decision.reasoning[:200],
                        confidence=decision.confidence,
                    )
                    self.broker.add_pending_order(pending)
                    queued += 1

                elif decision.action == "SELL":
                    if ticker not in portfolio.positions:
                        continue
                    quote = self.data_client.get_quote(ticker)
                    if not quote:
                        errors.append(f"Ingen kurs for {ticker} ved kø-salg")
                        continue

                    pos = portfolio.positions[ticker]
                    pending = PendingOrder(
                        ticker=ticker,
                        action="SELL",
                        shares=pos.shares,
                        limit_price=round(quote.price, 2),
                        amount_nok=round(pos.shares * quote.price, 2),
                        created_date=created_date,
                        expires_date=expires_date,
                        reasoning=decision.reasoning[:200],
                        confidence=decision.confidence,
                    )
                    self.broker.add_pending_order(pending)
                    queued += 1

            except Exception as e:
                errors.append(f"Kø-feil for {ticker}: {str(e)[:80]}")
                logger.error("Kø-feil for %s: %s", ticker, e)

        return queued

    def _record_trade_in_memory_from_pending(self, po: PendingOrder, order) -> None:
        """Logg en handel som stammer fra en pending ordre."""
        record = TradeRecord(
            trade_id=order.order_id,
            ticker=po.ticker,
            action=po.action,
            shares=order.shares,
            price_nok=order.price_nok,
            amount_nok=order.total_nok,
            fee_nok=order.fee_nok,
            timestamp=order.timestamp.isoformat(),
            reasoning=po.reasoning[:300],
            confidence=po.confidence,
            technical_score=0.0,
            fundamental_score=0.0,
            sentiment_score=0.0,
        )
        self.memory.record_trade(record)

    def _update_peak_prices(self) -> None:
        """Oppdater høyeste priser for trailing stop."""
        for ticker, pos in self.broker.portfolio.positions.items():
            current = pos.current_price_nok
            if ticker not in self._peak_prices or current > self._peak_prices[ticker]:
                self._peak_prices[ticker] = current

    def _record_trade_in_memory(
        self,
        ticker: str,
        action: str,
        order,
        decision: TradeDecision,
    ) -> None:
        """Lagre handel i minnet."""
        record = TradeRecord(
            trade_id=order.order_id,
            ticker=ticker,
            action=action,
            shares=order.shares,
            price_nok=order.price_nok,
            amount_nok=order.total_nok,
            fee_nok=order.fee_nok,
            timestamp=order.timestamp.isoformat(),
            reasoning=decision.reasoning[:300],
            confidence=decision.confidence,
            technical_score=0.0,
            fundamental_score=0.0,
            sentiment_score=0.0,
        )
        self.memory.record_trade(record)

    def _log_run(self, decisions: List[TradeDecision], executed: int) -> None:
        """Logg denne kjøringen."""
        summary = self.broker.performance_summary(start_value=self._start_capital)
        self.trade_logger.log_run_summary(
            decisions=decisions,
            executed=executed,
            performance=summary,
        )

    # ------------------------------------------------------------------
    # Performance-rapportering
    # ------------------------------------------------------------------

    def get_performance(self) -> dict:
        """Hent komplett ytelsesrapport."""
        perf = self.broker.performance_summary(start_value=self._start_capital)
        mem_stats = self.memory.overall_stats()
        portfolio = self.broker.portfolio.summary()

        return {
            "performance": perf,
            "memory_stats": mem_stats,
            "portfolio": portfolio,
            "trade_history": self.broker.get_trade_history(),
        }
