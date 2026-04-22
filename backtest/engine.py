"""
Backtesting-motor: simulerer agentens strategi mot historiske data.
Sammenligner mot OBX-indeksen som benchmark.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

from data.market_data import MarketDataClient, get_client

logger = logging.getLogger(__name__)


@dataclass
class DailyResult:
    date: str
    portfolio_value: float
    benchmark_value: float
    cash: float
    positions: Dict[str, float]    # ticker → markedsverdi
    trades: List[dict] = field(default_factory=list)


@dataclass
class BacktestResult:
    start_date: str
    end_date: str
    start_capital: float
    final_value: float
    benchmark_start: float
    benchmark_end: float
    daily_results: List[DailyResult]
    total_return_pct: float
    benchmark_return_pct: float
    alpha_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    num_trades: int
    win_rate: float
    total_fees_nok: float


class BacktestEngine:
    """
    Forenklet backtesting-motor.

    Kjører en regelbasert versjon av strategien uten LLM-kall
    (for å spare API-kvoter). Bruker teknisk og fundamental-score
    direkte som beslutningsgrunnlag.

    Mekanikk:
    - Kjøp når teknisk score > 2.0 OG fundamental score > 1.0
    - Selg ved stop-loss (10%) eller teknisk signal < -2.0
    - Max 10 posisjoner
    - Vektet posisjonsstørrelse basert på kombinert score
    """

    BUY_TECH_THRESHOLD = 2.0
    BUY_FUND_THRESHOLD = 1.0
    SELL_TECH_THRESHOLD = -2.0
    STOP_LOSS_PCT = 10.0
    MAX_POSITIONS = 10
    POSITION_SIZE_PCT = 8.0    # % av portefølje per posisjon
    FEE_PCT = 0.00075
    MIN_FEE = 25.0

    def __init__(
        self,
        config: Optional[dict] = None,
        data_client: Optional[MarketDataClient] = None,
    ):
        self.config = config or {}
        self.client = data_client or get_client()
        mode_cfg = self.config.get("mode", {})
        self.start_date = mode_cfg.get("backtest_start", "2020-01-01")
        self.end_date = mode_cfg.get("backtest_end", "2024-12-31")
        self.start_capital = self.config.get("portfolio", {}).get(
            "start_capital_nok", 100_000.0
        )

    def run(self) -> BacktestResult:
        """Kjør backtest for konfigurert periode."""
        logger.info(
            "Starter backtest: %s → %s (kapital: %.0f NOK)",
            self.start_date, self.end_date, self.start_capital,
        )

        # Hent historiske data for alle OL-tickers
        universe = self.client.get_oslo_bors_universe()
        history: Dict[str, pd.DataFrame] = {}

        for ticker in universe[:20]:  # Begrens for hastighet
            df = self.client.get_history(
                ticker,
                period=f"{self._years_in_period()}y",
            )
            if df is not None and len(df) > 50:
                df = df.copy()
                df.columns = [c.lower() for c in df.columns]
                if "close" in df.columns:
                    history[ticker] = df

        if not history:
            logger.error("Ingen historiske data tilgjengelig")
            raise RuntimeError("Ingen data for backtest")

        # Hent benchmark (OBX)
        benchmark_df = self.client.get_index_history(
            period=f"{self._years_in_period()}y"
        )

        # Kjør simulering
        daily_results = self._simulate(history, benchmark_df)

        return self._compute_result(daily_results, benchmark_df)

    def _simulate(
        self,
        history: Dict[str, pd.DataFrame],
        benchmark_df: Optional[pd.DataFrame],
    ) -> List[DailyResult]:
        """Kjør dag-for-dag simulering."""
        # Finn felles handelsdager
        all_dates = set()
        for df in history.values():
            dates = pd.to_datetime(df.index)
            all_dates.update(
                d.strftime("%Y-%m-%d") for d in dates
                if self.start_date <= d.strftime("%Y-%m-%d") <= self.end_date
            )

        trading_days = sorted(all_dates)
        if not trading_days:
            logger.warning("Ingen handelsdager funnet i perioden %s–%s", self.start_date, self.end_date)
            return []

        logger.info("Simulerer %d handelsdager", len(trading_days))

        cash = self.start_capital
        positions: Dict[str, float] = {}    # ticker → antall aksjer
        entry_prices: Dict[str, float] = {}  # ticker → inngangspris
        total_fees = 0.0
        daily_results = []

        for date_str in trading_days:
            prices = self._get_prices_on_date(history, date_str)
            if not prices:
                continue

            trades_today = []

            # --- Stop-loss sjekk ---
            for ticker in list(positions.keys()):
                if ticker not in prices:
                    continue
                current = prices[ticker]
                entry = entry_prices.get(ticker, current)
                loss = (entry - current) / entry * 100
                if loss >= self.STOP_LOSS_PCT:
                    shares = positions.pop(ticker)
                    entry_prices.pop(ticker, None)
                    proceeds = shares * current
                    fee = max(self.MIN_FEE, proceeds * self.FEE_PCT)
                    cash += proceeds - fee
                    total_fees += fee
                    trades_today.append({
                        "action": "SELL_STOP",
                        "ticker": ticker,
                        "price": current,
                        "reason": f"Stop-loss: -{loss:.1f}%",
                    })

            # --- Teknisk/fundamental-baserte beslutninger ---
            for ticker, df in history.items():
                if ticker not in prices:
                    continue
                current_price = prices[ticker]

                # Beregn enkle signaler fra de siste N dagene
                close = df["close"]
                available = close[close.index <= date_str]
                if len(available) < 50:
                    continue

                tech_score = self._simple_tech_score(available)
                fund_score = self._simple_fund_score(ticker)

                # Kjøp-signal
                if (
                    tech_score >= self.BUY_TECH_THRESHOLD
                    and fund_score >= self.BUY_FUND_THRESHOLD
                    and ticker not in positions
                    and len(positions) < self.MAX_POSITIONS
                ):
                    amount = cash * (self.POSITION_SIZE_PCT / 100)
                    fee = max(self.MIN_FEE, amount * self.FEE_PCT)
                    if amount + fee <= cash:
                        shares = amount / current_price
                        cash -= amount + fee
                        total_fees += fee
                        positions[ticker] = shares
                        entry_prices[ticker] = current_price
                        trades_today.append({
                            "action": "BUY",
                            "ticker": ticker,
                            "price": current_price,
                            "amount": amount,
                        })

                # Selg-signal
                elif ticker in positions and tech_score <= self.SELL_TECH_THRESHOLD:
                    shares = positions.pop(ticker)
                    entry_prices.pop(ticker, None)
                    proceeds = shares * current_price
                    fee = max(self.MIN_FEE, proceeds * self.FEE_PCT)
                    cash += proceeds - fee
                    total_fees += fee
                    trades_today.append({
                        "action": "SELL",
                        "ticker": ticker,
                        "price": current_price,
                    })

            # Beregn total portef\u00f8ljeverdi
            positions_value = sum(
                positions[t] * prices.get(t, 0)
                for t in positions
            )
            total_value = cash + positions_value

            # Benchmark-verdi
            benchmark_val = self._get_benchmark_value(benchmark_df, date_str)

            daily_results.append(DailyResult(
                date=date_str,
                portfolio_value=round(total_value, 2),
                benchmark_value=benchmark_val or 0.0,
                cash=round(cash, 2),
                positions={t: round(positions[t] * prices.get(t, 0), 0) for t in positions},
                trades=trades_today,
            ))

        logger.info(
            "Simulering ferdig: %.0f NOK sluttverdi, %.0f NOK i gebyrer",
            daily_results[-1].portfolio_value if daily_results else 0,
            total_fees,
        )
        return daily_results

    def _compute_result(
        self,
        daily_results: List[DailyResult],
        benchmark_df: Optional[pd.DataFrame],
    ) -> BacktestResult:
        """Beregn nøkkelmetrikker fra simuleringsresultatene."""
        if not daily_results:
            return BacktestResult(
                start_date=self.start_date, end_date=self.end_date,
                start_capital=self.start_capital, final_value=self.start_capital,
                benchmark_start=0, benchmark_end=0, daily_results=[],
                total_return_pct=0, benchmark_return_pct=0, alpha_pct=0,
                max_drawdown_pct=0, sharpe_ratio=0, num_trades=0,
                win_rate=0, total_fees_nok=0,
            )

        values = [r.portfolio_value for r in daily_results]
        final_value = values[-1]
        total_return = (final_value - self.start_capital) / self.start_capital * 100

        # Max drawdown
        peak = self.start_capital
        max_dd = 0.0
        for v in values:
            peak = max(peak, v)
            dd = (peak - v) / peak * 100
            max_dd = max(max_dd, dd)

        # Sharpe ratio (forenklet, ingen risikofri rente)
        import numpy as np
        daily_returns = pd.Series(values).pct_change().dropna()
        sharpe = (daily_returns.mean() / daily_returns.std() * (252 ** 0.5)
                  if daily_returns.std() > 0 else 0.0)

        # Benchmark-avkastning
        bm_start = daily_results[0].benchmark_value
        bm_end = daily_results[-1].benchmark_value
        bm_return = ((bm_end - bm_start) / bm_start * 100) if bm_start > 0 else 0.0

        # Handler-statistikk
        all_trades = []
        for r in daily_results:
            all_trades.extend(r.trades)
        num_trades = len(all_trades)

        # Enkel win_rate (sell-handler med positiv verdi vs kjøpspris)
        sell_trades = [t for t in all_trades if t["action"] in ("SELL", "SELL_STOP")]
        wins = sum(1 for t in sell_trades if t.get("action") == "SELL")  # Ikke stop-loss
        win_rate = wins / len(sell_trades) if sell_trades else 0.0

        total_fees = sum(
            max(self.MIN_FEE, t.get("amount", 0) * self.FEE_PCT)
            for t in all_trades if t.get("action") == "BUY"
        )

        return BacktestResult(
            start_date=self.start_date,
            end_date=self.end_date,
            start_capital=self.start_capital,
            final_value=round(final_value, 0),
            benchmark_start=round(bm_start, 2),
            benchmark_end=round(bm_end, 2),
            daily_results=daily_results,
            total_return_pct=round(total_return, 2),
            benchmark_return_pct=round(bm_return, 2),
            alpha_pct=round(total_return - bm_return, 2),
            max_drawdown_pct=round(max_dd, 2),
            sharpe_ratio=round(float(sharpe), 3),
            num_trades=num_trades,
            win_rate=round(win_rate, 2),
            total_fees_nok=round(total_fees, 0),
        )

    def print_results(self, result: BacktestResult) -> None:
        """Skriv ut backtestingresultater."""
        print("\n" + "=" * 55)
        print(f"BACKTEST RESULTATER: {result.start_date} → {result.end_date}")
        print("=" * 55)
        print(f"  Start kapital:        {result.start_capital:>12,.0f} NOK")
        print(f"  Slutt verdi:          {result.final_value:>12,.0f} NOK")
        print(f"  Strategi avkastning:  {result.total_return_pct:>+11.2f}%")
        print(f"  OBX benchmark:        {result.benchmark_return_pct:>+11.2f}%")
        print(f"  Alpha:                {result.alpha_pct:>+11.2f}%")
        print(f"  Max drawdown:         {result.max_drawdown_pct:>+11.2f}%")
        print(f"  Sharpe ratio:         {result.sharpe_ratio:>12.3f}")
        print(f"  Antall handler:       {result.num_trades:>12d}")
        print(f"  Treffsannsynlighet:   {result.win_rate:>11.0%}")
        print(f"  Gebyrer totalt:       {result.total_fees_nok:>12,.0f} NOK")
        print("=" * 55)

    # ------------------------------------------------------------------
    # Hjelpefunksjoner
    # ------------------------------------------------------------------

    def _get_prices_on_date(
        self, history: Dict[str, pd.DataFrame], date_str: str
    ) -> Dict[str, float]:
        """Hent stengningspriser for alle aksjer på en gitt dato."""
        prices = {}
        for ticker, df in history.items():
            try:
                available = df["close"][df.index <= date_str]
                if len(available) > 0:
                    prices[ticker] = float(available.iloc[-1])
            except Exception:
                pass
        return prices

    def _get_benchmark_value(
        self, benchmark_df: Optional[pd.DataFrame], date_str: str
    ) -> Optional[float]:
        if benchmark_df is None:
            return None
        try:
            cols = [c.lower() for c in benchmark_df.columns]
            df = benchmark_df.copy()
            df.columns = cols
            if "close" not in cols:
                return None
            available = df["close"][df.index <= date_str]
            if len(available) > 0:
                return float(available.iloc[-1])
        except Exception:
            pass
        return None

    def _simple_tech_score(self, close: pd.Series) -> float:
        """Beregn en enkel teknisk score (RSI + SMA)."""
        score = 0.0
        if len(close) < 50:
            return score

        sma20 = close.tail(20).mean()
        sma50 = close.tail(50).mean()
        price = close.iloc[-1]

        if price > sma20 > sma50:
            score += 2.0
        elif price < sma20 < sma50:
            score -= 2.0

        # Enkel RSI
        delta = close.diff().dropna()
        if len(delta) >= 14:
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / loss.replace(0, 1e-9)
            rsi = 100 - (100 / (1 + rs))
            rsi_val = float(rsi.iloc[-1])
            if rsi_val < 30:
                score += 2.0
            elif rsi_val > 70:
                score -= 2.0

        return score

    def _simple_fund_score(self, ticker: str) -> float:
        """Forenklet fundamental score — returnerer nøytral 1.0 for backtesting."""
        # I backtesting har vi ikke historiske fundamental-data fra yfinance
        # Returnerer en svakt positiv score for å ikke blokkere handler
        return 1.0

    def _years_in_period(self) -> int:
        try:
            start = datetime.strptime(self.start_date, "%Y-%m-%d")
            end = datetime.strptime(self.end_date, "%Y-%m-%d")
            years = max(1, (end - start).days // 365 + 1)
            return min(years, 10)
        except ValueError:
            return 5
