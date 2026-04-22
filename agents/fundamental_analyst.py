"""
Fundamental analytiker: vurderer selskapets finansielle helse.
Fase 2: bruker RichFundamentals (FMP via OpenBB → yfinance fallback) for
rikere data: EV/EBITDA, PEG, omsetningsvekst, EBITDA-margin, analytiker-konsensus.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from data.market_data import MarketDataClient, get_client
from data.openbb_fundamentals import RichFundamentals, get_rich_fundamentals

logger = logging.getLogger(__name__)


@dataclass
class FundamentalSignal:
    ticker: str
    signal: str                      # "BUY" | "SELL" | "HOLD" | "WATCH"
    strength: float                  # 0.0 → 1.0
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    raw_score: float = 0.0
    company_name: str = ""
    sector: str = ""
    data_source: str = "yfinance"


class FundamentalAnalyst:
    """
    Fundamental analyse basert på:
    - P/E, Forward P/E, PEG ratio
    - EV/EBITDA
    - EPS og EPS-vekst
    - Omsetningsvekst
    - EBITDA-margin
    - Dividendeutbytte
    - Gjeld/egenkapital
    - Profittmargin, ROE, ROA
    - 52-ukers posisjon
    - Analytiker-konsensus (målkurs + anbefaling)
    """

    def __init__(
        self,
        data_client: Optional[MarketDataClient] = None,
        max_pe_ratio: float = 30.0,
        min_profit_margin: float = 0.05,
    ) -> None:
        self.client = data_client or get_client()
        self.max_pe_ratio = max_pe_ratio
        self.min_profit_margin = min_profit_margin

    def analyze(self, ticker: str) -> Optional[FundamentalSignal]:
        """Analyser fundamentale nøkkeltall for en aksje."""
        data = get_rich_fundamentals(ticker)
        if not data:
            logger.warning("Ingen fundamental data for %s", ticker)
            return None

        # Krev minst en gyldig prismåling
        has_price_data = any([
            data.pe_trailing, data.eps, data.current_price,
            data.fifty_two_week_high,
        ])
        if not has_price_data:
            logger.warning("Utilstrekkelig fundamental data for %s", ticker)
            return None

        metrics: Dict[str, Optional[float]] = {}
        reasons: List[str] = []
        score = 0.0

        # --- P/E-ratio (trailing) ---
        pe = data.pe_trailing
        fwd_pe = data.pe_forward
        metrics["pe_trailing"] = round(pe, 1) if pe else None
        metrics["pe_forward"] = round(fwd_pe, 1) if fwd_pe else None

        if pe:
            if pe < 10:
                score += 2.0
                reasons.append(f"Lav P/E: {pe:.1f} (billig verdsettelse)")
            elif pe < self.max_pe_ratio:
                score += 1.0
                reasons.append(f"Rimelig P/E: {pe:.1f}")
            else:
                score -= 1.0
                reasons.append(f"Høy P/E: {pe:.1f} (kan være dyrt)")

        if fwd_pe and pe and fwd_pe < pe:
            score += 0.5
            reasons.append(f"Forward P/E ({fwd_pe:.1f}) < trailing ({pe:.1f}) — vekst ventet")

        # --- PEG ratio (ny via FMP) ---
        peg = data.peg_ratio
        metrics["peg_ratio"] = round(peg, 2) if peg else None
        if peg:
            if peg < 0.5:
                score += 2.0
                reasons.append(f"Svært lav PEG: {peg:.2f} (billig relativt til vekst)")
            elif peg < 1.0:
                score += 1.0
                reasons.append(f"Attraktiv PEG: {peg:.2f}")
            elif peg > 2.0:
                score -= 1.0
                reasons.append(f"Høy PEG: {peg:.2f} (dyrt relativt til vekst)")

        # --- EV/EBITDA (ny via FMP) ---
        ev_ebitda = data.ev_ebitda
        metrics["ev_ebitda"] = round(ev_ebitda, 1) if ev_ebitda else None
        if ev_ebitda and ev_ebitda > 0:
            if ev_ebitda < 5:
                score += 2.0
                reasons.append(f"Svært lav EV/EBITDA: {ev_ebitda:.1f}")
            elif ev_ebitda < 10:
                score += 1.0
                reasons.append(f"Lav EV/EBITDA: {ev_ebitda:.1f}")
            elif ev_ebitda > 20:
                score -= 1.5
                reasons.append(f"Høy EV/EBITDA: {ev_ebitda:.1f} (premium verdsettelse)")

        # --- Price-to-Book ---
        pb = data.price_to_book
        metrics["price_to_book"] = round(pb, 2) if pb else None
        if pb:
            if pb < 1.0:
                score += 1.0
                reasons.append(f"Under bokverdi: P/B {pb:.2f}")
            elif pb > 5.0:
                score -= 0.5
                reasons.append(f"Høy P/B: {pb:.2f}")

        # --- EPS ---
        eps = data.eps
        eps_growth = data.eps_growth
        metrics["eps"] = round(eps, 2) if eps else None
        metrics["eps_growth_pct"] = round(eps_growth * 100, 1) if eps_growth else None

        if eps is not None:
            if eps > 0:
                score += 0.5
                reasons.append(f"Positiv EPS: {eps:.2f}")
            elif eps < 0:
                score -= 1.5
                reasons.append(f"Negativ EPS: {eps:.2f} (selskapet taper penger)")

        if eps_growth:
            if eps_growth > 0.15:
                score += 1.5
                reasons.append(f"Sterk EPS-vekst: {eps_growth*100:.0f}%")
            elif eps_growth > 0:
                score += 0.5
                reasons.append(f"Positiv EPS-vekst: {eps_growth*100:.0f}%")
            elif eps_growth < -0.1:
                score -= 1.0
                reasons.append(f"EPS-fall: {eps_growth*100:.0f}%")

        # --- Omsetningsvekst (ny via FMP) ---
        rev_growth = data.revenue_growth
        metrics["revenue_growth_pct"] = round(rev_growth * 100, 1) if rev_growth else None
        if rev_growth:
            if rev_growth > 0.20:
                score += 1.5
                reasons.append(f"Sterk omsetningsvekst: {rev_growth*100:.0f}%")
            elif rev_growth > 0.10:
                score += 1.0
                reasons.append(f"God omsetningsvekst: {rev_growth*100:.0f}%")
            elif rev_growth > 0:
                score += 0.3
                reasons.append(f"Positiv omsetningsvekst: {rev_growth*100:.0f}%")
            elif rev_growth < -0.10:
                score -= 1.5
                reasons.append(f"Fallende omsetning: {rev_growth*100:.0f}%")

        # --- EBITDA-margin (ny via FMP) ---
        ebitda_margin = data.ebitda_margin
        metrics["ebitda_margin_pct"] = round(ebitda_margin * 100, 1) if ebitda_margin else None
        if ebitda_margin:
            if ebitda_margin > 0.30:
                score += 1.0
                reasons.append(f"Høy EBITDA-margin: {ebitda_margin*100:.0f}%")
            elif ebitda_margin > 0.15:
                score += 0.5
                reasons.append(f"God EBITDA-margin: {ebitda_margin*100:.0f}%")
            elif ebitda_margin < 0:
                score -= 1.0
                reasons.append(f"Negativ EBITDA-margin: {ebitda_margin*100:.0f}%")

        # --- Dividende ---
        div_yield = data.dividend_yield
        metrics["dividend_yield_pct"] = round(div_yield * 100, 2) if div_yield else None
        if div_yield:
            if 0.02 <= div_yield <= 0.10:
                score += 0.5
                reasons.append(f"Solid dividende: {div_yield*100:.1f}%")
            elif div_yield > 0.10:
                score += 0.3
                reasons.append(f"Høy dividende: {div_yield*100:.1f}% (sjekk bærekraft)")

        # --- Gjeld / egenkapital ---
        debt_to_eq = data.debt_to_equity
        metrics["debt_to_equity"] = round(debt_to_eq, 1) if debt_to_eq else None
        if debt_to_eq:
            if debt_to_eq < 50:
                score += 1.0
                reasons.append(f"Lav gjeld/egenkapital: {debt_to_eq:.0f}%")
            elif debt_to_eq > 150:
                score -= 1.0
                reasons.append(f"Høy gjeld/egenkapital: {debt_to_eq:.0f}%")

        # --- Profittmargin ---
        margin = data.profit_margin
        metrics["profit_margin_pct"] = round(margin * 100, 1) if margin else None
        if margin:
            if margin > 0.20:
                score += 1.0
                reasons.append(f"Høy profittmargin: {margin*100:.0f}%")
            elif margin > self.min_profit_margin:
                score += 0.5
                reasons.append(f"Positiv profittmargin: {margin*100:.0f}%")
            elif margin < 0:
                score -= 1.5
                reasons.append(f"Negativ profittmargin: {margin*100:.0f}%")

        # --- ROE ---
        roe = data.roe
        metrics["roe_pct"] = round(roe * 100, 1) if roe else None
        if roe:
            if roe > 0.15:
                score += 1.0
                reasons.append(f"Sterk ROE: {roe*100:.0f}%")
            elif roe > 0:
                score += 0.3
            elif roe < 0:
                score -= 0.5
                reasons.append(f"Negativ ROE: {roe*100:.0f}%")

        # --- ROA (ny via FMP/yfinance) ---
        roa = data.roa
        metrics["roa_pct"] = round(roa * 100, 1) if roa else None
        if roa:
            if roa > 0.10:
                score += 0.5
                reasons.append(f"Sterk ROA: {roa*100:.0f}%")
            elif roa < 0:
                score -= 0.3
                reasons.append(f"Negativ ROA: {roa*100:.0f}%")

        # --- 52-ukers posisjon ---
        price = data.current_price
        high_52 = data.fifty_two_week_high
        low_52 = data.fifty_two_week_low
        if price and high_52 and low_52 and high_52 > low_52:
            range_pct = (price - low_52) / (high_52 - low_52) * 100
            metrics["position_in_52w_range_pct"] = round(range_pct, 0)
            if range_pct < 30:
                score += 0.5
                reasons.append(f"Nær 52-ukers bunn ({range_pct:.0f}% av range)")
            elif range_pct > 80:
                score -= 0.3
                reasons.append(f"Nær 52-ukers topp ({range_pct:.0f}% av range)")

        # --- Analytiker-konsensus (ny: inkl. oppsidepotensial) ---
        rec = (data.analyst_recommendation or "").lower()
        target = data.analyst_target_price
        metrics["analyst_recommendation"] = rec if rec else None
        metrics["analyst_target_price"] = round(target, 2) if target else None
        metrics["analyst_count"] = data.analyst_count

        if rec in ("buy", "strong_buy", "outperform", "overweight"):
            score += 0.5
            reasons.append(f"Analytikere anbefaler: {rec.upper()}")
        elif rec in ("sell", "strong_sell", "underperform", "underweight"):
            score -= 0.5
            reasons.append(f"Analytikere selger: {rec.upper()}")

        # Oppsidepotensial vs. analytiker-målkurs
        if target and price and price > 0:
            upside = (target - price) / price
            metrics["analyst_upside_pct"] = round(upside * 100, 1)
            if upside > 0.30:
                score += 1.0
                reasons.append(f"Stor analytiker-oppside: {upside*100:.0f}% til målkurs {target:.0f}")
            elif upside > 0.15:
                score += 0.5
                reasons.append(f"Positiv analytiker-oppside: {upside*100:.0f}% til {target:.0f}")
            elif upside < -0.10:
                score -= 0.5
                reasons.append(f"Analytikere ser nedside: {upside*100:.0f}% fra {target:.0f}")

        signal, strength = self._score_to_signal(score)
        return FundamentalSignal(
            ticker=ticker,
            signal=signal,
            strength=strength,
            metrics=metrics,
            reasons=reasons,
            raw_score=round(score, 2),
            company_name=data.company_name,
            sector=data.sector,
            data_source=data.source,
        )

    def _score_to_signal(self, score: float) -> tuple[str, float]:
        if score >= 4.0:
            return "BUY", min(1.0, score / 10.0)
        elif score >= 2.0:
            return "WATCH", score / 10.0
        elif score <= -3.0:
            return "SELL", min(1.0, abs(score) / 10.0)
        elif score <= -1.0:
            return "WATCH_BEARISH", abs(score) / 10.0
        return "HOLD", 0.5

    def analyze_batch(
        self, tickers: List[str]
    ) -> Dict[str, Optional[FundamentalSignal]]:
        results: Dict[str, Optional[FundamentalSignal]] = {}
        for ticker in tickers:
            try:
                results[ticker] = self.analyze(ticker)
            except Exception as e:
                logger.error("Fundamental analyse feil for %s: %s", ticker, e)
                results[ticker] = None
        return results

    def to_dict(self, signal: FundamentalSignal) -> dict:
        return {
            "ticker": signal.ticker,
            "company": signal.company_name,
            "sector": signal.sector,
            "signal": signal.signal,
            "strength": round(signal.strength, 2),
            "raw_score": signal.raw_score,
            "data_source": signal.data_source,
            "metrics": signal.metrics,
            "reasons": signal.reasons,
        }
