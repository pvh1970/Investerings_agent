"""
Rike fundamentaldata via FMP (Financial Modeling Prep) gjennom OpenBB.
Prøver FMP først (hvis FMP_API_KEY er satt), faller tilbake til yfinance.

Ny data sammenlignet med yfinance alene:
  - EV/EBITDA, PEG ratio, Price/Book (mer presist fra FMP)
  - Omsetningsvekst YoY (beregnet fra resultatregnskap)
  - EBITDA-margin
  - Analytiker-konsensus: måkurs og anbefaling
  - ROA (Return on Assets)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from openbb import obb as _obb
    _OPENBB_AVAILABLE = True
except ImportError:
    _obb = None  # type: ignore[assignment]
    _OPENBB_AVAILABLE = False

# Cache: ticker → (RichFundamentals | None, hent-tidspunkt)
_cache: Dict[str, Tuple[Optional["RichFundamentals"], datetime]] = {}
_CACHE_TTL_SECONDS = 6 * 3600  # 6 timer


@dataclass
class RichFundamentals:
    ticker: str
    company_name: str
    sector: str
    currency: str

    # Verdsettelse
    pe_trailing: Optional[float] = None
    pe_forward: Optional[float] = None
    peg_ratio: Optional[float] = None
    price_to_book: Optional[float] = None
    ev_ebitda: Optional[float] = None

    # Inntjening og vekst
    eps: Optional[float] = None
    eps_growth: Optional[float] = None
    revenue_growth: Optional[float] = None
    ebitda_margin: Optional[float] = None

    # Kontantstrøm og kapitalstruktur
    debt_to_equity: Optional[float] = None

    # Lønnsomhet
    profit_margin: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None

    # Dividende og kurs
    dividend_yield: Optional[float] = None
    current_price: Optional[float] = None
    fifty_two_week_high: Optional[float] = None
    fifty_two_week_low: Optional[float] = None

    # Analytiker-konsensus
    analyst_target_price: Optional[float] = None
    analyst_recommendation: Optional[str] = None
    analyst_count: Optional[int] = None

    source: str = "yfinance"
    fetched_at: datetime = field(default_factory=datetime.now)


def _cache_valid(ticker: str) -> bool:
    if ticker not in _cache:
        return False
    _, ts = _cache[ticker]
    return (datetime.now() - ts).total_seconds() < _CACHE_TTL_SECONDS


def _fmp_fundamentals(ticker: str) -> Optional[RichFundamentals]:
    """Hent FMP-data via OpenBB. Returnerer None ved feil eller manglende nøkkel."""
    if not _OPENBB_AVAILABLE:
        return None

    fmp_key = os.getenv("FMP_API_KEY") or os.getenv("OPENBB_FMP_API_KEY")
    if not fmp_key:
        return None

    try:
        _obb.user.credentials.fmp_api_key = fmp_key  # type: ignore[union-attr]
    except Exception:
        return None

    try:
        profile_res = _obb.equity.profile(ticker, provider="fmp")  # type: ignore[union-attr]
        if not profile_res.results:
            return None
        profile = profile_res.results[0]
    except Exception as e:
        logger.debug("FMP profil feil for %s: %s", ticker, e)
        return None

    # Finansielle nøkkeltall — FMP bruker andre feltnavn enn OpenBB-standard
    ratios = None
    try:
        ratios_res = _obb.equity.fundamental.ratios(  # type: ignore[union-attr]
            ticker, provider="fmp", period="annual", limit=1
        )
        ratios = ratios_res.results[0] if ratios_res.results else None
    except Exception as e:
        logger.debug("FMP ratios feil for %s: %s", ticker, e)

    # Nøkkeltall (ROE, ROA, EV/EBITDA) fra metrics-endepunkt
    metrics = None
    try:
        metrics_res = _obb.equity.fundamental.metrics(  # type: ignore[union-attr]
            ticker, provider="fmp", period="annual", limit=1
        )
        metrics = metrics_res.results[0] if metrics_res.results else None
    except Exception as e:
        logger.debug("FMP metrics feil for %s: %s", ticker, e)

    # Analytiker-konsensus
    est = None
    try:
        est_res = _obb.equity.estimates.consensus(ticker, provider="fmp")  # type: ignore[union-attr]
        est = est_res.results[0] if est_res.results else None
    except Exception as e:
        logger.debug("FMP estimates feil for %s: %s", ticker, e)

    # Omsetningsvekst fra resultatregnskap
    revenue_growth: Optional[float] = None
    try:
        income_res = _obb.equity.fundamental.income(  # type: ignore[union-attr]
            ticker, provider="fmp", period="annual", limit=2
        )
        incomes = income_res.results if income_res.results else []
        if len(incomes) >= 2:
            rev_new = getattr(incomes[0], "revenue", None)
            rev_old = getattr(incomes[1], "revenue", None)
            if rev_new and rev_old and rev_old != 0:
                revenue_growth = (rev_new - rev_old) / abs(rev_old)
    except Exception as e:
        logger.debug("FMP income feil for %s: %s", ticker, e)

    # FMP gir ikke finansielle nøkkeltall for ikke-US aksjer i gratis tier.
    # Returnerer None slik at fallback til yfinance skjer.
    has_financials = ratios is not None or metrics is not None
    if not has_financials:
        logger.debug("FMP mangler finansdata for %s — faller tilbake til yfinance", ticker)
        return None

    # Feltnavnkartlegging: FMP-felt → vår modell
    # ratios: price_to_earnings (trailing P/E), price_to_earnings_growth (PEG),
    #         enterprise_value_multiple (EV/EBITDA), price_to_book, ebitda_margin,
    #         net_profit_margin, debt_to_equity, dividend_yield
    # metrics: return_on_equity, return_on_assets, ev_to_ebitda
    ev_ebitda = (
        getattr(metrics, "ev_to_ebitda", None)
        or getattr(ratios, "enterprise_value_multiple", None)
    ) if (metrics or ratios) else None

    return RichFundamentals(
        ticker=ticker,
        company_name=getattr(profile, "name", ticker) or ticker,
        sector=getattr(profile, "sector", "Ukjent") or "Ukjent",
        currency=getattr(profile, "currency", "NOK") or "NOK",

        pe_trailing=getattr(ratios, "price_to_earnings", None) if ratios else None,
        pe_forward=None,
        peg_ratio=getattr(ratios, "price_to_earnings_growth", None) if ratios else None,
        price_to_book=getattr(ratios, "price_to_book", None) if ratios else None,
        ev_ebitda=ev_ebitda,

        eps=getattr(profile, "eps", None),
        eps_growth=None,
        revenue_growth=revenue_growth,
        ebitda_margin=getattr(ratios, "ebitda_margin", None) if ratios else None,

        debt_to_equity=getattr(ratios, "debt_to_equity", None) if ratios else None,
        profit_margin=getattr(ratios, "net_profit_margin", None) if ratios else None,
        roe=getattr(metrics, "return_on_equity", None) if metrics else None,
        roa=getattr(metrics, "return_on_assets", None) if metrics else None,

        dividend_yield=getattr(ratios, "dividend_yield", None) if ratios else None,
        current_price=getattr(profile, "last_price", None),
        fifty_two_week_high=getattr(profile, "year_high", None),
        fifty_two_week_low=getattr(profile, "year_low", None),

        analyst_target_price=(
            getattr(est, "target_price", None)
            or getattr(est, "target_mean_price", None)
        ) if est else None,
        analyst_recommendation=(
            getattr(est, "recommendation", None)
            or getattr(est, "recommendation_mean", None)
        ) if est else None,
        analyst_count=getattr(est, "number_analyst_opinions", None) if est else None,

        source="fmp",
    )


def _yfinance_fundamentals(ticker: str) -> Optional[RichFundamentals]:
    """Fallback: grundleggende fundamentaldata direkte fra yfinance."""
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        if not info:
            return None

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        return RichFundamentals(
            ticker=ticker,
            company_name=info.get("longName", ticker),
            sector=info.get("sector", "Ukjent"),
            currency=info.get("currency", "NOK"),

            pe_trailing=info.get("trailingPE"),
            pe_forward=info.get("forwardPE"),
            peg_ratio=info.get("pegRatio"),
            price_to_book=info.get("priceToBook"),

            eps=info.get("trailingEps"),
            eps_growth=info.get("earningsGrowth"),
            revenue_growth=info.get("revenueGrowth"),

            debt_to_equity=info.get("debtToEquity"),
            profit_margin=info.get("profitMargins"),
            roe=info.get("returnOnEquity"),
            roa=info.get("returnOnAssets"),

            dividend_yield=info.get("dividendYield"),
            current_price=price,
            fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
            fifty_two_week_low=info.get("fiftyTwoWeekLow"),

            analyst_target_price=info.get("targetMeanPrice"),
            analyst_recommendation=info.get("recommendationKey"),
            analyst_count=info.get("numberOfAnalystOpinions"),

            source="yfinance",
        )
    except Exception as e:
        logger.warning("yfinance fundamentals feil for %s: %s", ticker, e)
        return None


def get_rich_fundamentals(ticker: str) -> Optional[RichFundamentals]:
    """
    Hent rike fundamentaldata med cache.
    Prøver FMP via OpenBB → fallback til yfinance.
    """
    if _cache_valid(ticker):
        data, _ = _cache[ticker]
        return data

    result = _fmp_fundamentals(ticker) or _yfinance_fundamentals(ticker)
    _cache[ticker] = (result, datetime.now())

    if result:
        logger.debug("Fundamentals for %s hentet fra %s", ticker, result.source)
    return result
