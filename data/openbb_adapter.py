"""
OpenBB-basert markedsdata-adapter.
Bruker OpenBB Platform som abstraksjonslag — primær: yfinance, fallback: yfinance direkte.
Importeres automatisk av get_client() i market_data.py hvis openbb er installert.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from data.market_data import MarketDataClient, StockInfo, StockQuote

logger = logging.getLogger(__name__)

_PERIOD_TO_DAYS: dict[str, int] = {
    "1d": 1, "5d": 5, "1mo": 30, "3mo": 90,
    "6mo": 180, "1y": 365, "2y": 730, "3y": 1095, "5y": 1825,
}

# Kolonnenavn OpenBB yfinance bruker → hva resten av kodebasen forventer
_COL_MAP = {
    "open": "Open", "high": "High", "low": "Low",
    "close": "Close", "volume": "Volume", "adj_close": "Adj Close",
}

try:
    from openbb import obb as _obb
    _OPENBB_AVAILABLE = True
    logger.debug("OpenBB lastet")
except ImportError:
    _obb = None  # type: ignore[assignment]
    _OPENBB_AVAILABLE = False
    logger.info("openbb ikke installert — OpenBBMarketDataClient vil bruke yfinance direkte")


class OpenBBMarketDataClient(MarketDataClient):
    """
    MarketDataClient med OpenBB som abstraksjonslag.
    Alle metoder faller tilbake til yfinance-direkte (super()) ved feil.
    """

    def __init__(self, provider: str = "yfinance") -> None:
        super().__init__()
        self.provider = provider
        self._init_credentials()

    def _init_credentials(self) -> None:
        if not _OPENBB_AVAILABLE:
            return
        fmp_key = os.getenv("FMP_API_KEY") or os.getenv("OPENBB_FMP_API_KEY")
        if fmp_key:
            try:
                _obb.user.credentials.fmp_api_key = fmp_key  # type: ignore[union-attr]
                logger.info("FMP API-nøkkel registrert i OpenBB")
            except Exception as e:
                logger.debug("FMP-konfig feil: %s", e)

    def _period_to_start_date(self, period: str) -> str:
        days = _PERIOD_TO_DAYS.get(period, 365)
        return (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # get_history — bruker OpenBB, fallback til super()
    # ------------------------------------------------------------------

    def get_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> Optional[pd.DataFrame]:
        if not _OPENBB_AVAILABLE:
            return super().get_history(ticker, period, interval)
        try:
            result = _obb.equity.price.historical(  # type: ignore[union-attr]
                ticker,
                start_date=self._period_to_start_date(period),
                interval=interval,
                provider=self.provider,
            )
            df: pd.DataFrame = result.to_dataframe()
            if df.empty:
                return super().get_history(ticker, period, interval)

            df = df.rename(columns={k: v for k, v in _COL_MAP.items() if k in df.columns})
            df.index = pd.to_datetime(df.index)

            # Fjern multi-level kolonne-index hvis den finnes
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            return df
        except Exception as e:
            logger.debug("OpenBB historikk-feil %s (%s): %s", ticker, self.provider, e)
            return super().get_history(ticker, period, interval)

    # ------------------------------------------------------------------
    # get_quote — bruker OpenBB, fallback til super()
    # ------------------------------------------------------------------

    def get_quote(self, ticker: str) -> Optional[StockQuote]:
        if not _OPENBB_AVAILABLE:
            return super().get_quote(ticker)
        try:
            result = _obb.equity.price.quote(ticker, provider=self.provider)  # type: ignore[union-attr]
            if not result.results:
                return super().get_quote(ticker)

            q = result.results[0]
            price_local = getattr(q, "last_price", None) or getattr(q, "price", None)
            if not price_local:
                return super().get_quote(ticker)

            prev_close = getattr(q, "prev_close", price_local) or price_local
            change_pct = float(getattr(q, "change_percent", 0.0) or 0.0)
            volume = int(getattr(q, "volume", 0) or 0)
            market_cap = getattr(q, "market_cap", None)
            currency = getattr(q, "currency", "NOK") or "NOK"
            fx_rate = self._get_nok_rate(currency)

            return StockQuote(
                ticker=ticker,
                price=float(price_local) * fx_rate,
                prev_close=float(prev_close) * fx_rate,
                change_pct=change_pct,
                volume=volume,
                market_cap=float(market_cap) * fx_rate if market_cap else None,
            )
        except Exception as e:
            logger.debug("OpenBB quote-feil %s: %s", ticker, e)
            return super().get_quote(ticker)

    # ------------------------------------------------------------------
    # get_info — bruker OpenBB, fallback til super()
    # ------------------------------------------------------------------

    def get_info(self, ticker: str) -> Optional[StockInfo]:
        if not _OPENBB_AVAILABLE:
            return super().get_info(ticker)
        try:
            result = _obb.equity.profile(ticker, provider=self.provider)  # type: ignore[union-attr]
            if not result.results:
                return super().get_info(ticker)

            p = result.results[0]
            return StockInfo(
                ticker=ticker,
                name=getattr(p, "name", ticker) or ticker,
                sector=getattr(p, "sector", "Ukjent") or "Ukjent",
                industry=getattr(p, "industry", "Ukjent") or "Ukjent",
                currency=getattr(p, "currency", "NOK") or "NOK",
                exchange=getattr(p, "exchange", "OL") or "OL",
                market_cap=getattr(p, "market_cap", None),
                pe_ratio=getattr(p, "pe_ratio", None),
                eps=getattr(p, "eps", None),
                dividend_yield=getattr(p, "dividend_yield", None),
                fifty_two_week_high=getattr(p, "fifty_two_week_high", None),
                fifty_two_week_low=getattr(p, "fifty_two_week_low", None),
                country=getattr(p, "country", "Norway") or "Norway",
            )
        except Exception as e:
            logger.debug("OpenBB profil-feil %s: %s", ticker, e)
            return super().get_info(ticker)

    # get_bulk_history arves uendret fra MarketDataClient —
    # yfinance sin bulk-nedlasting er raskere enn OpenBB sin iterative tilnærming
