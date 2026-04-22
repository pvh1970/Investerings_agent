"""
OHLC Fill Simulator: sjekker om limit-ordrer ville blitt fylt basert på dagsdata.

Fylle-logikk:
  BUY limit:  fylt hvis dagets LOW  ≤ limit_pris.  Fill-pris = min(open, limit)
  SELL limit: fylt hvis dagets HIGH ≥ limit_pris.  Fill-pris = max(open, limit)

Bruker gratis yfinance OHLC-data — ingen megler-API nødvendig for paper trading.
Designet med Protocol slik at en live megler-implementasjon er drop-in.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal, Optional, Protocol, runtime_checkable

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrderResult:
    """Resultat av fill-sjekk for én limitordre."""
    ticker: str
    order_type: Literal["BUY", "SELL"]
    shares: float
    limit_price: float
    filled: bool
    fill_price: Optional[float]   # None hvis ikke fylt
    fill_date: Optional[str]      # ISO dato (YYYY-MM-DD) hvis fylt


@runtime_checkable
class OrderExecutor(Protocol):
    """
    Abstrakt grensesnitt for ordreeksekusjon.
    OHLCFillSimulator (paper) og fremtidig SaxoBrokerExecutor (live) implementerer begge denne.
    """

    def check_buy_fill(
        self,
        ticker: str,
        fill_date: str,
        shares: float,
        limit_price: float,
        ohlc: dict,
    ) -> OrderResult:
        """Sjekk om en kjøpsordre ville blitt fylt gitt dagets OHLC."""
        ...

    def check_sell_fill(
        self,
        ticker: str,
        fill_date: str,
        shares: float,
        limit_price: float,
        ohlc: dict,
    ) -> OrderResult:
        """Sjekk om en salgsordre ville blitt fylt gitt dagets OHLC."""
        ...


class OHLCFillSimulator:
    """
    Simulerer limit-ordre-fyll ved hjelp av historiske OHLC-data.

    Implementerer OrderExecutor-protokollen.
    """

    # ------------------------------------------------------------------
    # Primær API
    # ------------------------------------------------------------------

    def check_buy_fill(
        self,
        ticker: str,
        fill_date: str,
        shares: float,
        limit_price: float,
        ohlc: dict,
    ) -> OrderResult:
        """
        Sjekk om en BUY-limitordre ville blitt fylt.

        Args:
            ticker:      Aksjeticker, f.eks. "EQNR.OL"
            fill_date:   ISO-dato (YYYY-MM-DD) for handelsdagen
            shares:      Antall aksjer i ordren
            limit_price: Maksimalt kjøpspris (NOK)
            ohlc:        Dict med 'open', 'high', 'low', 'close' (NOK)

        Returns:
            OrderResult: filled=True hvis dagets LOW ≤ limit_price.
                         fill_price = min(open, limit_price) — konservativt estimat.
        """
        low = ohlc.get("low", float("inf"))
        open_price = ohlc.get("open", limit_price)

        if low <= limit_price:
            fill_price = min(open_price, limit_price)
            logger.debug(
                "BUY fylt %s @ %.2f (limit %.2f, dagets low %.2f)",
                ticker, fill_price, limit_price, low,
            )
            return OrderResult(
                ticker=ticker,
                order_type="BUY",
                shares=shares,
                limit_price=limit_price,
                filled=True,
                fill_price=round(fill_price, 4),
                fill_date=fill_date,
            )

        logger.debug(
            "BUY IKKE fylt %s: dagets low %.2f > limit %.2f",
            ticker, low, limit_price,
        )
        return OrderResult(
            ticker=ticker,
            order_type="BUY",
            shares=shares,
            limit_price=limit_price,
            filled=False,
            fill_price=None,
            fill_date=None,
        )

    def check_sell_fill(
        self,
        ticker: str,
        fill_date: str,
        shares: float,
        limit_price: float,
        ohlc: dict,
    ) -> OrderResult:
        """
        Sjekk om en SELL-limitordre ville blitt fylt.

        Args:
            ticker:      Aksjeticker
            fill_date:   ISO-dato for handelsdagen
            shares:      Antall aksjer å selge
            limit_price: Minimalt salgspris (NOK)
            ohlc:        Dict med 'open', 'high', 'low', 'close' (NOK)

        Returns:
            OrderResult: filled=True hvis dagets HIGH ≥ limit_price.
                         fill_price = max(open, limit_price) — optimistisk men realistisk.
        """
        high = ohlc.get("high", float("-inf"))
        open_price = ohlc.get("open", limit_price)

        if high >= limit_price:
            fill_price = max(open_price, limit_price)
            logger.debug(
                "SELL fylt %s @ %.2f (limit %.2f, dagets high %.2f)",
                ticker, fill_price, limit_price, high,
            )
            return OrderResult(
                ticker=ticker,
                order_type="SELL",
                shares=shares,
                limit_price=limit_price,
                filled=True,
                fill_price=round(fill_price, 4),
                fill_date=fill_date,
            )

        logger.debug(
            "SELL IKKE fylt %s: dagets high %.2f < limit %.2f",
            ticker, high, limit_price,
        )
        return OrderResult(
            ticker=ticker,
            order_type="SELL",
            shares=shares,
            limit_price=limit_price,
            filled=False,
            fill_price=None,
            fill_date=None,
        )

    # ------------------------------------------------------------------
    # Datahenting
    # ------------------------------------------------------------------

    def fetch_day_ohlc(self, ticker: str, trade_date: str) -> Optional[dict]:
        """
        Hent OHLC-data for én bestemt handelsdag fra yfinance.

        Args:
            ticker:     Aksjeticker
            trade_date: ISO-dato (YYYY-MM-DD)

        Returns:
            Dict med 'open', 'high', 'low', 'close', 'volume',
            eller None hvis data mangler (helligdag, ukjent ticker, nettverk).
        """
        try:
            day = date.fromisoformat(trade_date)
            end = day + timedelta(days=1)
            df = yf.download(
                ticker,
                start=day.isoformat(),
                end=end.isoformat(),
                interval="1d",
                progress=False,
                auto_adjust=True,
            )
            if df is None or df.empty:
                logger.warning("Ingen OHLC-data for %s på %s", ticker, trade_date)
                return None

            # Flatt multi-level kolonner (oppstår når kun én ticker)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.columns = [c.lower() for c in df.columns]
            row = df.iloc[0]
            return {
                "open":   float(row["open"]),
                "high":   float(row["high"]),
                "low":    float(row["low"]),
                "close":  float(row["close"]),
                "volume": int(row.get("volume", 0)),
            }
        except Exception as e:
            logger.warning("OHLC-feil for %s (%s): %s", ticker, trade_date, e)
            return None

    def fetch_and_check_buy(
        self,
        ticker: str,
        trade_date: str,
        shares: float,
        limit_price: float,
    ) -> OrderResult:
        """
        Kombinerert hjelpemetode: hent OHLC og sjekk BUY-fyll i ett kall.
        Returnerer unfilled OrderResult hvis OHLC-data mangler.
        """
        ohlc = self.fetch_day_ohlc(ticker, trade_date)
        if ohlc is None:
            return OrderResult(
                ticker=ticker,
                order_type="BUY",
                shares=shares,
                limit_price=limit_price,
                filled=False,
                fill_price=None,
                fill_date=None,
            )
        return self.check_buy_fill(ticker, trade_date, shares, limit_price, ohlc)

    def fetch_and_check_sell(
        self,
        ticker: str,
        trade_date: str,
        shares: float,
        limit_price: float,
    ) -> OrderResult:
        """
        Kombinerert hjelpemetode: hent OHLC og sjekk SELL-fyll i ett kall.
        Returnerer unfilled OrderResult hvis OHLC-data mangler.
        """
        ohlc = self.fetch_day_ohlc(ticker, trade_date)
        if ohlc is None:
            return OrderResult(
                ticker=ticker,
                order_type="SELL",
                shares=shares,
                limit_price=limit_price,
                filled=False,
                fill_price=None,
                fill_date=None,
            )
        return self.check_sell_fill(ticker, trade_date, shares, limit_price, ohlc)
