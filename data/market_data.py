"""
Markedsdata-adapter for norske aksjer (Oslo Børs .OL suffix).
Primærkilde: yfinance. Fallback: EODHD.
"""
from __future__ import annotations

import os
import time
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# EEA-eligible investeringsunivers — Oslo Børs + nordiske + europeiske børser
DEFAULT_OL_UNIVERSE = [
    # --- Oslo Børs: Energi ---
    "EQNR.OL", "AKRBP.OL", "VAR.OL", "TGS.OL",
    # --- Oslo Børs: Shipping ---
    "FRO.OL", "HAFNI.OL", "BWLPG.OL", "MPCC.OL",
    # --- Oslo Børs: Sjømat ---
    "MOWI.OL", "SALM.OL", "LSG.OL", "BAKKA.OL",
    # --- Oslo Børs: Finans ---
    "DNB.OL", "STB.OL", "GJF.OL",
    # --- Oslo Børs: Telecom ---
    "TEL.OL",
    # --- Oslo Børs: Industri og forsvar ---
    "NHY.OL", "SCATC.OL", "SUBC.OL",
    "KOG.OL",       # Kongsberg Gruppen — forsvar/maritim tech, #3 på Oslo Børs etter omsetning
    "YAR.OL",       # Yara International — verdens største gjødselprodusent
    "ORK.OL",       # Orkla — defensiv forbruker/merkevarer
    # --- Oslo Børs: Teknologi ---
    "ATEA.OL", "BOUV.OL",
    "NOD.OL",       # Nordic Semiconductor — IoT/Bluetooth-chips, vekstselskap
    "TOM.OL",       # TOMRA Systems — sorteringsteknologi/sirkulærøkonomi
    # --- Oslo Børs: Eiendom og bygg ---
    "ENTRA.OL", "BWE.OL",

    # --- Norden: Stabile storselskaper ---
    "NOVO-B.CO",    # Novo Nordisk — farmasøytisk gigant
    "DSV.CO",       # DSV — global logistikk
    "VWS.CO",       # Vestas — vindenergi
    "VOLV-B.ST",    # Volvo — lastebiler/industri
    "SAND.ST",      # Sandvik — industriverktøy/gruvedrift
    "HEXA-B.ST",    # Hexagon — industri-tech/måling
    "NESTE.HE",     # Neste — fornybar drivstoff
    "KNEBV.HE",     # Kone — heiser, stabil kontantstrøm

    # --- Norden: Vekst og teknologi ---
    "EVO.ST",       # Evolution — B2B live casino, høy vekst
    "SINCH.ST",     # Sinch — sky-kommunikasjon/CPaaS
    "BETS-B.ST",    # Betsson B — online gaming/betting
    "SWEC-B.ST",    # Sweco — ingeniør/konsulent, stabil vekst

    # --- Europa: Teknologi og halvledere ---
    "ASML.AS",      # ASML — litografi-monopol, kritisk for chip-produksjon
    "SAP.DE",       # SAP — enterprise software
    "IFX.DE",       # Infineon — halvledere (bil/industri)
    "ADYEN.AS",     # Adyen — betalingsinfrastruktur (fintech)
    "STMPA.PA",     # STMicroelectronics — halvledere for bil/industri/IoT

    # --- Europa: Industri og forsvar ---
    "SIE.DE",       # Siemens — industri/automatisering
    "AIR.PA",       # Airbus — forsvar og luftfart
    "SAF.PA",       # Safran — motorer og forsvarselektronikk
    "SU.PA",        # Schneider Electric — energistyring/elektrifikering
    "TTE.PA",       # TotalEnergies — energiomstilling

    # --- Europa: Forbruker og luksus ---
    "MC.PA",        # LVMH — luksus, sterk prissetting
    "OR.PA",        # L'Oréal — defensiv forbruker
    "RMS.PA",       # Hermès — premium luksus, høyeste marginer i sektoren

    # --- UCITS ETFer (bred eksponering, ASK-godkjent) ---
    "EUNL.DE",      # iShares MSCI World — global indeks (IE-domisil)
    "IS3N.DE",      # iShares MSCI EM IMI — vekstmarkeder (IE-domisil)
]


@dataclass
class StockQuote:
    ticker: str
    price: float
    prev_close: float
    change_pct: float
    volume: int
    market_cap: Optional[float]
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_valid(self) -> bool:
        return self.price > 0 and self.volume > 0


@dataclass
class StockInfo:
    ticker: str
    name: str
    sector: str
    industry: str
    currency: str
    exchange: str
    market_cap: Optional[float]
    pe_ratio: Optional[float]
    eps: Optional[float]
    dividend_yield: Optional[float]
    fifty_two_week_high: Optional[float]
    fifty_two_week_low: Optional[float]
    country: str = "Norway"


# Valutakode → yfinance FX-par (til NOK)
_CURRENCY_TO_NOK_PAIR: Dict[str, str] = {
    "EUR": "EURNOK=X",
    "SEK": "SEKNOK=X",
    "DKK": "DKKNOK=X",
    "USD": "NOK=X",
    "GBP": "GBPNOK=X",
    "CHF": "CHFNOK=X",
}

# Fallback-kurser (oppdateres ved nettverksfeil)
_FX_FALLBACK: Dict[str, float] = {
    "EUR": 11.7,
    "SEK": 1.05,
    "DKK": 1.57,
    "USD": 10.5,
    "GBP": 13.5,
    "CHF": 12.0,
    "NOK": 1.0,
}


class MarketDataClient:
    """Henter markedsdata for EEA-børsnoterte aksjer via yfinance."""

    _price_cache: Dict[str, tuple[float, datetime]] = {}
    _fx_cache: Dict[str, tuple[float, datetime]] = {}
    CACHE_TTL_SECONDS = 300        # 5 min kurs-cache
    FX_CACHE_TTL_SECONDS = 3600    # 1 time valutakurs-cache

    def _get_nok_rate(self, currency: str) -> float:
        """Hent vekslingskurs til NOK. Caches i 1 time."""
        currency = currency.upper()
        if currency == "NOK":
            return 1.0

        now = datetime.now()
        cached = self._fx_cache.get(currency)
        if cached and (now - cached[1]).total_seconds() < self.FX_CACHE_TTL_SECONDS:
            return cached[0]

        pair = _CURRENCY_TO_NOK_PAIR.get(currency)
        if not pair:
            return _FX_FALLBACK.get(currency, 1.0)

        try:
            hist = yf.Ticker(pair).history(period="2d", interval="1d")
            if not hist.empty:
                rate = float(hist["Close"].iloc[-1])
                self._fx_cache[currency] = (rate, now)
                return rate
        except Exception as e:
            logger.debug("FX-feil for %s: %s — bruker fallback", pair, e)

        return _FX_FALLBACK.get(currency, 1.0)

    def get_quote(self, ticker: str) -> Optional[StockQuote]:
        """Hent siste kurs for en aksje, konvertert til NOK."""
        try:
            t = yf.Ticker(ticker)
            info = t.fast_info
            hist = t.history(period="2d", interval="1d")
            if hist.empty or len(hist) < 1:
                return None

            price_local = float(info.last_price) if hasattr(info, "last_price") and info.last_price else float(hist["Close"].iloc[-1])
            prev_close_local = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else price_local
            change_pct = ((price_local - prev_close_local) / prev_close_local * 100) if prev_close_local > 0 else 0.0
            volume = int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0
            market_cap_local = getattr(info, "market_cap", None)

            # Konverter til NOK
            currency = getattr(info, "currency", "NOK") or "NOK"
            fx_rate = self._get_nok_rate(currency)
            price = price_local * fx_rate
            market_cap = float(market_cap_local) * fx_rate if market_cap_local else None

            return StockQuote(
                ticker=ticker,
                price=price,
                prev_close=prev_close_local * fx_rate,
                change_pct=change_pct,
                volume=volume,
                market_cap=market_cap,
                timestamp=datetime.now(),
            )
        except Exception as e:
            logger.warning("Kunne ikke hente kurs for %s: %s", ticker, e)
            return None

    def get_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> Optional[pd.DataFrame]:
        """
        Hent historiske OHLCV-data.

        Args:
            ticker: f.eks. "EQNR.OL"
            period:  "1mo", "3mo", "6mo", "1y", "2y", "5y"
            interval: "1d", "1wk", "1mo"
        """
        try:
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
            )
            if df.empty:
                logger.warning("Ingen historikk for %s", ticker)
                return None
            df.index = pd.to_datetime(df.index)
            # Flatt kolonnenavn hvis multi-level
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df
        except Exception as e:
            logger.warning("Historikk-feil for %s: %s", ticker, e)
            return None

    def get_info(self, ticker: str) -> Optional[StockInfo]:
        """Hent fundamental info om en aksje."""
        try:
            t = yf.Ticker(ticker)
            info = t.info
            return StockInfo(
                ticker=ticker,
                name=info.get("longName", ticker),
                sector=info.get("sector", "Ukjent"),
                industry=info.get("industry", "Ukjent"),
                currency=info.get("currency", "NOK"),
                exchange=info.get("exchange", "OL"),
                market_cap=info.get("marketCap"),
                pe_ratio=info.get("trailingPE"),
                eps=info.get("trailingEps"),
                dividend_yield=info.get("dividendYield"),
                fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
                fifty_two_week_low=info.get("fiftyTwoWeekLow"),
                country=info.get("country", "Norway"),
            )
        except Exception as e:
            logger.warning("Info-feil for %s: %s", ticker, e)
            return None

    def get_bulk_quotes(
        self, tickers: List[str], delay_seconds: float = 0.2
    ) -> Dict[str, StockQuote]:
        """Hent kurser for flere aksjer med høflighetsdelay."""
        quotes: Dict[str, StockQuote] = {}
        for ticker in tickers:
            quote = self.get_quote(ticker)
            if quote and quote.is_valid:
                quotes[ticker] = quote
            time.sleep(delay_seconds)
        return quotes

    def get_bulk_history(
        self,
        tickers: List[str],
        period: str = "1y",
        interval: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        """
        Effektiv bulk-nedlasting av historikk (én API-kall for alle).
        """
        try:
            raw = yf.download(
                tickers,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
                group_by="ticker",
            )
            if raw.empty:
                return {}

            result: Dict[str, pd.DataFrame] = {}
            if len(tickers) == 1:
                result[tickers[0]] = raw
            else:
                for ticker in tickers:
                    if ticker in raw.columns.get_level_values(0):
                        df = raw[ticker].dropna(how="all")
                        if not df.empty:
                            result[ticker] = df
            return result
        except Exception as e:
            logger.error("Bulk-historikk feil: %s", e)
            return {}

    def get_oslo_bors_universe(self) -> List[str]:
        """Returner listen over kjente Oslo Børs EEA-aksjer."""
        return list(DEFAULT_OL_UNIVERSE)

    def get_index_history(self, period: str = "1y") -> Optional[pd.DataFrame]:
        """
        Hent OBX-indeks historikk som benchmark.
        ^OBX = Oslo Børs Benchmark Index
        """
        return self.get_history("^OBX", period=period)


# Singleton-instans
_client: Optional[MarketDataClient] = None


def get_client() -> MarketDataClient:
    global _client
    if _client is None:
        try:
            from data.openbb_adapter import OpenBBMarketDataClient
            _client = OpenBBMarketDataClient()
            logger.info("OpenBBMarketDataClient initialisert")
        except Exception as e:
            logger.info("OpenBB ikke tilgjengelig (%s) — bruker yfinance direkte", e)
            _client = MarketDataClient()
    return _client
