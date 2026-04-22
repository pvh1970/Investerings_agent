"""
Market Scanner: Finner og filtrerer kandidater fra Oslo Børs.
Returnerer en shortlist med de mest interessante aksjene for videre analyse.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.ask_engine import ASKEngine, get_engine
from data.market_data import MarketDataClient, StockQuote, get_client

logger = logging.getLogger(__name__)


@dataclass
class ScannerCandidate:
    ticker: str
    name: str
    price_nok: float
    change_pct_1d: float
    volume_nok: float
    market_cap_nok: Optional[float]
    sector: str
    scan_score: float = 0.0       # Prioriteringsscore (høyere = mer interessant)
    scan_reasons: List[str] = field(default_factory=list)


class MarketScanner:
    """
    Skanner Oslo Børs for kandidater.

    Scorer aksjer basert på:
    - PrisMomentum (nylig bevegelse)
    - Volum-anomalier (uvanlig høy omsetning)
    - Likviditet (nok volum til å handle uten slippage)
    - ASK-compliance (kun EEA)
    """

    def __init__(
        self,
        data_client: Optional[MarketDataClient] = None,
        ask_engine: Optional[ASKEngine] = None,
        min_market_cap_nok: float = 500_000_000,
        min_daily_volume_nok: float = 1_000_000,
        max_candidates: int = 30,
        extra_tickers: Optional[List[str]] = None,
    ):
        self.client = data_client or get_client()
        self.ask_engine = ask_engine or get_engine()
        self.min_market_cap_nok = min_market_cap_nok
        self.min_daily_volume_nok = min_daily_volume_nok
        self.max_candidates = max_candidates
        self.extra_tickers = extra_tickers or []

    def scan(self) -> List[ScannerCandidate]:
        """
        Kjør full skanning. Returnerer sortert liste av kandidater.
        """
        universe = self._get_universe()
        logger.info("Skanner %d aksjer fra Oslo Børs univers...", len(universe))

        quotes = self.client.get_bulk_quotes(universe, delay_seconds=0.1)
        candidates = []

        for ticker, quote in quotes.items():
            candidate = self._evaluate(ticker, quote)
            if candidate:
                candidates.append(candidate)

        # Sorter etter scan_score (høyest først)
        candidates.sort(key=lambda c: c.scan_score, reverse=True)
        top = candidates[: self.max_candidates]

        logger.info(
            "Scanner ferdig: %d kandidater av %d analysert",
            len(top), len(quotes),
        )
        return top

    def _get_universe(self) -> List[str]:
        """Hent og filtrer universet av Oslo Børs-aksjer."""
        base = self.client.get_oslo_bors_universe()
        all_tickers = list(set(base + self.extra_tickers))
        # ASK-filter: kun EEA
        return self.ask_engine.filter_eea_eligible(all_tickers)

    def _evaluate(self, ticker: str, quote: StockQuote) -> Optional[ScannerCandidate]:
        """Score en enkelt aksje. Returner None hvis den ikke er interessant nok."""
        reasons = []
        score = 0.0

        # Beregn volum i NOK
        volume_nok = quote.volume * quote.price

        # --- Likviditetsfilter ---
        if volume_nok < self.min_daily_volume_nok:
            return None  # For illikvid

        if quote.market_cap and quote.market_cap < self.min_market_cap_nok:
            return None  # For liten

        # --- Momentum ---
        abs_change = abs(quote.change_pct)
        if abs_change > 5.0:
            score += 3.0
            reasons.append(f"Sterk bevegelse: {quote.change_pct:+.1f}%")
        elif abs_change > 2.0:
            score += 1.5
            reasons.append(f"Moderat bevegelse: {quote.change_pct:+.1f}%")

        # Positiv retning gir litt ekstra
        if quote.change_pct > 0:
            score += 0.5

        # --- Volum-anomali ---
        # Høy omsetning i NOK signalerer interesse
        if volume_nok > 50_000_000:
            score += 2.0
            reasons.append(f"Høy omsetning: {volume_nok/1e6:.0f}M NOK")
        elif volume_nok > 10_000_000:
            score += 1.0

        # --- Grunnleggende likviditetsscore ---
        score += min(2.0, volume_nok / 10_000_000)

        # Hent sektor fra univers-konfigurasjonen (enkel mapping)
        sector = _ticker_to_sector(ticker)

        return ScannerCandidate(
            ticker=ticker,
            name=ticker.split(".")[0],
            price_nok=quote.price,
            change_pct_1d=quote.change_pct,
            volume_nok=volume_nok,
            market_cap_nok=quote.market_cap,
            sector=sector,
            scan_score=score,
            scan_reasons=reasons,
        )

    def filter_by_existing_positions(
        self,
        candidates: List[ScannerCandidate],
        existing_tickers: List[str],
        max_new: int = 10,
    ) -> List[ScannerCandidate]:
        """
        Filtrer kandidater: ta med eksisterende posisjoner + nye kandidater.
        """
        existing = [c for c in candidates if c.ticker in existing_tickers]
        new_candidates = [c for c in candidates if c.ticker not in existing_tickers]
        return existing + new_candidates[:max_new]

    def to_dict_list(self, candidates: List[ScannerCandidate]) -> List[dict]:
        """Konverter til dict-liste for LLM-input."""
        return [
            {
                "ticker": c.ticker,
                "name": c.name,
                "price_nok": round(c.price_nok, 2),
                "change_pct_1d": round(c.change_pct_1d, 2),
                "volume_mnok": round(c.volume_nok / 1_000_000, 1),
                "market_cap_bnok": round(c.market_cap_nok / 1_000_000_000, 1)
                if c.market_cap_nok
                else None,
                "sector": c.sector,
                "scan_score": round(c.scan_score, 1),
                "scan_reasons": c.scan_reasons,
            }
            for c in candidates
        ]


# --- Sektor-lookup (enkel statisk mapping) ---
_SECTOR_MAP: Dict[str, str] = {
    # Oslo Børs — Energi
    "EQNR": "Energi", "AKRBP": "Energi", "VAR": "Energi", "TGS": "Energi",
    # Oslo Børs — Shipping
    "FRO": "Shipping", "GOGL": "Shipping", "HAFNI": "Shipping",
    "FLNG": "Shipping", "BWLPG": "Shipping", "MPCC": "Shipping",
    # Oslo Børs — Sjømat
    "MOWI": "Sjømat", "SALM": "Sjømat", "LSG": "Sjømat", "BAKKA": "Sjømat",
    # Oslo Børs — Finans
    "DNB": "Finans", "STB": "Finans", "GJF": "Finans",
    # Oslo Børs — Telecom
    "TEL": "Telecom",
    # Oslo Børs — Industri og forsvar
    "NHY": "Industri", "YAR": "Industri", "SCATC": "Industri", "SUBC": "Industri",
    "KOG": "Industri/Forsvar", "ORK": "Forbruker",
    # Oslo Børs — Teknologi
    "ATEA": "Teknologi", "BOUV": "Teknologi",
    "NOD": "Teknologi", "TOM": "Teknologi/Miljø",
    # Oslo Børs — Eiendom
    "BWE": "Eiendom", "ENTRA": "Eiendom",
    # Norden — stabile
    "NOVO-B": "Helse/Pharma", "DSV": "Logistikk",
    "VWS": "Fornybar", "VOLV-B": "Industri", "SAND": "Industri",
    "HEXA-B": "Teknologi", "NESTE": "Fornybar", "KNEBV": "Industri",
    # Norden — vekst
    "EVO": "Teknologi/Gaming", "SINCH": "Teknologi",
    "BETS-B": "Teknologi/Gaming", "SWEC-B": "Industri",
    # Europa — teknologi og halvledere
    "ASML": "Teknologi", "SAP": "Teknologi",
    "IFX": "Teknologi", "ADYEN": "Finans/Fintech", "STMPA": "Teknologi",
    # Europa — industri og forsvar
    "SIE": "Industri", "AIR": "Industri/Forsvar", "SAF": "Industri/Forsvar",
    "SU": "Industri/Teknologi", "TTE": "Energi",
    # Europa — forbruker og luksus
    "MC": "Forbruker/Luksus", "OR": "Forbruker", "RMS": "Forbruker/Luksus",
    # ETFer
    "EUNL": "ETF/Global", "IS3N": "ETF/Vekstmarkeder",
}


def _ticker_to_sector(ticker: str) -> str:
    base = ticker.split(".")[0].upper()
    return _SECTOR_MAP.get(base, "Annet")
