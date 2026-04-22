"""
Makroanalytiker: vurderer det overordnede markedet og sektorer.

Analyserer:
  - OBX-indeksen (^OBX): 50d SMA vs 200d SMA → bull/bear/sideways regime
  - Sektorproxyer (norske ankertickers): relativ styrke per sektor
  - Markedsbredde: andel kandidater over 200d SMA

Returnerer MarketRegime med kelly_multiplier() som RiskManager bruker
for å skalere posisjonsstørrelser.

Alle data fra yfinance — ingen API-nøkkel nødvendig.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import pandas as pd

from data.market_data import MarketDataClient, get_client

logger = logging.getLogger(__name__)


class Regime(str, Enum):
    BULL = "bull"
    SIDEWAYS = "sideways"
    BEAR = "bear"


# Sektorproxyer: representative OBX-tickers per sektor
# Brukes for relativ-styrkeanalyse (pris vs 50d SMA)
_DEFAULT_SECTOR_PROXIES: Dict[str, str] = {
    "Energi":      "EQNR.OL",   # Equinor — dominerer energisektoren
    "Shipping":    "FRO.OL",    # Frontline — stor tankratings-indikator
    "Sjømat":      "MOWI.OL",   # Mowi — lakseprisindikator
    "Finans":      "DNB.OL",    # DNB — Norges største bank
    "Industri":    "NHY.OL",    # Norsk Hydro — industri/aluminium
    "Teknologi":   "ATEA.OL",   # Atea — IT-infrastruktur
}


@dataclass(frozen=True)
class MarketRegime:
    """Markedsregime-analyse som informerer alle kjøp/salg-beslutninger."""
    regime: Regime
    obx_trend_pct: float            # OBX vs 200d SMA (% over/under)
    obx_sma50_vs_sma200: float      # 50d SMA vs 200d SMA (% diff) — golden/death cross
    sector_scores: Dict[str, float] # Relativ styrke per sektor (-1 til +1)
    breadth_pct: float              # % av kandidatunivers over 200d SMA (0–100)
    confidence: float               # 0–1, hvor sikker vi er på regime-vurderingen
    analysis_date: str              # ISO dato for analysen

    def kelly_multiplier(self) -> float:
        """
        Skaler Kelly Criterion-multiplikator basert på markedsregime.
        Brukes av RiskManager.assess_buy() for å justere posisjonsstørrelse.
        """
        if self.regime == Regime.BEAR:
            return 0.5    # Halvparten i bjørnemarked
        elif self.regime == Regime.SIDEWAYS:
            return 0.75   # 75% i sidelengs marked
        return 1.0        # Full størrelse i tyremarked

    def top_sector(self) -> Optional[str]:
        """Returnerer sektoren med høyest relativ styrke, eller None."""
        if not self.sector_scores:
            return None
        return max(self.sector_scores, key=lambda s: self.sector_scores[s])

    def summary(self) -> str:
        """Kort tekstoppsummering for LLM-prompt."""
        top = self.top_sector() or "ukjent"
        return (
            f"Regime: {self.regime.value.upper()} "
            f"(OBX {self.obx_trend_pct:+.1f}% vs 200d SMA, "
            f"bredde {self.breadth_pct:.0f}%, "
            f"top sektor: {top}, "
            f"Kelly-multiplier: {self.kelly_multiplier():.2f}x)"
        )


def _neutral_regime(analysis_date: str) -> MarketRegime:
    """Returnerer et nøytralt regime ved datafeil — ingen hard blokkering."""
    return MarketRegime(
        regime=Regime.SIDEWAYS,
        obx_trend_pct=0.0,
        obx_sma50_vs_sma200=0.0,
        sector_scores={},
        breadth_pct=50.0,
        confidence=0.0,
        analysis_date=analysis_date,
    )


class MacroAnalyst:
    """
    Analyserer makromarkedet for Oslo Børs og nordiske aksjer.

    Inngangspunkt: analyze(candidates) → MarketRegime

    Steg:
      1. OBX-trend: 50d SMA vs 200d SMA (golden/death cross)
      2. Sektorrelativ styrke: pris vs 50d SMA for sektorproxyer
      3. Markedsbredde: % av kandidatunivers over sin 200d SMA
      4. Syntese: kombiner til Regime + confidence
    """

    def __init__(
        self,
        data_client: Optional[MarketDataClient] = None,
        sector_proxies: Optional[Dict[str, str]] = None,
        min_history_days: int = 210,   # Trenger minst 200d + buffer
    ):
        self.client = data_client or get_client()
        self.sector_proxies = sector_proxies or _DEFAULT_SECTOR_PROXIES
        self.min_history_days = min_history_days

    # ------------------------------------------------------------------
    # Primær API
    # ------------------------------------------------------------------

    def analyze(
        self,
        candidates: List[str],
        analysis_date: Optional[str] = None,
    ) -> MarketRegime:
        """
        Analyser markedsregimet.

        Args:
            candidates:    Liste av tickers (brukes til breddeanalyse)
            analysis_date: ISO-dato for analysen (default: i dag)

        Returns:
            MarketRegime med regime-klassifisering, sektor-scores og bredde.
            Returnerer nøytralt regime (SIDEWAYS, confidence=0) ved datafeil.
        """
        from datetime import date
        today = analysis_date or date.today().isoformat()

        try:
            regime, obx_trend_pct, sma50_vs_sma200 = self._check_obx_trend()
        except Exception as e:
            logger.warning("OBX-trend-sjekk feilet: %s — bruker nøytralt regime", e)
            return _neutral_regime(today)

        try:
            sector_scores = self._score_sectors()
        except Exception as e:
            logger.warning("Sektoranalyse feilet: %s — bruker tomme scores", e)
            sector_scores = {}

        try:
            breadth_pct = self._calculate_breadth(candidates)
        except Exception as e:
            logger.warning("Breddeanalyse feilet: %s — bruker 50%%", e)
            breadth_pct = 50.0

        # Syntese av confidence basert på hvor mange signaler som stemmer overens
        confidence = self._calculate_confidence(regime, breadth_pct, sector_scores)

        result = MarketRegime(
            regime=regime,
            obx_trend_pct=round(obx_trend_pct, 2),
            obx_sma50_vs_sma200=round(sma50_vs_sma200, 2),
            sector_scores={k: round(v, 3) for k, v in sector_scores.items()},
            breadth_pct=round(breadth_pct, 1),
            confidence=round(confidence, 2),
            analysis_date=today,
        )
        logger.info("Makroanalyse: %s", result.summary())
        return result

    # ------------------------------------------------------------------
    # OBX-trend
    # ------------------------------------------------------------------

    def _check_obx_trend(self) -> tuple[Regime, float, float]:
        """
        Analyser OBX-indeksen (^OBX).

        Returns:
            (regime, obx_pct_vs_200d, sma50_vs_sma200_pct)

        Regime-regler:
          - BULL:     SMA50 > SMA200 OG pris > SMA200
          - BEAR:     SMA50 < SMA200 OG pris < SMA200
          - SIDEWAYS: alt annet
        """
        df = self.client.get_history("^OBX", period="1y")
        if df is None or len(df) < self.min_history_days // 2:
            logger.warning("For lite OBX-historikk — fallback til nøytralt")
            return Regime.SIDEWAYS, 0.0, 0.0

        close = _get_close(df)
        if close is None or len(close) < 50:
            return Regime.SIDEWAYS, 0.0, 0.0

        sma50 = float(close.rolling(50).mean().iloc[-1])
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
        price = float(close.iloc[-1])

        obx_trend_pct = (price - sma200) / sma200 * 100 if sma200 > 0 else 0.0
        sma50_vs_sma200 = (sma50 - sma200) / sma200 * 100 if sma200 > 0 else 0.0

        if sma50 > sma200 and price > sma200:
            regime = Regime.BULL
        elif sma50 < sma200 and price < sma200:
            regime = Regime.BEAR
        else:
            regime = Regime.SIDEWAYS

        logger.debug(
            "OBX: pris=%.1f, SMA50=%.1f, SMA200=%.1f → %s (%.1f%% vs 200d)",
            price, sma50, sma200, regime.value, obx_trend_pct,
        )
        return regime, obx_trend_pct, sma50_vs_sma200

    # ------------------------------------------------------------------
    # Sektorrelativ styrke
    # ------------------------------------------------------------------

    def _score_sectors(self) -> Dict[str, float]:
        """
        Beregn relativ styrke per sektor.

        Score = (pris - SMA50) / SMA50, klippet til [-1, +1].
        Positiv score = sektor over SMA50 (momentum), negativ = under.
        """
        scores: Dict[str, float] = {}
        for sector, ticker in self.sector_proxies.items():
            score = self._relative_strength(ticker, window=50)
            if score is not None:
                scores[sector] = max(-1.0, min(1.0, score))
        return scores

    def _relative_strength(self, ticker: str, window: int = 50) -> Optional[float]:
        """Pris vs N-dagers SMA, normalisert til prosent."""
        df = self.client.get_history(ticker, period="6mo")
        if df is None or len(df) < window:
            return None
        close = _get_close(df)
        if close is None or len(close) < window:
            return None
        sma = float(close.rolling(window).mean().iloc[-1])
        price = float(close.iloc[-1])
        if sma <= 0:
            return None
        return (price - sma) / sma

    # ------------------------------------------------------------------
    # Markedsbredde
    # ------------------------------------------------------------------

    def _calculate_breadth(self, candidates: List[str]) -> float:
        """
        Beregn andel av kandidatunivers over sin 200d SMA.

        Args:
            candidates: Liste av tickers å sjekke

        Returns:
            Prosent (0–100) av tickers over 200d SMA.
            Returnerer 50.0 (nøytralt) hvis ingen data.
        """
        if not candidates:
            return 50.0

        above = 0
        total = 0

        for ticker in candidates:
            result = self._is_above_200d_sma(ticker)
            if result is not None:
                total += 1
                if result:
                    above += 1

        if total == 0:
            return 50.0

        breadth = (above / total) * 100
        logger.debug("Markedsbredde: %d/%d tickers over 200d SMA (%.0f%%)", above, total, breadth)
        return breadth

    def _is_above_200d_sma(self, ticker: str) -> Optional[bool]:
        """Sjekk om en aksje er over sin 200d SMA. None ved datafeil."""
        df = self.client.get_history(ticker, period="1y")
        if df is None or len(df) < 200:
            return None
        close = _get_close(df)
        if close is None or len(close) < 200:
            return None
        sma200 = float(close.rolling(200).mean().iloc[-1])
        price = float(close.iloc[-1])
        return price > sma200

    # ------------------------------------------------------------------
    # Confidence-beregning
    # ------------------------------------------------------------------

    def _calculate_confidence(
        self,
        regime: Regime,
        breadth_pct: float,
        sector_scores: Dict[str, float],
    ) -> float:
        """
        Beregn confidence (0–1) basert på signal-konsistens.

        Høy confidence når OBX-regime, bredde og sektorsignaler peker samme vei.
        """
        signals: list[float] = []

        # OBX-regime-signal: bull=1, sideways=0.5, bear=0
        if regime == Regime.BULL:
            signals.append(1.0)
        elif regime == Regime.BEAR:
            signals.append(0.0)
        else:
            signals.append(0.5)

        # Bredde-signal: normalisert 0–1
        signals.append(breadth_pct / 100.0)

        # Sektor-snitt: normalisert fra [-1, +1] til [0, 1]
        if sector_scores:
            avg_sector = sum(sector_scores.values()) / len(sector_scores)
            signals.append((avg_sector + 1.0) / 2.0)

        if not signals:
            return 0.5

        # Confidence = avstand fra midten (0.5) → jo mer ensidig, jo høyere
        avg = sum(signals) / len(signals)
        confidence = abs(avg - 0.5) * 2   # 0 = delt, 1 = konsistent
        return confidence


# ------------------------------------------------------------------
# Hjelpefunksjon: hent close-kolonne robust
# ------------------------------------------------------------------

def _get_close(df: pd.DataFrame) -> Optional[pd.Series]:
    """Hent 'close'-kolonnen fra en DataFrame uavhengig av case."""
    cols = {c.lower(): c for c in df.columns}
    if "close" in cols:
        return df[cols["close"]]
    return None
