"""
Teknisk analytiker: beregner tekniske indikatorer og genererer signal.
Bruker ta-biblioteket for RSI, MACD, Bollinger Bands, EMA, ATR.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

try:
    from ta.momentum import RSIIndicator
    from ta.trend import MACD, EMAIndicator
    from ta.volatility import BollingerBands, AverageTrueRange
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    logging.getLogger(__name__).warning(
        "ta ikke installert. Kjør: pip install ta"
    )

from data.market_data import MarketDataClient, get_client

logger = logging.getLogger(__name__)


@dataclass
class TechnicalSignal:
    ticker: str
    signal: str              # "BUY" | "SELL" | "HOLD" | "WATCH"
    strength: float          # 0.0 (svakt) → 1.0 (sterkt)
    indicators: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    raw_score: float = 0.0   # -5 til +5 (negativ = bearish)


class TechnicalAnalyst:
    """
    Beregner tekniske indikatorer og genererer signal for én aksje.

    Indikatorer:
    - RSI (14): Overkjøpt/oversolgt
    - MACD (12,26,9): Trendretning og momentum
    - Bollinger Bands (20,2): Prisbånd
    - EMA 50/200: Langsiktig trend (Golden/Death Cross)
    - ATR (14): Volatilitet (for stop-loss kalkulasjon)
    - Volume Trend: Volum-bekreftelse
    """

    def __init__(
        self,
        data_client: Optional[MarketDataClient] = None,
        rsi_overbought: float = 70.0,
        rsi_oversold: float = 30.0,
        history_period: str = "1y",
    ):
        self.client = data_client or get_client()
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.history_period = history_period

    def analyze(self, ticker: str) -> Optional[TechnicalSignal]:
        """
        Analyser en aksje og returner teknisk signal.
        """
        df = self.client.get_history(ticker, period=self.history_period)
        if df is None or len(df) < 50:
            logger.warning("For lite historikk for teknisk analyse: %s", ticker)
            return None

        df = df.copy()
        # Sørg for at kolonnenavn er lowercase
        df.columns = [c.lower() for c in df.columns]

        indicators = {}
        reasons = []
        score = 0.0

        if not TA_AVAILABLE:
            return self._simple_analysis(df, ticker)

        close = df["close"]

        # --- RSI ---
        try:
            rsi_val = float(RSIIndicator(close, window=14).rsi().iloc[-1])
            indicators["rsi_14"] = round(rsi_val, 1)
            if rsi_val < self.rsi_oversold:
                score += 2.0
                reasons.append(f"RSI oversolgt ({rsi_val:.1f} < {self.rsi_oversold})")
            elif rsi_val > self.rsi_overbought:
                score -= 2.0
                reasons.append(f"RSI overkjøpt ({rsi_val:.1f} > {self.rsi_overbought})")
            elif 40 <= rsi_val <= 60:
                reasons.append(f"RSI nøytral ({rsi_val:.1f})")
        except Exception:
            pass

        # --- MACD ---
        try:
            macd_ind = MACD(close, window_fast=12, window_slow=26, window_sign=9)
            macd_val = float(macd_ind.macd().iloc[-1])
            sig_val = float(macd_ind.macd_signal().iloc[-1])
            prev_macd = float(macd_ind.macd().iloc[-2])
            prev_sig = float(macd_ind.macd_signal().iloc[-2])
            indicators["macd"] = round(macd_val, 3)
            indicators["macd_signal"] = round(sig_val, 3)

            if macd_val > sig_val:
                score += 1.5
                reasons.append("MACD over signallinje (bullish)")
            else:
                score -= 1.5
                reasons.append("MACD under signallinje (bearish)")

            if prev_macd < prev_sig and macd_val > sig_val:
                score += 1.0
                reasons.append("Fersk MACD bullish crossover!")
            elif prev_macd > prev_sig and macd_val < sig_val:
                score -= 1.0
                reasons.append("Fersk MACD bearish crossover!")
        except Exception:
            pass

        # --- Bollinger Bands ---
        try:
            bb = BollingerBands(close, window=20, window_dev=2)
            price = float(close.iloc[-1])
            upper = float(bb.bollinger_hband().iloc[-1])
            lower = float(bb.bollinger_lband().iloc[-1])
            mid = float(bb.bollinger_mavg().iloc[-1])
            indicators["bb_upper"] = round(upper, 2)
            indicators["bb_lower"] = round(lower, 2)
            indicators["bb_mid"] = round(mid, 2)

            if price <= lower:
                score += 1.5
                reasons.append(f"Pris ved nedre Bollinger Band ({price:.2f} ≤ {lower:.2f})")
            elif price >= upper:
                score -= 1.5
                reasons.append(f"Pris ved øvre Bollinger Band ({price:.2f} ≥ {upper:.2f})")
        except Exception:
            pass

        # --- EMA 50 og 200 (Golden/Death Cross) ---
        try:
            e50 = float(EMAIndicator(close, window=50).ema_indicator().iloc[-1])
            e200 = float(EMAIndicator(close, window=200).ema_indicator().iloc[-1])
            price = float(close.iloc[-1])
            indicators["ema_50"] = round(e50, 2)
            indicators["ema_200"] = round(e200, 2)

            if e50 > e200:
                score += 1.0
                reasons.append("EMA50 > EMA200 (langsiktig bullish trend)")
            else:
                score -= 1.0
                reasons.append("EMA50 < EMA200 (langsiktig bearish trend)")

            if price > e50:
                score += 0.5
                reasons.append("Pris over EMA50")
        except Exception:
            pass

        # --- ATR (volatilitet) ---
        try:
            atr_val = float(AverageTrueRange(df["high"], df["low"], close, window=14).average_true_range().iloc[-1])
            price = float(close.iloc[-1])
            atr_pct = (atr_val / price * 100) if price > 0 else 0
            indicators["atr_pct"] = round(atr_pct, 2)
            if atr_pct > 5:
                reasons.append(f"Høy volatilitet (ATR {atr_pct:.1f}% av pris)")
        except Exception:
            pass

        # --- Volume trend ---
        if "volume" in df.columns and len(df) >= 20:
            avg_vol = df["volume"].tail(20).mean()
            last_vol = df["volume"].iloc[-1]
            vol_ratio = last_vol / avg_vol if avg_vol > 0 else 1.0
            indicators["volume_ratio_20d"] = round(vol_ratio, 2)
            if vol_ratio > 2.0:
                score += 0.5
                reasons.append(f"Volum {vol_ratio:.1f}x over 20-dagers snitt")

        # Konverter score til signal
        signal, strength = self._score_to_signal(score)

        return TechnicalSignal(
            ticker=ticker,
            signal=signal,
            strength=strength,
            indicators=indicators,
            reasons=reasons,
            raw_score=round(score, 2),
        )

    def _score_to_signal(self, score: float) -> tuple[str, float]:
        """Konverter numerisk score til signal og styrke."""
        if score >= 3.0:
            return "BUY", min(1.0, score / 6.0)
        elif score >= 1.0:
            return "WATCH", score / 6.0
        elif score <= -3.0:
            return "SELL", min(1.0, abs(score) / 6.0)
        elif score <= -1.0:
            return "WATCH_BEARISH", abs(score) / 6.0
        return "HOLD", 0.5

    def _simple_analysis(self, df: pd.DataFrame, ticker: str) -> TechnicalSignal:
        """Enkel analyse uten pandas-ta (fallback)."""
        close = df["close"]
        reasons = []
        score = 0.0

        # Enkel SMA-basert analyse
        if len(close) >= 50:
            sma20 = close.tail(20).mean()
            sma50 = close.tail(50).mean()
            price = close.iloc[-1]

            if price > sma20 > sma50:
                score += 2.0
                reasons.append("Pris > SMA20 > SMA50 (bullish)")
            elif price < sma20 < sma50:
                score -= 2.0
                reasons.append("Pris < SMA20 < SMA50 (bearish)")

        # Enkel RSI (manuell) — vekt 1.0 så SMA-trend (+/-2.0) alltid dominerer
        delta = close.diff().dropna()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-9)
        rsi = 100 - (100 / (1 + rs))
        if not rsi.empty:
            rsi_val = float(rsi.iloc[-1])
            if rsi_val < 30:
                score += 1.0
                reasons.append(f"RSI oversolgt ({rsi_val:.1f})")
            elif rsi_val > 70:
                score -= 1.0
                reasons.append(f"RSI overkjøpt ({rsi_val:.1f})")

        signal, strength = self._score_to_signal(score)
        return TechnicalSignal(
            ticker=ticker,
            signal=signal,
            strength=strength,
            indicators={"simple_mode": 1.0},
            reasons=reasons + ["[ta ikke installert — enkel analyse]"],
            raw_score=round(score, 2),
        )

    def analyze_batch(
        self, tickers: List[str]
    ) -> Dict[str, Optional[TechnicalSignal]]:
        """Analyser flere aksjer."""
        results = {}
        for ticker in tickers:
            try:
                results[ticker] = self.analyze(ticker)
            except Exception as e:
                logger.error("Teknisk analyse feilet for %s: %s", ticker, e)
                results[ticker] = None
        return results

    def to_dict(self, signal: TechnicalSignal) -> dict:
        return {
            "ticker": signal.ticker,
            "signal": signal.signal,
            "strength": round(signal.strength, 2),
            "raw_score": signal.raw_score,
            "indicators": signal.indicators,
            "reasons": signal.reasons,
        }
