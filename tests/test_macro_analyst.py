"""
Tester for MacroAnalyst og MarketRegime.
Bruker mock-datakliente for å unngå live yfinance-kall.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pandas as pd
import pytest

from agents.macro_analyst import (
    MacroAnalyst,
    MarketRegime,
    Regime,
    _neutral_regime,
)


# ------------------------------------------------------------------
# Hjelpefunksjoner for testdata
# ------------------------------------------------------------------

def _make_close_series(values: List[float]) -> pd.Series:
    """Lag en pd.Series av sluttkurser."""
    return pd.Series(values, name="Close")


def _make_price_df(
    close_values: List[float],
    include_high: bool = False,
    include_low: bool = False,
) -> pd.DataFrame:
    """Lag en minimal OHLC DataFrame for testing."""
    n = len(close_values)
    data: Dict = {"Close": close_values}
    if include_high:
        data["High"] = [v * 1.02 for v in close_values]
    if include_low:
        data["Low"] = [v * 0.98 for v in close_values]
    return pd.DataFrame(data)


def _make_mock_client(history_map: Dict[str, Optional[pd.DataFrame]]) -> MagicMock:
    """
    Lag en mock-klient der get_history returnerer
    forhåndsdefinerte DataFrames per ticker.
    """
    client = MagicMock()

    def get_history(ticker, period="1y", **kwargs):
        return history_map.get(ticker)

    client.get_history.side_effect = get_history
    return client


def _trending_up(n: int = 250) -> List[float]:
    """Genererer n priser i klar opptrend (SMA50 > SMA200, pris > SMA200)."""
    return [100.0 + i * 0.5 for i in range(n)]


def _trending_down(n: int = 250) -> List[float]:
    """Genererer n priser i klar nedtrend (SMA50 < SMA200, pris < SMA200)."""
    return [200.0 - i * 0.5 for i in range(n)]


def _flat(n: int = 250, value: float = 100.0) -> List[float]:
    """Genererer n flate priser."""
    return [value] * n


# ------------------------------------------------------------------
# MarketRegime — dataklasse
# ------------------------------------------------------------------

class TestMarketRegime:
    def test_frozen_immutable(self):
        regime = MarketRegime(
            regime=Regime.BULL,
            obx_trend_pct=5.0,
            obx_sma50_vs_sma200=2.0,
            sector_scores={},
            breadth_pct=70.0,
            confidence=0.8,
            analysis_date="2026-04-22",
        )
        with pytest.raises((AttributeError, TypeError)):
            regime.regime = Regime.BEAR  # type: ignore[misc]

    def test_kelly_multiplier_bull(self):
        regime = MarketRegime(
            regime=Regime.BULL,
            obx_trend_pct=5.0,
            obx_sma50_vs_sma200=2.0,
            sector_scores={},
            breadth_pct=70.0,
            confidence=0.8,
            analysis_date="2026-04-22",
        )
        assert regime.kelly_multiplier() == pytest.approx(1.0)

    def test_kelly_multiplier_sideways(self):
        regime = MarketRegime(
            regime=Regime.SIDEWAYS,
            obx_trend_pct=0.5,
            obx_sma50_vs_sma200=0.1,
            sector_scores={},
            breadth_pct=50.0,
            confidence=0.4,
            analysis_date="2026-04-22",
        )
        assert regime.kelly_multiplier() == pytest.approx(0.75)

    def test_kelly_multiplier_bear(self):
        regime = MarketRegime(
            regime=Regime.BEAR,
            obx_trend_pct=-8.0,
            obx_sma50_vs_sma200=-3.0,
            sector_scores={},
            breadth_pct=25.0,
            confidence=0.85,
            analysis_date="2026-04-22",
        )
        assert regime.kelly_multiplier() == pytest.approx(0.5)

    def test_top_sector_returns_highest_score(self):
        regime = MarketRegime(
            regime=Regime.BULL,
            obx_trend_pct=3.0,
            obx_sma50_vs_sma200=1.0,
            sector_scores={"Energi": 0.3, "Finans": 0.1, "Sjømat": 0.5},
            breadth_pct=65.0,
            confidence=0.7,
            analysis_date="2026-04-22",
        )
        assert regime.top_sector() == "Sjømat"

    def test_top_sector_none_when_empty(self):
        regime = MarketRegime(
            regime=Regime.SIDEWAYS,
            obx_trend_pct=0.0,
            obx_sma50_vs_sma200=0.0,
            sector_scores={},
            breadth_pct=50.0,
            confidence=0.0,
            analysis_date="2026-04-22",
        )
        assert regime.top_sector() is None

    def test_summary_contains_regime(self):
        regime = MarketRegime(
            regime=Regime.BEAR,
            obx_trend_pct=-5.0,
            obx_sma50_vs_sma200=-2.0,
            sector_scores={"Energi": -0.2},
            breadth_pct=30.0,
            confidence=0.75,
            analysis_date="2026-04-22",
        )
        summary = regime.summary()
        assert "BEAR" in summary
        assert "30" in summary   # breadth_pct


# ------------------------------------------------------------------
# MacroAnalyst._check_obx_trend
# ------------------------------------------------------------------

class TestOBXTrend:
    def test_bull_when_sma50_above_sma200_and_price_above(self):
        prices = _trending_up(250)
        client = _make_mock_client({"^OBX": _make_price_df(prices)})
        analyst = MacroAnalyst(data_client=client)
        regime, trend_pct, sma_diff = analyst._check_obx_trend()
        assert regime == Regime.BULL
        assert trend_pct > 0

    def test_bear_when_sma50_below_sma200_and_price_below(self):
        prices = _trending_down(250)
        client = _make_mock_client({"^OBX": _make_price_df(prices)})
        analyst = MacroAnalyst(data_client=client)
        regime, trend_pct, sma_diff = analyst._check_obx_trend()
        assert regime == Regime.BEAR
        assert trend_pct < 0

    def test_sideways_returns_sideways_regime(self):
        prices = _flat(250)
        client = _make_mock_client({"^OBX": _make_price_df(prices)})
        analyst = MacroAnalyst(data_client=client)
        regime, trend_pct, sma_diff = analyst._check_obx_trend()
        assert regime == Regime.SIDEWAYS

    def test_fallback_to_sideways_when_no_data(self):
        client = _make_mock_client({"^OBX": None})
        analyst = MacroAnalyst(data_client=client)
        regime, trend_pct, sma_diff = analyst._check_obx_trend()
        assert regime == Regime.SIDEWAYS
        assert trend_pct == pytest.approx(0.0)

    def test_fallback_when_insufficient_history(self):
        prices = _trending_up(30)  # For lite historikk
        client = _make_mock_client({"^OBX": _make_price_df(prices)})
        analyst = MacroAnalyst(data_client=client)
        regime, trend_pct, sma_diff = analyst._check_obx_trend()
        assert regime == Regime.SIDEWAYS


# ------------------------------------------------------------------
# MacroAnalyst._calculate_breadth
# ------------------------------------------------------------------

class TestMarketBreadth:
    def test_all_above_200d_returns_100_pct(self):
        prices = _trending_up(250)
        df = _make_price_df(prices)
        # Alle kandidater bruker samme trending-up data
        history_map = {
            "^OBX": df,
            "EQNR.OL": df,
            "DNB.OL": df,
        }
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        breadth = analyst._calculate_breadth(["EQNR.OL", "DNB.OL"])
        assert breadth == pytest.approx(100.0)

    def test_all_below_200d_returns_0_pct(self):
        prices = _trending_down(250)
        df = _make_price_df(prices)
        history_map = {"EQNR.OL": df, "DNB.OL": df}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        breadth = analyst._calculate_breadth(["EQNR.OL", "DNB.OL"])
        assert breadth == pytest.approx(0.0)

    def test_mixed_returns_50_pct(self):
        up_df = _make_price_df(_trending_up(250))
        down_df = _make_price_df(_trending_down(250))
        history_map = {"EQNR.OL": up_df, "DNB.OL": down_df}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        breadth = analyst._calculate_breadth(["EQNR.OL", "DNB.OL"])
        assert breadth == pytest.approx(50.0)

    def test_empty_candidates_returns_neutral(self):
        client = _make_mock_client({})
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        breadth = analyst._calculate_breadth([])
        assert breadth == pytest.approx(50.0)

    def test_no_data_for_any_candidate_returns_neutral(self):
        client = _make_mock_client({"EQNR.OL": None})
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        breadth = analyst._calculate_breadth(["EQNR.OL"])
        assert breadth == pytest.approx(50.0)


# ------------------------------------------------------------------
# MacroAnalyst.kelly_multiplier via regime
# ------------------------------------------------------------------

class TestKellyMultiplierIntegration:
    def test_bull_market_full_kelly(self):
        prices = _trending_up(250)
        df = _make_price_df(prices)
        history_map = {"^OBX": df, "EQNR.OL": df, "DNB.OL": df}
        # Sett alle sektorproxyer til OBX-data
        sector_proxies = {"Energi": "EQNR.OL", "Finans": "DNB.OL"}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies=sector_proxies)
        result = analyst.analyze(["EQNR.OL", "DNB.OL"])
        assert result.regime == Regime.BULL
        assert result.kelly_multiplier() == pytest.approx(1.0)

    def test_bear_market_half_kelly(self):
        prices = _trending_down(250)
        df = _make_price_df(prices)
        history_map = {"^OBX": df, "EQNR.OL": df, "DNB.OL": df}
        sector_proxies = {"Energi": "EQNR.OL", "Finans": "DNB.OL"}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies=sector_proxies)
        result = analyst.analyze(["EQNR.OL", "DNB.OL"])
        assert result.regime == Regime.BEAR
        assert result.kelly_multiplier() == pytest.approx(0.5)


# ------------------------------------------------------------------
# MacroAnalyst.analyze — robust mot datafeil
# ------------------------------------------------------------------

class TestAnalyzeFallback:
    def test_returns_neutral_when_obx_fails(self):
        """Hele analysen returnerer nøytralt regime ved datafeil."""
        client = _make_mock_client({"^OBX": None})
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        result = analyst.analyze(["EQNR.OL"])
        assert result.regime == Regime.SIDEWAYS
        assert result.confidence == pytest.approx(0.0)

    def test_returns_valid_regime_with_no_candidates(self):
        prices = _trending_up(250)
        df = _make_price_df(prices)
        client = _make_mock_client({"^OBX": df})
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        result = analyst.analyze([])
        assert isinstance(result.regime, Regime)
        assert 0.0 <= result.breadth_pct <= 100.0

    def test_analysis_date_set_in_result(self):
        prices = _flat(250)
        df = _make_price_df(prices)
        client = _make_mock_client({"^OBX": df})
        analyst = MacroAnalyst(data_client=client, sector_proxies={})
        result = analyst.analyze([], analysis_date="2026-04-22")
        assert result.analysis_date == "2026-04-22"

    def test_confidence_between_0_and_1(self):
        prices = _trending_up(250)
        df = _make_price_df(prices)
        history_map = {"^OBX": df, "EQNR.OL": df}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies={"Energi": "EQNR.OL"})
        result = analyst.analyze(["EQNR.OL"])
        assert 0.0 <= result.confidence <= 1.0

    def test_sector_scores_clamped_to_minus1_plus1(self):
        # Ekstreme prisbevegelser skal ikke gi scores utenfor [-1, 1]
        prices_extreme = [100.0] * 200 + [10_000.0] * 50  # Massiv spike
        df = _make_price_df(prices_extreme)
        history_map = {"^OBX": _make_price_df(_flat(250)), "EQNR.OL": df}
        client = _make_mock_client(history_map)
        analyst = MacroAnalyst(data_client=client, sector_proxies={"Energi": "EQNR.OL"})
        result = analyst.analyze([])
        for score in result.sector_scores.values():
            assert -1.0 <= score <= 1.0


# ------------------------------------------------------------------
# Nøytralt regime-hjelpefunksjon
# ------------------------------------------------------------------

class TestNeutralRegime:
    def test_neutral_regime_is_sideways(self):
        r = _neutral_regime("2026-04-22")
        assert r.regime == Regime.SIDEWAYS

    def test_neutral_regime_confidence_is_zero(self):
        r = _neutral_regime("2026-04-22")
        assert r.confidence == pytest.approx(0.0)

    def test_neutral_regime_kelly_is_075(self):
        r = _neutral_regime("2026-04-22")
        assert r.kelly_multiplier() == pytest.approx(0.75)
