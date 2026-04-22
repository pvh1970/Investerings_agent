"""
Tester for TechnicalAnalyst: score-til-signal mapping, _simple_analysis fallback,
analyze_batch, og TechnicalSignal-strukturen.

Bruker mock av MarketDataClient for å unngå nettverkskall.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from agents.technical_analyst import TechnicalAnalyst, TechnicalSignal


# ------------------------------------------------------------------
# Hjelpefunksjoner
# ------------------------------------------------------------------


def make_ohlcv(
    n: int = 252,
    start_price: float = 200.0,
    trend: float = 0.0,
    volatility: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generer syntetisk OHLCV-data med daglig frekvens.

    trend:      positiv = stigende, negativ = fallende (daglig drift)
    volatility: standardavvik for daglige log-returns
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=datetime.today(), periods=n, freq="B")

    log_returns = rng.normal(trend, volatility, n)
    prices = start_price * np.exp(np.cumsum(log_returns))

    high = prices * (1 + abs(rng.normal(0, volatility / 2, n)))
    low = prices * (1 - abs(rng.normal(0, volatility / 2, n)))
    volume = rng.integers(100_000, 1_000_000, n).astype(float)

    df = pd.DataFrame(
        {
            "Open": prices * (1 + rng.normal(0, 0.001, n)),
            "High": high,
            "Low": low,
            "Close": prices,
            "Volume": volume,
        },
        index=dates,
    )
    return df


def make_mock_client(df: pd.DataFrame) -> MagicMock:
    client = MagicMock()
    client.get_history.return_value = df
    return client


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def neutral_df():
    """252 dager, flat trend — RSI og MACD bør være nøytrale."""
    return make_ohlcv(n=252, trend=0.0, volatility=0.005)


@pytest.fixture
def bullish_df():
    """252 dager, sterk oppgang."""
    return make_ohlcv(n=252, trend=0.003, volatility=0.005)


@pytest.fixture
def bearish_df():
    """252 dager, sterk nedgang."""
    return make_ohlcv(n=252, trend=-0.003, volatility=0.005)


@pytest.fixture
def short_df():
    """30 dager — for lite for analyse."""
    return make_ohlcv(n=30)


# ------------------------------------------------------------------
# _score_to_signal
# ------------------------------------------------------------------


class TestScoreToSignal:
    """Tester score-til-signal konverteringen direkte."""

    @pytest.fixture
    def analyst(self):
        client = MagicMock()
        return TechnicalAnalyst(data_client=client)

    def test_strong_buy_at_3(self, analyst):
        signal, strength = analyst._score_to_signal(3.0)
        assert signal == "BUY"
        assert strength == pytest.approx(3.0 / 6.0)

    def test_strong_buy_at_5(self, analyst):
        signal, strength = analyst._score_to_signal(5.0)
        assert signal == "BUY"
        assert strength == pytest.approx(min(1.0, 5.0 / 6.0))

    def test_buy_capped_at_1_when_score_above_6(self, analyst):
        _, strength = analyst._score_to_signal(8.0)
        assert strength == pytest.approx(1.0)

    def test_watch_between_1_and_3(self, analyst):
        signal, strength = analyst._score_to_signal(2.0)
        assert signal == "WATCH"
        assert strength == pytest.approx(2.0 / 6.0)

    def test_hold_at_zero(self, analyst):
        signal, strength = analyst._score_to_signal(0.0)
        assert signal == "HOLD"
        assert strength == pytest.approx(0.5)

    def test_hold_within_minus_1_to_plus_1(self, analyst):
        assert analyst._score_to_signal(0.5)[0] == "HOLD"
        assert analyst._score_to_signal(-0.5)[0] == "HOLD"

    def test_watch_bearish_between_minus_3_and_minus_1(self, analyst):
        signal, strength = analyst._score_to_signal(-2.0)
        assert signal == "WATCH_BEARISH"
        assert strength == pytest.approx(2.0 / 6.0)

    def test_sell_at_minus_3(self, analyst):
        signal, strength = analyst._score_to_signal(-3.0)
        assert signal == "SELL"
        assert strength == pytest.approx(min(1.0, 3.0 / 6.0))

    def test_sell_capped_at_1_when_score_below_minus_6(self, analyst):
        _, strength = analyst._score_to_signal(-8.0)
        assert strength == pytest.approx(1.0)

    def test_boundary_exactly_1_is_watch(self, analyst):
        signal, _ = analyst._score_to_signal(1.0)
        assert signal == "WATCH"

    def test_boundary_exactly_minus_1_is_watch_bearish(self, analyst):
        signal, _ = analyst._score_to_signal(-1.0)
        assert signal == "WATCH_BEARISH"


# ------------------------------------------------------------------
# TechnicalSignal structure
# ------------------------------------------------------------------


class TestTechnicalSignalStructure:
    def test_signal_has_required_fields(self):
        sig = TechnicalSignal(
            ticker="EQNR.OL",
            signal="BUY",
            strength=0.8,
            indicators={"rsi_14": 28.5},
            reasons=["RSI oversolgt"],
            raw_score=3.5,
        )
        assert sig.ticker == "EQNR.OL"
        assert sig.signal == "BUY"
        assert sig.strength == 0.8
        assert "rsi_14" in sig.indicators
        assert len(sig.reasons) == 1
        assert sig.raw_score == 3.5

    def test_signal_default_empty_collections(self):
        sig = TechnicalSignal(ticker="DNB.OL", signal="HOLD", strength=0.5)
        assert sig.indicators == {}
        assert sig.reasons == []
        assert sig.raw_score == 0.0


# ------------------------------------------------------------------
# _simple_analysis (fallback uten pandas-ta)
# ------------------------------------------------------------------


class TestSimpleAnalysis:
    """Tester fallback-analysen som brukes når pandas-ta ikke er installert."""

    @pytest.fixture
    def analyst(self, neutral_df):
        return TechnicalAnalyst(data_client=make_mock_client(neutral_df))

    def test_returns_technical_signal_instance(self, analyst, neutral_df):
        result = analyst._simple_analysis(
            neutral_df.rename(columns=str.lower), "EQNR.OL"
        )
        assert isinstance(result, TechnicalSignal)

    def test_ticker_preserved(self, analyst, neutral_df):
        result = analyst._simple_analysis(
            neutral_df.rename(columns=str.lower), "EQNR.OL"
        )
        assert result.ticker == "EQNR.OL"

    def test_signal_is_valid_string(self, analyst, neutral_df):
        result = analyst._simple_analysis(
            neutral_df.rename(columns=str.lower), "EQNR.OL"
        )
        assert result.signal in {"BUY", "SELL", "HOLD", "WATCH", "WATCH_BEARISH"}

    def test_bullish_trend_gives_positive_score(self):
        df = make_ohlcv(n=252, trend=0.005, volatility=0.002)
        analyst = TechnicalAnalyst(data_client=make_mock_client(df))
        result = analyst._simple_analysis(df.rename(columns=str.lower), "BULL.OL")
        assert result.raw_score > 0

    def test_bearish_trend_gives_negative_score(self):
        df = make_ohlcv(n=252, trend=-0.005, volatility=0.002)
        analyst = TechnicalAnalyst(data_client=make_mock_client(df))
        result = analyst._simple_analysis(df.rename(columns=str.lower), "BEAR.OL")
        assert result.raw_score < 0

    def test_simple_mode_indicator_present(self, analyst, neutral_df):
        result = analyst._simple_analysis(
            neutral_df.rename(columns=str.lower), "EQNR.OL"
        )
        assert "simple_mode" in result.indicators

    def test_ta_note_in_reasons(self, analyst, neutral_df):
        result = analyst._simple_analysis(
            neutral_df.rename(columns=str.lower), "EQNR.OL"
        )
        assert any("ta ikke installert" in r.lower() for r in result.reasons)


# ------------------------------------------------------------------
# analyze — None returned for insufficient data
# ------------------------------------------------------------------


class TestAnalyzeInsufficientData:
    def test_returns_none_when_history_is_none(self):
        client = MagicMock()
        client.get_history.return_value = None
        analyst = TechnicalAnalyst(data_client=client)
        assert analyst.analyze("EQNR.OL") is None

    def test_returns_none_when_fewer_than_50_rows(self, short_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(short_df))
        assert analyst.analyze("EQNR.OL") is None

    def test_calls_get_history_with_correct_period(self):
        client = MagicMock()
        client.get_history.return_value = None
        analyst = TechnicalAnalyst(data_client=client, history_period="6mo")
        analyst.analyze("EQNR.OL")
        client.get_history.assert_called_once_with("EQNR.OL", period="6mo")


# ------------------------------------------------------------------
# analyze — med pandas-ta (mock patch) eller fallback
# ------------------------------------------------------------------


class TestAnalyzeWithFallback:
    """
    Tester analyze() ved å tvinge fallback til _simple_analysis.
    Unngår avhengighet til pandas-ta i CI-miljø.
    """

    def test_analyze_returns_technical_signal(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("EQNR.OL")
        assert isinstance(result, TechnicalSignal)

    def test_analyze_ticker_matches(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("EQNR.OL")
        assert result.ticker == "EQNR.OL"

    def test_analyze_bullish_data_positive_score(self, bullish_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(bullish_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("BULL.OL")
        assert result.raw_score > 0

    def test_analyze_bearish_data_negative_score(self, bearish_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(bearish_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("BEAR.OL")
        assert result.raw_score < 0

    def test_analyze_returns_reasons_list(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("EQNR.OL")
        assert isinstance(result.reasons, list)

    def test_analyze_strength_between_0_and_1(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            result = analyst.analyze("EQNR.OL")
        assert 0.0 <= result.strength <= 1.0


# ------------------------------------------------------------------
# analyze_batch
# ------------------------------------------------------------------


class TestAnalyzeBatch:
    def test_batch_returns_dict_for_all_tickers(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        with patch("agents.technical_analyst.TA_AVAILABLE", False):
            results = analyst.analyze_batch(["EQNR.OL", "DNB.OL"])
        assert "EQNR.OL" in results
        assert "DNB.OL" in results

    def test_batch_handles_exception_gracefully(self):
        client = MagicMock()
        client.get_history.side_effect = Exception("Nettverksfeil")
        analyst = TechnicalAnalyst(data_client=client)
        results = analyst.analyze_batch(["EQNR.OL"])
        assert results["EQNR.OL"] is None

    def test_batch_empty_list_returns_empty_dict(self, neutral_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(neutral_df))
        results = analyst.analyze_batch([])
        assert results == {}

    def test_batch_none_result_for_short_history(self, short_df):
        analyst = TechnicalAnalyst(data_client=make_mock_client(short_df))
        results = analyst.analyze_batch(["EQNR.OL"])
        assert results["EQNR.OL"] is None


# ------------------------------------------------------------------
# to_dict
# ------------------------------------------------------------------


class TestToDict:
    @pytest.fixture
    def analyst(self):
        return TechnicalAnalyst(data_client=MagicMock())

    def test_to_dict_has_required_keys(self, analyst):
        sig = TechnicalSignal(
            ticker="EQNR.OL",
            signal="BUY",
            strength=0.75,
            indicators={"rsi_14": 28.0},
            reasons=["RSI oversolgt"],
            raw_score=3.5,
        )
        d = analyst.to_dict(sig)
        for key in ["ticker", "signal", "strength", "raw_score", "indicators", "reasons"]:
            assert key in d

    def test_to_dict_strength_rounded(self, analyst):
        sig = TechnicalSignal("X.OL", "HOLD", 0.123456)
        d = analyst.to_dict(sig)
        assert d["strength"] == pytest.approx(0.12, abs=0.01)

    def test_to_dict_preserves_indicators(self, analyst):
        sig = TechnicalSignal(
            "X.OL", "HOLD", 0.5, indicators={"rsi_14": 55.3, "atr_pct": 2.1}
        )
        d = analyst.to_dict(sig)
        assert d["indicators"]["rsi_14"] == 55.3

    def test_to_dict_preserves_reasons(self, analyst):
        sig = TechnicalSignal("X.OL", "BUY", 0.8, reasons=["RSI oversolgt", "MACD bullish"])
        d = analyst.to_dict(sig)
        assert len(d["reasons"]) == 2


# ------------------------------------------------------------------
# Custom RSI thresholds
# ------------------------------------------------------------------


class TestCustomRSIThresholds:
    def test_custom_thresholds_stored(self):
        analyst = TechnicalAnalyst(
            data_client=MagicMock(),
            rsi_overbought=80.0,
            rsi_oversold=20.0,
        )
        assert analyst.rsi_overbought == 80.0
        assert analyst.rsi_oversold == 20.0

    def test_default_thresholds(self):
        analyst = TechnicalAnalyst(data_client=MagicMock())
        assert analyst.rsi_overbought == 70.0
        assert analyst.rsi_oversold == 30.0
