"""
Tester for OHLCFillSimulator og OrderResult.
Ingen live API-kall — OHLC-data injiseres direkte.
"""
import pytest

from execution.ohlc_fill_simulator import (
    OHLCFillSimulator,
    OrderExecutor,
    OrderResult,
)


@pytest.fixture
def sim() -> OHLCFillSimulator:
    return OHLCFillSimulator()


@pytest.fixture
def typical_ohlc() -> dict:
    """Et typisk handelsdag-OHLC."""
    return {"open": 100.0, "high": 108.0, "low": 96.0, "close": 105.0, "volume": 50_000}


# ------------------------------------------------------------------
# OrderResult — dataklasse
# ------------------------------------------------------------------

class TestOrderResult:
    def test_frozen_immutable(self):
        r = OrderResult(
            ticker="EQNR.OL",
            order_type="BUY",
            shares=10,
            limit_price=100.0,
            filled=True,
            fill_price=98.0,
            fill_date="2026-04-22",
        )
        with pytest.raises((AttributeError, TypeError)):
            r.filled = False  # type: ignore[misc]

    def test_unfilled_has_no_price(self):
        r = OrderResult(
            ticker="EQNR.OL",
            order_type="BUY",
            shares=10,
            limit_price=100.0,
            filled=False,
            fill_price=None,
            fill_date=None,
        )
        assert r.fill_price is None
        assert r.fill_date is None


# ------------------------------------------------------------------
# BUY-fyll
# ------------------------------------------------------------------

class TestBuyFill:
    def test_fills_when_low_equals_limit(self, sim):
        ohlc = {"open": 100.0, "high": 110.0, "low": 95.0, "close": 105.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 95.0, ohlc)
        assert result.filled is True
        assert result.order_type == "BUY"

    def test_fills_when_low_below_limit(self, sim, typical_ohlc):
        # low=96, limit=98 → 96 ≤ 98 → fylt
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 98.0, typical_ohlc)
        assert result.filled is True

    def test_no_fill_when_low_above_limit(self, sim):
        # low=101, limit=100 → 101 > 100 → ikke fylt
        ohlc = {"open": 103.0, "high": 108.0, "low": 101.0, "close": 105.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 100.0, ohlc)
        assert result.filled is False
        assert result.fill_price is None
        assert result.fill_date is None

    def test_fill_price_is_min_of_open_and_limit(self, sim):
        # open=100, limit=98 → fill = min(100, 98) = 98
        ohlc = {"open": 100.0, "high": 110.0, "low": 95.0, "close": 105.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 98.0, ohlc)
        assert result.fill_price == pytest.approx(98.0)

    def test_fill_price_when_open_below_limit(self, sim):
        # open=92, limit=98 → fill = min(92, 98) = 92
        ohlc = {"open": 92.0, "high": 110.0, "low": 90.0, "close": 105.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 98.0, ohlc)
        assert result.fill_price == pytest.approx(92.0)

    def test_fill_date_set_on_filled_order(self, sim, typical_ohlc):
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 98.0, typical_ohlc)
        assert result.filled
        assert result.fill_date == "2026-04-22"

    def test_shares_preserved_in_result(self, sim, typical_ohlc):
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 42.5, 98.0, typical_ohlc)
        assert result.shares == pytest.approx(42.5)

    def test_ticker_preserved_in_result(self, sim, typical_ohlc):
        result = sim.check_buy_fill("DNB.OL", "2026-04-22", 10, 98.0, typical_ohlc)
        assert result.ticker == "DNB.OL"

    def test_exactly_at_market_open(self, sim):
        # Grense: limit = open = low → fylt
        ohlc = {"open": 100.0, "high": 105.0, "low": 100.0, "close": 103.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 100.0, ohlc)
        assert result.filled is True
        assert result.fill_price == pytest.approx(100.0)


# ------------------------------------------------------------------
# SELL-fyll
# ------------------------------------------------------------------

class TestSellFill:
    def test_fills_when_high_equals_limit(self, sim):
        ohlc = {"open": 100.0, "high": 110.0, "low": 95.0, "close": 105.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 110.0, ohlc)
        assert result.filled is True
        assert result.order_type == "SELL"

    def test_fills_when_high_above_limit(self, sim, typical_ohlc):
        # high=108, limit=105 → 108 ≥ 105 → fylt
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 105.0, typical_ohlc)
        assert result.filled is True

    def test_no_fill_when_high_below_limit(self, sim):
        # high=108, limit=115 → 108 < 115 → ikke fylt
        ohlc = {"open": 100.0, "high": 108.0, "low": 96.0, "close": 105.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 115.0, ohlc)
        assert result.filled is False
        assert result.fill_price is None

    def test_fill_price_is_max_of_open_and_limit(self, sim):
        # open=100, limit=105 → fill = max(100, 105) = 105
        ohlc = {"open": 100.0, "high": 110.0, "low": 95.0, "close": 107.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 105.0, ohlc)
        assert result.fill_price == pytest.approx(105.0)

    def test_fill_price_when_open_above_limit(self, sim):
        # open=112, limit=105 → fill = max(112, 105) = 112
        ohlc = {"open": 112.0, "high": 115.0, "low": 95.0, "close": 110.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 105.0, ohlc)
        assert result.fill_price == pytest.approx(112.0)

    def test_fill_date_set_on_filled_order(self, sim, typical_ohlc):
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 105.0, typical_ohlc)
        assert result.filled
        assert result.fill_date == "2026-04-22"

    def test_no_fill_date_on_unfilled(self, sim):
        ohlc = {"open": 100.0, "high": 108.0, "low": 96.0, "close": 105.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 115.0, ohlc)
        assert result.fill_date is None


# ------------------------------------------------------------------
# Grenseverdier og robusthet
# ------------------------------------------------------------------

class TestEdgeCases:
    def test_buy_with_zero_shares(self, sim, typical_ohlc):
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 0.0, 98.0, typical_ohlc)
        assert result.shares == pytest.approx(0.0)
        # Fyll-logikken er uavhengig av antall aksjer
        assert result.filled is True

    def test_buy_missing_low_key_no_fill(self, sim):
        # Manglende 'low' → default inf → aldri fylt
        ohlc = {"open": 100.0, "high": 110.0, "close": 105.0}
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 200.0, ohlc)
        assert result.filled is False

    def test_sell_missing_high_key_no_fill(self, sim):
        # Manglende 'high' → default -inf → aldri fylt
        ohlc = {"open": 100.0, "low": 96.0, "close": 105.0}
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 0.0, ohlc)
        assert result.filled is False

    def test_very_low_limit_buy_always_fills(self, sim, typical_ohlc):
        # limit=0.01 → low=96 > 0.01 → IKKE fylt (limit er for lavt)
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 0.01, typical_ohlc)
        assert result.filled is False

    def test_very_high_limit_sell_always_fills(self, sim, typical_ohlc):
        # limit=0.01, high=108 → 108 ≥ 0.01 → fylt
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 0.01, typical_ohlc)
        assert result.filled is True


# ------------------------------------------------------------------
# Protocol-kompatibilitet
# ------------------------------------------------------------------

class TestOrderExecutorProtocol:
    def test_ohlc_fill_simulator_implements_protocol(self, sim):
        assert isinstance(sim, OrderExecutor)

    def test_protocol_check_buy_fill_signature(self, sim, typical_ohlc):
        result = sim.check_buy_fill("EQNR.OL", "2026-04-22", 10, 98.0, typical_ohlc)
        assert isinstance(result, OrderResult)

    def test_protocol_check_sell_fill_signature(self, sim, typical_ohlc):
        result = sim.check_sell_fill("EQNR.OL", "2026-04-22", 10, 105.0, typical_ohlc)
        assert isinstance(result, OrderResult)
