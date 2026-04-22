"""
Integrasjonstester for to-fase-arkitekturen.

Dekker:
- Signal-fase: kø-legging av ventende limitordrer
- Fill-fase: OHLC-sjekk og utførelse av fylt ordre
- Utløp av ordre
- Ende-til-ende: signal → fill → porteføljeoppdatering
- SELL-fyll ende-til-ende

Ingen live API-kall — alle nettverksklientere er mocket.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch
from datetime import date, timedelta

import pytest

from agents.macro_analyst import MarketRegime, Regime
from agents.portfolio_manager import TradeDecision
from core.orchestrator import Orchestrator
from execution.paper_broker import PaperBroker, PendingOrder, OrderStatus
from execution.ohlc_fill_simulator import OHLCFillSimulator, OrderResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TODAY = "2026-04-22"
TOMORROW = "2026-04-23"
TICKER = "EQNR.OL"


def _make_broker(capital: float = 200_000.0) -> PaperBroker:
    return PaperBroker(start_capital_nok=capital)


def _make_pending_buy(
    ticker: str = TICKER,
    limit_price: float = 100.0,
    shares: float = 10.0,
    amount_nok: float = 1000.0,
    created: str = TODAY,
    expires: str = TOMORROW,
) -> PendingOrder:
    return PendingOrder(
        ticker=ticker,
        action="BUY",
        shares=shares,
        limit_price=limit_price,
        amount_nok=amount_nok,
        created_date=created,
        expires_date=expires,
        reasoning="Test-ordre",
        confidence=0.8,
    )


def _make_pending_sell(
    ticker: str = TICKER,
    limit_price: float = 120.0,
    shares: float = 10.0,
    amount_nok: float = 1200.0,
    created: str = TODAY,
    expires: str = TOMORROW,
) -> PendingOrder:
    return PendingOrder(
        ticker=ticker,
        action="SELL",
        shares=shares,
        limit_price=limit_price,
        amount_nok=amount_nok,
        created_date=created,
        expires_date=expires,
        reasoning="Test-salg",
        confidence=0.7,
    )


def _typical_ohlc(low: float = 96.0, high: float = 108.0) -> dict:
    return {"open": 100.0, "high": high, "low": low, "close": 104.0, "volume": 50_000}


# ---------------------------------------------------------------------------
# PaperBroker — ventende ordrer
# ---------------------------------------------------------------------------

class TestPendingOrders:
    def test_add_pending_order(self):
        broker = _make_broker()
        po = _make_pending_buy()
        broker.add_pending_order(po)
        assert len(broker.get_pending_orders()) == 1

    def test_add_replaces_same_ticker_and_action(self):
        broker = _make_broker()
        po1 = _make_pending_buy(limit_price=100.0)
        po2 = _make_pending_buy(limit_price=98.0)
        broker.add_pending_order(po1)
        broker.add_pending_order(po2)
        pending = broker.get_pending_orders()
        assert len(pending) == 1
        assert pending[0].limit_price == 98.0

    def test_add_different_tickers_coexist(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(ticker="EQNR.OL"))
        broker.add_pending_order(_make_pending_buy(ticker="DNB.OL"))
        assert len(broker.get_pending_orders()) == 2

    def test_remove_pending_order(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy())
        removed = broker.remove_pending_order(TICKER, "BUY")
        assert removed is True
        assert len(broker.get_pending_orders()) == 0

    def test_remove_nonexistent_returns_false(self):
        broker = _make_broker()
        assert broker.remove_pending_order("INGEN.OL", "BUY") is False

    def test_get_pending_orders_returns_copy(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy())
        lst = broker.get_pending_orders()
        lst.clear()
        assert len(broker.get_pending_orders()) == 1

    def test_expire_removes_old_orders(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(expires=TODAY))
        expired = broker.expire_pending_orders(TOMORROW)
        assert expired == 1
        assert len(broker.get_pending_orders()) == 0

    def test_expire_keeps_valid_orders(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(expires=TOMORROW))
        expired = broker.expire_pending_orders(TODAY)
        assert expired == 0
        assert len(broker.get_pending_orders()) == 1

    def test_expire_boundary_same_date_kept(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(expires=TODAY))
        expired = broker.expire_pending_orders(TODAY)
        assert expired == 0

    def test_mixed_expiry(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(ticker="EQNR.OL", expires=TODAY))
        broker.add_pending_order(_make_pending_buy(ticker="DNB.OL", expires=TOMORROW))
        broker.expire_pending_orders(TOMORROW)
        remaining = broker.get_pending_orders()
        assert len(remaining) == 1
        assert remaining[0].ticker == "DNB.OL"


# ---------------------------------------------------------------------------
# OHLCFillSimulator — BUY og SELL
# ---------------------------------------------------------------------------

class TestOHLCFillSimulatorIntegration:
    def setup_method(self):
        self.sim = OHLCFillSimulator()

    def test_buy_fills_when_low_touches_limit(self):
        ohlc = _typical_ohlc(low=98.0)
        result = self.sim.check_buy_fill(TICKER, TODAY, 10, limit_price=99.0, ohlc=ohlc)
        assert result.filled is True
        assert result.fill_price == 99.0

    def test_buy_not_filled_when_limit_above_low(self):
        ohlc = _typical_ohlc(low=101.0)
        result = self.sim.check_buy_fill(TICKER, TODAY, 10, limit_price=100.0, ohlc=ohlc)
        assert result.filled is False

    def test_sell_fills_when_high_touches_limit(self):
        ohlc = _typical_ohlc(high=115.0)
        result = self.sim.check_sell_fill(TICKER, TODAY, 10, limit_price=112.0, ohlc=ohlc)
        assert result.filled is True
        assert result.fill_price == 112.0

    def test_sell_not_filled_when_limit_above_high(self):
        ohlc = _typical_ohlc(high=108.0)
        result = self.sim.check_sell_fill(TICKER, TODAY, 10, limit_price=110.0, ohlc=ohlc)
        assert result.filled is False


# ---------------------------------------------------------------------------
# Fill-fase — ende-til-ende via Orchestrator med mocked OHLC
# ---------------------------------------------------------------------------

class TestFillPhase:
    def _make_orchestrator(self, broker: PaperBroker) -> Orchestrator:
        orch = Orchestrator.__new__(Orchestrator)
        orch.config = {}
        orch._start_capital = 200_000.0
        orch._peak_value = 200_000.0
        orch._peak_prices = {}
        orch.broker = broker
        orch.fill_simulator = OHLCFillSimulator()
        # Stubs for ubrukte agenter i fill-fase
        orch.data_client = MagicMock()
        orch.memory = MagicMock()
        orch.memory.get_all_lessons.return_value = []
        orch.trade_logger = MagicMock()
        orch.scanner = MagicMock()
        orch.tech_analyst = MagicMock()
        orch.fund_analyst = MagicMock()
        orch.sent_analyst = MagicMock()
        orch.macro_analyst = MagicMock()
        orch.risk_manager = MagicMock()
        orch.portfolio_manager = MagicMock()
        return orch

    def test_buy_order_fills_when_ohlc_allows(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(limit_price=99.0, shares=10.0, amount_nok=990.0))

        orch = self._make_orchestrator(broker)

        ohlc = _typical_ohlc(low=97.0)
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=ohlc):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 1
        assert result.orders_rejected == 0
        assert len(broker.get_pending_orders()) == 0
        assert TICKER in broker.portfolio.positions

    def test_buy_order_not_filled_when_limit_not_reached(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(limit_price=90.0, shares=10.0, amount_nok=900.0))

        orch = self._make_orchestrator(broker)

        ohlc = _typical_ohlc(low=95.0)  # low > limit → ikke fylt
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=ohlc):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 0
        assert result.orders_rejected == 1
        assert TICKER not in broker.portfolio.positions

    def test_buy_order_stays_pending_when_ohlc_unavailable(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy())

        orch = self._make_orchestrator(broker)

        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=None):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 0
        assert len(broker.get_pending_orders()) == 1

    def test_expired_orders_pruned_before_fill_check(self):
        broker = _make_broker()
        # Ordren utløper i går
        yesterday = (date.fromisoformat(TODAY) - timedelta(days=1)).isoformat()
        broker.add_pending_order(_make_pending_buy(expires=yesterday))

        orch = self._make_orchestrator(broker)

        ohlc = _typical_ohlc(low=90.0)
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=ohlc):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 0
        assert len(broker.get_pending_orders()) == 0

    def test_fill_phase_empty_when_no_pending(self):
        broker = _make_broker()
        orch = self._make_orchestrator(broker)
        result = orch.run_fill_phase(trade_date=TODAY)
        assert result.orders_executed == 0
        assert result.orders_rejected == 0

    def test_sell_order_fills_and_removes_position(self):
        broker = _make_broker()
        # Kjøp posisjon først
        broker.buy(TICKER, amount_nok=1000.0, price_nok=100.0, reasoning="Init")
        assert TICKER in broker.portfolio.positions

        shares_held = broker.portfolio.positions[TICKER].shares
        broker.add_pending_order(
            _make_pending_sell(limit_price=110.0, shares=shares_held, amount_nok=shares_held * 110.0)
        )

        orch = self._make_orchestrator(broker)
        ohlc = _typical_ohlc(high=115.0)
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=ohlc):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 1
        assert TICKER not in broker.portfolio.positions
        assert len(broker.get_pending_orders()) == 0

    def test_multiple_tickers_partial_fill(self):
        broker = _make_broker()
        broker.add_pending_order(_make_pending_buy(ticker="EQNR.OL", limit_price=99.0, shares=5.0, amount_nok=495.0))
        broker.add_pending_order(_make_pending_buy(ticker="DNB.OL", limit_price=80.0, shares=5.0, amount_nok=400.0))

        orch = self._make_orchestrator(broker)

        def _fake_ohlc(ticker, date_str):
            if ticker == "EQNR.OL":
                return _typical_ohlc(low=97.0)   # fylt
            if ticker == "DNB.OL":
                return _typical_ohlc(low=82.0)   # ikke fylt (low > limit)
            return None

        with patch.object(orch.fill_simulator, "fetch_day_ohlc", side_effect=_fake_ohlc):
            result = orch.run_fill_phase(trade_date=TODAY)

        assert result.orders_executed == 1
        assert result.orders_rejected == 1
        assert "EQNR.OL" in broker.portfolio.positions
        assert "DNB.OL" not in broker.portfolio.positions


# ---------------------------------------------------------------------------
# PendingOrder — dataklasse
# ---------------------------------------------------------------------------

class TestPendingOrderDataclass:
    def test_immutable(self):
        po = _make_pending_buy()
        with pytest.raises((AttributeError, TypeError)):
            po.limit_price = 999.0  # type: ignore[misc]

    def test_round_trip_serialization(self):
        po = _make_pending_buy()
        d = po.to_dict()
        po2 = PendingOrder.from_dict(d)
        assert po == po2

    def test_sell_round_trip(self):
        po = _make_pending_sell()
        assert PendingOrder.from_dict(po.to_dict()) == po


# ---------------------------------------------------------------------------
# Porteføljekonsistens etter fill-syklus
# ---------------------------------------------------------------------------

class TestPortfolioConsistencyAfterFill:
    def test_cash_deducted_after_buy_fill(self):
        broker = _make_broker(capital=100_000.0)
        initial_cash = broker.portfolio.cash_nok
        amount = 5_000.0
        broker.add_pending_order(_make_pending_buy(limit_price=99.0, shares=50.0, amount_nok=amount))

        orch = _FillOrch(broker)
        ohlc = _typical_ohlc(low=97.0)
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=ohlc):
            orch.run_fill_phase(trade_date=TODAY)

        assert broker.portfolio.cash_nok < initial_cash

    def test_cash_increases_after_sell_fill(self):
        broker = _make_broker(capital=100_000.0)
        broker.buy(TICKER, amount_nok=5_000.0, price_nok=100.0)
        cash_after_buy = broker.portfolio.cash_nok
        shares = broker.portfolio.positions[TICKER].shares

        broker.add_pending_order(
            _make_pending_sell(limit_price=105.0, shares=shares, amount_nok=shares * 105.0)
        )

        orch = _FillOrch(broker)
        with patch.object(orch.fill_simulator, "fetch_day_ohlc", return_value=_typical_ohlc(high=110.0)):
            orch.run_fill_phase(trade_date=TODAY)

        assert broker.portfolio.cash_nok > cash_after_buy


def _FillOrch(broker: PaperBroker) -> Orchestrator:
    """Minimal Orchestrator for fill-fase tester."""
    orch = Orchestrator.__new__(Orchestrator)
    orch.config = {}
    orch._start_capital = broker.portfolio.cash_nok
    orch._peak_value = broker.portfolio.total_value_nok
    orch._peak_prices = {}
    orch.broker = broker
    orch.fill_simulator = OHLCFillSimulator()
    orch.data_client = MagicMock()
    orch.memory = MagicMock()
    orch.memory.get_all_lessons.return_value = []
    orch.trade_logger = MagicMock()
    orch.scanner = MagicMock()
    orch.tech_analyst = MagicMock()
    orch.fund_analyst = MagicMock()
    orch.sent_analyst = MagicMock()
    orch.macro_analyst = MagicMock()
    orch.risk_manager = MagicMock()
    orch.portfolio_manager = MagicMock()
    return orch
