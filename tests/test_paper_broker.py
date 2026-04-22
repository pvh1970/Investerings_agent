"""
Tester for PaperBroker: gebyrberegning, slippage, kjøp/salg, stop-loss.
"""
import pytest

from execution.paper_broker import PaperBroker, BrokerConfig, OrderStatus, OrderSide


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def broker() -> PaperBroker:
    return PaperBroker(start_capital_nok=100_000.0)


@pytest.fixture
def broker_with_position(broker) -> PaperBroker:
    broker.buy("EQNR.OL", amount_nok=20_000.0, price_nok=200.0, reasoning="test")
    return broker


# ------------------------------------------------------------------
# Gebyrberegning
# ------------------------------------------------------------------


class TestFeeCalculation:
    def test_min_fee_applied_for_small_amount(self, broker):
        fee = broker.calculate_fee(10_000.0)
        # 10 000 × 0.00075 = 7.5 < 25 → min 25 NOK
        assert fee == pytest.approx(25.0)

    def test_percentage_fee_for_large_amount(self, broker):
        fee = broker.calculate_fee(100_000.0)
        # 100 000 × 0.00075 = 75 NOK
        assert fee == pytest.approx(75.0)

    def test_exact_breakeven_fee(self, broker):
        # 25 / 0.00075 = 33 333.33 NOK → percentage = min fee
        fee = broker.calculate_fee(33_333.34)
        assert fee >= 25.0  # At least min fee

    def test_custom_broker_config_min_fee(self):
        config = BrokerConfig(name="saxo", fee_pct=0.0008, min_fee_nok=10.0)
        b = PaperBroker(broker_config=config)
        fee = b.calculate_fee(1_000.0)
        # 1000 × 0.0008 = 0.8 < 10 → min 10 NOK
        assert fee == pytest.approx(10.0)


# ------------------------------------------------------------------
# Slippage
# ------------------------------------------------------------------


class TestSlippage:
    def test_buy_slippage_increases_price(self, broker):
        price = broker.apply_slippage(200.0, OrderSide.BUY)
        # 0.1% slippage → 200 × 1.001 = 200.2
        assert price == pytest.approx(200.2)

    def test_sell_slippage_decreases_price(self, broker):
        price = broker.apply_slippage(200.0, OrderSide.SELL)
        # 0.1% slippage → 200 × 0.999 = 199.8
        assert price == pytest.approx(199.8)

    def test_no_slippage_config(self):
        config = BrokerConfig(slippage_pct=0.0)
        b = PaperBroker(broker_config=config)
        assert b.apply_slippage(200.0, OrderSide.BUY) == pytest.approx(200.0)
        assert b.apply_slippage(200.0, OrderSide.SELL) == pytest.approx(200.0)


# ------------------------------------------------------------------
# Buy
# ------------------------------------------------------------------


class TestBuy:
    def test_buy_filled_status(self, broker):
        order = broker.buy("EQNR.OL", amount_nok=10_000.0, price_nok=200.0)
        assert order.status == OrderStatus.FILLED

    def test_buy_deducts_cash(self, broker):
        cash_before = broker.portfolio.cash_nok
        order = broker.buy("EQNR.OL", amount_nok=10_000.0, price_nok=200.0)
        assert broker.portfolio.cash_nok < cash_before
        # Cash reduced by amount + fee
        expected_deduction = 10_000.0 + order.fee_nok
        assert broker.portfolio.cash_nok == pytest.approx(cash_before - expected_deduction)

    def test_buy_creates_position(self, broker):
        broker.buy("EQNR.OL", amount_nok=20_000.0, price_nok=200.0)
        assert "EQNR.OL" in broker.portfolio.positions

    def test_buy_shares_calculated_with_slippage(self, broker):
        order = broker.buy("EQNR.OL", amount_nok=20_000.0, price_nok=200.0)
        exec_price = 200.0 * 1.001  # 0.1% slippage
        expected_shares = 20_000.0 / exec_price
        assert order.shares == pytest.approx(expected_shares)

    def test_buy_rejected_insufficient_cash(self, broker):
        order = broker.buy("EQNR.OL", amount_nok=150_000.0, price_nok=200.0)
        assert order.status == OrderStatus.REJECTED
        assert order.shares == 0

    def test_buy_rejected_does_not_create_position(self, broker):
        broker.buy("EQNR.OL", amount_nok=150_000.0, price_nok=200.0)
        assert "EQNR.OL" not in broker.portfolio.positions

    def test_buy_rejected_does_not_deduct_cash(self, broker):
        cash_before = broker.portfolio.cash_nok
        broker.buy("EQNR.OL", amount_nok=150_000.0, price_nok=200.0)
        assert broker.portfolio.cash_nok == cash_before

    def test_buy_order_added_to_history_when_filled(self, broker):
        broker.buy("EQNR.OL", amount_nok=10_000.0, price_nok=200.0)
        filled = [o for o in broker.order_history if o.status == OrderStatus.FILLED]
        assert len(filled) == 1

    def test_buy_rejected_not_in_filled_history(self, broker):
        broker.buy("EQNR.OL", amount_nok=200_000.0, price_nok=200.0)
        filled = [o for o in broker.order_history if o.status == OrderStatus.FILLED]
        assert len(filled) == 0


# ------------------------------------------------------------------
# Sell
# ------------------------------------------------------------------


class TestSell:
    def test_sell_all_removes_position(self, broker_with_position):
        broker_with_position.sell("EQNR.OL", price_nok=220.0, sell_all=True)
        assert "EQNR.OL" not in broker_with_position.portfolio.positions

    def test_sell_partial_reduces_position(self, broker_with_position):
        shares_before = broker_with_position.portfolio.positions["EQNR.OL"].shares
        broker_with_position.sell("EQNR.OL", shares=shares_before / 2, price_nok=220.0)
        shares_after = broker_with_position.portfolio.positions["EQNR.OL"].shares
        assert shares_after == pytest.approx(shares_before / 2, rel=0.01)

    def test_sell_increases_cash(self, broker_with_position):
        cash_before = broker_with_position.portfolio.cash_nok
        broker_with_position.sell("EQNR.OL", price_nok=220.0, sell_all=True)
        assert broker_with_position.portfolio.cash_nok > cash_before

    def test_sell_with_gain_recorded(self, broker_with_position):
        order = broker_with_position.sell("EQNR.OL", price_nok=250.0, sell_all=True)
        assert order.realized_gain_nok > 0

    def test_sell_with_loss_recorded(self, broker_with_position):
        order = broker_with_position.sell("EQNR.OL", price_nok=150.0, sell_all=True)
        assert order.realized_gain_nok < 0

    def test_sell_nonexistent_position_rejected(self, broker):
        order = broker.sell("DNB.OL", price_nok=200.0, sell_all=True)
        assert order.status == OrderStatus.REJECTED

    def test_sell_uses_slippage(self, broker_with_position):
        order = broker_with_position.sell("EQNR.OL", price_nok=200.0, sell_all=True)
        # Execution price should be lower than quoted (sell slippage)
        assert order.price_nok < 200.0

    def test_sell_status_filled(self, broker_with_position):
        order = broker_with_position.sell("EQNR.OL", price_nok=220.0, sell_all=True)
        assert order.status == OrderStatus.FILLED

    def test_sell_fee_applied(self, broker_with_position):
        order = broker_with_position.sell("EQNR.OL", price_nok=220.0, sell_all=True)
        assert order.fee_nok >= 25.0


# ------------------------------------------------------------------
# Update prices
# ------------------------------------------------------------------


class TestUpdatePrices:
    def test_update_prices_reflects_in_portfolio(self, broker_with_position):
        broker_with_position.update_prices({"EQNR.OL": 300.0})
        pos = broker_with_position.portfolio.positions["EQNR.OL"]
        assert pos.current_price_nok == pytest.approx(300.0)

    def test_update_prices_snapshots_portfolio(self, broker_with_position):
        history_len_before = len(broker_with_position.portfolio_history)
        broker_with_position.update_prices({"EQNR.OL": 300.0})
        assert len(broker_with_position.portfolio_history) == history_len_before + 1


# ------------------------------------------------------------------
# Stop-loss check
# ------------------------------------------------------------------


class TestBrokerStopLoss:
    def test_stop_loss_triggers_at_threshold(self, broker_with_position):
        # EQNR bought around 200.2 (with slippage). Drop to 170 = ~15% loss
        triggered = broker_with_position.check_stop_losses({"EQNR.OL": 170.0}, stop_loss_pct=10.0)
        assert "EQNR.OL" in triggered

    def test_stop_loss_not_triggered_below_threshold(self, broker_with_position):
        # Drop to 192 = ~4% loss
        triggered = broker_with_position.check_stop_losses({"EQNR.OL": 192.0}, stop_loss_pct=10.0)
        assert "EQNR.OL" not in triggered

    def test_stop_loss_empty_portfolio(self, broker):
        triggered = broker.check_stop_losses({"EQNR.OL": 100.0}, stop_loss_pct=10.0)
        assert triggered == []


# ------------------------------------------------------------------
# Performance summary
# ------------------------------------------------------------------


class TestPerformanceSummary:
    def test_summary_has_required_keys(self, broker):
        summary = broker.performance_summary(100_000.0)
        for key in [
            "start_value_nok", "current_value_nok", "total_return_pct",
            "total_fees_nok", "num_trades", "num_positions",
        ]:
            assert key in summary

    def test_summary_zero_return_no_trades(self, broker):
        summary = broker.performance_summary(100_000.0)
        assert summary["total_return_pct"] == pytest.approx(0.0)
        assert summary["num_trades"] == 0

    def test_summary_fees_after_buy(self, broker):
        broker.buy("EQNR.OL", amount_nok=50_000.0, price_nok=200.0)
        summary = broker.performance_summary(100_000.0)
        assert summary["total_fees_nok"] >= 25.0  # At least min fee

    def test_summary_realized_gain_after_profitable_sell(self, broker):
        broker.buy("EQNR.OL", amount_nok=20_000.0, price_nok=200.0)
        broker.sell("EQNR.OL", price_nok=300.0, sell_all=True)
        summary = broker.performance_summary(100_000.0)
        assert summary["realized_gain_nok"] > 0


# ------------------------------------------------------------------
# Trade history
# ------------------------------------------------------------------


class TestTradeHistory:
    def test_trade_history_empty_at_start(self, broker):
        # order_history is empty; get_trade_history returns []
        assert broker.get_trade_history() == []

    def test_trade_history_after_buy(self, broker):
        broker.buy("EQNR.OL", amount_nok=10_000.0, price_nok=200.0)
        history = broker.get_trade_history()
        assert len(history) == 1
        assert history[0]["side"] == "BUY"
        assert history[0]["ticker"] == "EQNR.OL"

    def test_trade_history_after_buy_and_sell(self, broker_with_position):
        broker_with_position.sell("EQNR.OL", price_nok=220.0, sell_all=True)
        history = broker_with_position.get_trade_history()
        sides = [h["side"] for h in history]
        assert "BUY" in sides
        assert "SELL" in sides

    def test_trade_history_contains_required_fields(self, broker):
        broker.buy("EQNR.OL", amount_nok=10_000.0, price_nok=200.0)
        entry = broker.get_trade_history()[0]
        for field in ["order_id", "timestamp", "ticker", "side", "shares", "price_nok", "fee_nok", "status"]:
            assert field in entry
