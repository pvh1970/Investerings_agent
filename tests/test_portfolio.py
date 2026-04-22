"""
Tester for Portfolio og Position: immutabilitet, P&L, add/reduce-logikk.
"""
import pytest
from datetime import datetime

from core.portfolio import Portfolio, Position, create_portfolio


@pytest.fixture
def empty_portfolio() -> Portfolio:
    return create_portfolio(100_000.0)


@pytest.fixture
def position_eqnr() -> Position:
    return Position(
        ticker="EQNR.OL",
        shares=100.0,
        avg_cost_nok=250.0,
        current_price_nok=250.0,
        entry_date=datetime(2024, 1, 1),
    )


@pytest.fixture
def portfolio_with_eqnr(empty_portfolio, position_eqnr) -> Portfolio:
    return empty_portfolio.add_position("EQNR.OL", 100.0, 250.0, fee_nok=25.0)


# ------------------------------------------------------------------
# Position properties
# ------------------------------------------------------------------


class TestPosition:
    def test_cost_basis(self, position_eqnr):
        assert position_eqnr.cost_basis_nok == pytest.approx(25_000.0)

    def test_market_value_at_entry(self, position_eqnr):
        assert position_eqnr.market_value_nok == pytest.approx(25_000.0)

    def test_unrealized_gain_zero_at_entry(self, position_eqnr):
        assert position_eqnr.unrealized_gain_nok == pytest.approx(0.0)

    def test_unrealized_gain_positive(self, position_eqnr):
        pos = position_eqnr.with_price(300.0)
        assert pos.unrealized_gain_nok == pytest.approx(5_000.0)
        assert pos.unrealized_gain_pct == pytest.approx(20.0)

    def test_unrealized_gain_negative(self, position_eqnr):
        pos = position_eqnr.with_price(200.0)
        assert pos.unrealized_gain_nok == pytest.approx(-5_000.0)
        assert pos.unrealized_gain_pct == pytest.approx(-20.0)

    def test_with_price_returns_new_instance(self, position_eqnr):
        new_pos = position_eqnr.with_price(300.0)
        assert new_pos is not position_eqnr
        assert position_eqnr.current_price_nok == 250.0  # Original unchanged

    def test_with_additional_shares_updates_avg_cost(self, position_eqnr):
        # 100 shares @ 250 + 100 shares @ 300 → avg = 275
        new_pos = position_eqnr.with_additional_shares(100.0, 300.0)
        assert new_pos.shares == pytest.approx(200.0)
        assert new_pos.avg_cost_nok == pytest.approx(275.0)

    def test_with_additional_shares_returns_new_instance(self, position_eqnr):
        new_pos = position_eqnr.with_additional_shares(50.0, 260.0)
        assert new_pos is not position_eqnr
        assert position_eqnr.shares == 100.0  # Original unchanged

    def test_unrealized_gain_pct_zero_basis(self):
        pos = Position("X.OL", shares=0.0, avg_cost_nok=0.0, current_price_nok=100.0, entry_date=datetime.now())
        assert pos.unrealized_gain_pct == 0.0


# ------------------------------------------------------------------
# Portfolio immutability
# ------------------------------------------------------------------


class TestPortfolioImmutability:
    def test_add_position_returns_new_portfolio(self, empty_portfolio):
        new_pf = empty_portfolio.add_position("EQNR.OL", 10.0, 250.0, fee_nok=25.0)
        assert new_pf is not empty_portfolio

    def test_original_unchanged_after_add(self, empty_portfolio):
        original_cash = empty_portfolio.cash_nok
        empty_portfolio.add_position("EQNR.OL", 10.0, 250.0, fee_nok=25.0)
        assert empty_portfolio.cash_nok == original_cash

    def test_reduce_position_returns_new_portfolio(self, portfolio_with_eqnr):
        new_pf, _ = portfolio_with_eqnr.reduce_position("EQNR.OL", 50.0, 260.0, fee_nok=25.0)
        assert new_pf is not portfolio_with_eqnr

    def test_update_prices_returns_new_portfolio(self, portfolio_with_eqnr):
        new_pf = portfolio_with_eqnr.update_prices({"EQNR.OL": 300.0})
        assert new_pf is not portfolio_with_eqnr

    def test_deposit_returns_new_portfolio(self, empty_portfolio):
        new_pf = empty_portfolio.deposit(10_000.0)
        assert new_pf is not empty_portfolio


# ------------------------------------------------------------------
# Portfolio add_position
# ------------------------------------------------------------------


class TestAddPosition:
    def test_cash_reduced_by_total_cost(self, empty_portfolio):
        # 100 shares × 250 NOK + 25 NOK fee = 25 025 NOK deducted
        pf = empty_portfolio.add_position("EQNR.OL", 100.0, 250.0, fee_nok=25.0)
        assert pf.cash_nok == pytest.approx(100_000.0 - 25_025.0)

    def test_position_created(self, empty_portfolio):
        pf = empty_portfolio.add_position("EQNR.OL", 100.0, 250.0)
        assert "EQNR.OL" in pf.positions
        assert pf.positions["EQNR.OL"].shares == pytest.approx(100.0)

    def test_add_to_existing_position_updates_avg_cost(self, portfolio_with_eqnr):
        # Portfolio has 100 shares @ 250. Buy 100 more @ 300 → avg = 275
        pf = portfolio_with_eqnr.add_position("EQNR.OL", 100.0, 300.0)
        pos = pf.positions["EQNR.OL"]
        assert pos.shares == pytest.approx(200.0)
        assert pos.avg_cost_nok == pytest.approx(275.0)

    def test_insufficient_cash_raises(self, empty_portfolio):
        with pytest.raises(ValueError, match="Ikke nok kontanter"):
            empty_portfolio.add_position("EQNR.OL", 1000.0, 250.0)  # 250 000 > 100 000

    def test_multiple_positions(self, empty_portfolio):
        pf = empty_portfolio.add_position("EQNR.OL", 10.0, 250.0)
        pf = pf.add_position("DNB.OL", 20.0, 200.0)
        assert pf.num_positions == 2


# ------------------------------------------------------------------
# Portfolio reduce_position
# ------------------------------------------------------------------


class TestReducePosition:
    def test_sell_partial_reduces_shares(self, portfolio_with_eqnr):
        pf, _ = portfolio_with_eqnr.reduce_position("EQNR.OL", 50.0, 260.0)
        assert pf.positions["EQNR.OL"].shares == pytest.approx(50.0)

    def test_sell_all_removes_position(self, portfolio_with_eqnr):
        pf, _ = portfolio_with_eqnr.reduce_position("EQNR.OL", 100.0, 260.0)
        assert "EQNR.OL" not in pf.positions

    def test_cash_increases_after_sell(self, portfolio_with_eqnr):
        cash_before = portfolio_with_eqnr.cash_nok
        pf, _ = portfolio_with_eqnr.reduce_position("EQNR.OL", 50.0, 260.0, fee_nok=25.0)
        # 50 shares × 260 − 25 fee = 12 975 NOK proceeds
        assert pf.cash_nok == pytest.approx(cash_before + 12_975.0)

    def test_realized_gain_positive(self, portfolio_with_eqnr):
        # Bought @ 250, sell @ 300 → gain = 50 shares × 50 = 2500 − fee
        _, gain = portfolio_with_eqnr.reduce_position("EQNR.OL", 50.0, 300.0, fee_nok=25.0)
        assert gain == pytest.approx(50.0 * 50.0 - 25.0)  # 2 475 NOK

    def test_realized_gain_negative(self, portfolio_with_eqnr):
        # Bought @ 250, sell @ 200 → loss
        _, gain = portfolio_with_eqnr.reduce_position("EQNR.OL", 50.0, 200.0, fee_nok=25.0)
        assert gain < 0

    def test_sell_nonexistent_raises(self, empty_portfolio):
        with pytest.raises(ValueError, match="Ingen posisjon"):
            empty_portfolio.reduce_position("EQNR.OL", 10.0, 250.0)


# ------------------------------------------------------------------
# Portfolio aggregated properties
# ------------------------------------------------------------------


class TestPortfolioAggregates:
    def test_total_value_cash_only(self, empty_portfolio):
        assert empty_portfolio.total_value_nok == pytest.approx(100_000.0)

    def test_total_value_includes_positions(self, portfolio_with_eqnr):
        # Cash (100 000 - 25 025) + positions (100 × 250) = 100 000 − 25 = 99 975
        assert portfolio_with_eqnr.total_value_nok == pytest.approx(100_000.0 - 25.0)  # Only fee deducted

    def test_positions_value_zero_when_empty(self, empty_portfolio):
        assert empty_portfolio.positions_value_nok == 0.0

    def test_unrealized_gain_after_price_increase(self, portfolio_with_eqnr):
        pf = portfolio_with_eqnr.update_prices({"EQNR.OL": 300.0})
        # 100 shares: from 250 to 300 = 5000 NOK gain
        assert pf.total_unrealized_gain_nok == pytest.approx(5_000.0)

    def test_cash_pct_calculation(self, portfolio_with_eqnr):
        total = portfolio_with_eqnr.total_value_nok
        expected_cash_pct = portfolio_with_eqnr.cash_nok / total * 100
        assert portfolio_with_eqnr.cash_pct == pytest.approx(expected_cash_pct)

    def test_cash_pct_100_when_no_positions(self, empty_portfolio):
        assert empty_portfolio.cash_pct == pytest.approx(100.0)

    def test_num_positions(self, portfolio_with_eqnr):
        assert portfolio_with_eqnr.num_positions == 1

    def test_allocation_includes_cash(self, portfolio_with_eqnr):
        alloc = portfolio_with_eqnr.allocation()
        assert "__CASH__" in alloc
        assert "EQNR.OL" in alloc


# ------------------------------------------------------------------
# Portfolio deposit and shielding
# ------------------------------------------------------------------


class TestPortfolioDeposit:
    def test_deposit_increases_cash(self, empty_portfolio):
        pf = empty_portfolio.deposit(10_000.0)
        assert pf.cash_nok == pytest.approx(110_000.0)

    def test_deposit_tracks_annual_total(self, empty_portfolio):
        pf = empty_portfolio.deposit(10_000.0)
        # Initial deposit was 100 000 at creation
        assert pf.deposits_this_year_nok == pytest.approx(110_000.0)

    def test_reset_annual_deposits(self, empty_portfolio):
        pf = empty_portfolio.deposit(10_000.0)
        pf = pf.reset_annual_deposits()
        assert pf.deposits_this_year_nok == 0.0

    def test_add_shielding(self, empty_portfolio):
        pf = empty_portfolio.add_shielding(3_500.0)
        assert pf.accumulated_shielding_nok == pytest.approx(3_500.0)


# ------------------------------------------------------------------
# Max drawdown
# ------------------------------------------------------------------


class TestMaxDrawdown:
    def test_no_drawdown(self, empty_portfolio):
        values = [100_000.0, 110_000.0, 120_000.0]
        assert empty_portfolio.max_drawdown(values) == pytest.approx(0.0)

    def test_drawdown_calculation(self, empty_portfolio):
        # Peak 120k, drops to 90k → drawdown = 25%
        values = [100_000.0, 120_000.0, 90_000.0]
        dd = empty_portfolio.max_drawdown(values)
        assert dd == pytest.approx(25.0)

    def test_empty_history(self, empty_portfolio):
        assert empty_portfolio.max_drawdown([]) == 0.0

    def test_single_value(self, empty_portfolio):
        assert empty_portfolio.max_drawdown([100_000.0]) == 0.0


# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------


class TestPortfolioSummary:
    def test_summary_has_required_keys(self, empty_portfolio):
        summary = empty_portfolio.summary()
        for key in ["total_value_nok", "cash_nok", "positions_value_nok", "num_positions"]:
            assert key in summary

    def test_summary_positions_dict(self, portfolio_with_eqnr):
        summary = portfolio_with_eqnr.summary()
        assert "EQNR.OL" in summary["positions"]


# ------------------------------------------------------------------
# create_portfolio factory
# ------------------------------------------------------------------


def test_create_portfolio_sets_capital():
    pf = create_portfolio(500_000.0)
    assert pf.cash_nok == pytest.approx(500_000.0)
    assert pf.deposits_this_year_nok == pytest.approx(500_000.0)
    assert pf.num_positions == 0
