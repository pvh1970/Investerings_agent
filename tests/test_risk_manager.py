"""
Tester for RiskManager: Kelly Criterion, stop-loss, sektorkonsentrasjon, drawdown.
"""
import pytest
from datetime import datetime

from core.portfolio import Portfolio, Position, create_portfolio
from agents.risk_manager import RiskManager, PositionSizing, get_risk_manager


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def risk_manager() -> RiskManager:
    return RiskManager(
        stop_loss_pct=10.0,
        trailing_stop_pct=8.0,
        max_sector_concentration=35.0,
        min_confidence_to_buy=0.65,
        min_position_pct=3.0,
        max_position_pct=20.0,
        cash_reserve_pct=5.0,
        sector_map={"EQNR": "Energi", "DNB": "Finans", "NHY": "Materialer"},
    )


@pytest.fixture
def portfolio_100k() -> Portfolio:
    return create_portfolio(100_000.0)


def make_portfolio_with_position(
    ticker: str,
    shares: float,
    avg_cost: float,
    current_price: float,
    cash: float = 50_000.0,
) -> Portfolio:
    pos = Position(
        ticker=ticker,
        shares=shares,
        avg_cost_nok=avg_cost,
        current_price_nok=current_price,
        entry_date=datetime(2024, 1, 1),
    )
    from dataclasses import replace
    pf = Portfolio(cash_nok=cash)
    return replace(pf, positions={ticker: pos})


# ------------------------------------------------------------------
# assess_buy: ASK compliance
# ------------------------------------------------------------------


class TestAssessBuyASKCompliance:
    def test_non_eea_ticker_rejected(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="AAPL.US",
            current_price=180.0,
            portfolio=portfolio_100k,
            llm_confidence=0.9,
        )
        assert result.approved is False
        assert any("EEA" in r for r in result.reasons)

    def test_ol_ticker_not_rejected_for_compliance(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=280.0,
            portfolio=portfolio_100k,
            llm_confidence=0.9,
        )
        # Should not be rejected for compliance reason
        assert not any("ASK-avvist" in r for r in result.reasons)


# ------------------------------------------------------------------
# assess_buy: LLM confidence
# ------------------------------------------------------------------


class TestAssessBuyConfidence:
    def test_low_confidence_rejected(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=280.0,
            portfolio=portfolio_100k,
            llm_confidence=0.50,  # Below 0.65 threshold
        )
        assert result.approved is False
        assert any("konfidens" in r.lower() for r in result.reasons)

    def test_borderline_confidence_rejected(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=280.0,
            portfolio=portfolio_100k,
            llm_confidence=0.64,  # Just below threshold
        )
        assert result.approved is False

    def test_sufficient_confidence_passes(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=280.0,
            portfolio=portfolio_100k,
            llm_confidence=0.70,
        )
        # Confidence check should pass (may still fail other checks)
        assert not any("konfidens" in r.lower() for r in result.reasons)


# ------------------------------------------------------------------
# assess_buy: stop-loss prices
# ------------------------------------------------------------------


class TestAssessBuyStopLoss:
    def test_stop_loss_price_calculated(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=300.0,
            portfolio=portfolio_100k,
            llm_confidence=0.80,
        )
        # 10% stop-loss from 300 = 270
        assert result.stop_loss_price == pytest.approx(270.0)

    def test_trailing_stop_price_calculated(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_buy(
            ticker="EQNR.OL",
            current_price=300.0,
            portfolio=portfolio_100k,
            llm_confidence=0.80,
        )
        # 8% trailing from 300 = 276
        assert result.trailing_stop_price == pytest.approx(276.0)


# ------------------------------------------------------------------
# assess_sell
# ------------------------------------------------------------------


class TestAssessSell:
    def test_sell_existing_position_approved(self, risk_manager):
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 250.0, 280.0)
        result = risk_manager.assess_sell("EQNR.OL", pf, current_price=280.0)
        assert result.approved is True

    def test_sell_nonexistent_position_rejected(self, risk_manager, portfolio_100k):
        result = risk_manager.assess_sell("EQNR.OL", portfolio_100k, current_price=280.0)
        assert result.approved is False

    def test_ask_note_in_reasons(self, risk_manager):
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 250.0, 280.0)
        result = risk_manager.assess_sell("EQNR.OL", pf, current_price=280.0)
        assert any("ASK" in r for r in result.reasons)


# ------------------------------------------------------------------
# check_stop_losses: fixed stop
# ------------------------------------------------------------------


class TestStopLoss:
    def test_stop_loss_triggered(self, risk_manager):
        # Bought @ 200, current = 170 → loss 15% > 10% threshold
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 200.0, 200.0)
        triggers = risk_manager.check_stop_losses(pf, {"EQNR.OL": 170.0})
        assert len(triggers) == 1
        assert triggers[0][0] == "EQNR.OL"

    def test_stop_loss_not_triggered(self, risk_manager):
        # Bought @ 200, current = 185 → loss 7.5% < 10%
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 200.0, 200.0)
        triggers = risk_manager.check_stop_losses(pf, {"EQNR.OL": 185.0})
        assert len(triggers) == 0

    def test_stop_loss_exact_threshold(self, risk_manager):
        # Bought @ 200, current = 180 → loss exactly 10%
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 200.0, 200.0)
        triggers = risk_manager.check_stop_losses(pf, {"EQNR.OL": 180.0})
        assert len(triggers) == 1

    def test_trailing_stop_triggered_only_when_in_profit(self, risk_manager):
        # Bought @ 200, peak was 230 (in profit), now 210 → drop 8.7% from peak
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 200.0, 210.0)
        triggers = risk_manager.check_stop_losses(
            pf, {"EQNR.OL": 210.0}, peak_prices={"EQNR.OL": 230.0}
        )
        assert len(triggers) == 1

    def test_trailing_stop_not_triggered_below_entry(self, risk_manager):
        # Bought @ 200, peak never exceeded avg_cost → no trailing stop
        pf = make_portfolio_with_position("EQNR.OL", 100.0, 200.0, 190.0)
        triggers = risk_manager.check_stop_losses(
            pf, {"EQNR.OL": 190.0}, peak_prices={"EQNR.OL": 195.0}
        )
        # peak (195) <= avg_cost (200) → trailing stop not applied
        assert len(triggers) == 0

    def test_multiple_positions_multiple_triggers(self, risk_manager):
        from dataclasses import replace
        pos_eqnr = Position("EQNR.OL", 100.0, 200.0, 200.0, datetime.now())
        pos_dnb = Position("DNB.OL", 100.0, 150.0, 150.0, datetime.now())
        pf = replace(Portfolio(cash_nok=50_000.0), positions={"EQNR.OL": pos_eqnr, "DNB.OL": pos_dnb})
        # Both drop > 10%
        triggers = risk_manager.check_stop_losses(pf, {"EQNR.OL": 175.0, "DNB.OL": 130.0})
        tickers = [t[0] for t in triggers]
        assert "EQNR.OL" in tickers
        assert "DNB.OL" in tickers


# ------------------------------------------------------------------
# check_portfolio_drawdown
# ------------------------------------------------------------------


class TestPortfolioDrawdown:
    def test_no_warning_within_limit(self, risk_manager):
        result = risk_manager.check_portfolio_drawdown(95_000.0, 100_000.0)
        assert result is None

    def test_warning_at_75_pct_threshold(self, risk_manager):
        # 15% drawdown = 75% of 20% limit
        result = risk_manager.check_portfolio_drawdown(85_000.0, 100_000.0)
        assert result is not None
        assert "ADVARSEL" in result

    def test_stop_at_full_limit(self, risk_manager):
        # 20% drawdown = at limit
        result = risk_manager.check_portfolio_drawdown(80_000.0, 100_000.0)
        assert result is not None
        assert "STOPP" in result

    def test_no_check_when_peak_zero(self, risk_manager):
        result = risk_manager.check_portfolio_drawdown(0.0, 0.0)
        assert result is None


# ------------------------------------------------------------------
# sector_exposure
# ------------------------------------------------------------------


class TestSectorExposure:
    def test_single_sector(self, risk_manager):
        pos = Position("EQNR.OL", 100.0, 250.0, 250.0, datetime.now())
        from dataclasses import replace
        pf = replace(Portfolio(cash_nok=50_000.0), positions={"EQNR.OL": pos})
        exposure = risk_manager.sector_exposure(pf)
        # 100 × 250 = 25 000, total = 75 000 → ~33.3%
        assert "Energi" in exposure
        assert exposure["Energi"] == pytest.approx(33.3, abs=0.2)

    def test_unknown_ticker_defaults_to_annet(self, risk_manager):
        pos = Position("UNKNOWN.OL", 100.0, 100.0, 100.0, datetime.now())
        from dataclasses import replace
        pf = replace(Portfolio(cash_nok=50_000.0), positions={"UNKNOWN.OL": pos})
        exposure = risk_manager.sector_exposure(pf)
        assert "Annet" in exposure

    def test_empty_portfolio_returns_empty(self, risk_manager, portfolio_100k):
        exposure = risk_manager.sector_exposure(portfolio_100k)
        assert exposure == {}


# ------------------------------------------------------------------
# Kelly Criterion
# ------------------------------------------------------------------


class TestKellyCriterion:
    def test_kelly_positive_edge(self, risk_manager, portfolio_100k):
        sizing = risk_manager._kelly_position_size(
            ticker="EQNR.OL",
            portfolio=portfolio_100k,
            win_rate=0.60,
            avg_win_loss_ratio=1.5,
            technical_score=2.0,
            fundamental_score=1.0,
            sentiment_score=0.5,
        )
        assert sizing.recommended_amount_nok > 0
        # Kelly fraction should be positive
        assert sizing.kelly_fraction > 0

    def test_kelly_zero_edge_no_position(self, risk_manager, portfolio_100k):
        # p=0.4, b=1.0 → kelly = (0.4×1.0 - 0.6)/1.0 = -0.2 → clamped to 0
        sizing = risk_manager._kelly_position_size(
            ticker="EQNR.OL",
            portfolio=portfolio_100k,
            win_rate=0.40,
            avg_win_loss_ratio=1.0,
        )
        assert sizing.kelly_fraction == 0.0

    def test_kelly_capped_at_max_position_pct(self, risk_manager, portfolio_100k):
        # Very high win rate → kelly would exceed max, should be capped
        sizing = risk_manager._kelly_position_size(
            ticker="EQNR.OL",
            portfolio=portfolio_100k,
            win_rate=0.90,
            avg_win_loss_ratio=5.0,
        )
        max_allowed = portfolio_100k.total_value_nok * (risk_manager.max_position_pct / 100)
        assert sizing.recommended_amount_nok <= max_allowed

    def test_sector_warning_reduces_kelly(self, risk_manager, portfolio_100k):
        sizing_no_warning = risk_manager._kelly_position_size(
            "EQNR.OL", portfolio_100k, 0.60, 1.5, sector_warning=False
        )
        sizing_with_warning = risk_manager._kelly_position_size(
            "EQNR.OL", portfolio_100k, 0.60, 1.5, sector_warning=True
        )
        assert sizing_with_warning.recommended_amount_nok <= sizing_no_warning.recommended_amount_nok


# ------------------------------------------------------------------
# Signal convergence factor
# ------------------------------------------------------------------


class TestSignalConvergence:
    def test_all_positive_signals_high_factor(self, risk_manager):
        factor = risk_manager._signal_convergence_factor(2.0, 1.0, 0.5)
        assert factor == pytest.approx(1.2)

    def test_all_negative_signals_high_factor(self, risk_manager):
        # All bearish → consistent → high convergence factor
        factor = risk_manager._signal_convergence_factor(-2.0, -1.0, -0.5)
        assert factor == pytest.approx(1.2)

    def test_mixed_signals_low_factor(self, risk_manager):
        # One bullish, one bearish, one neutral → conflicting
        factor = risk_manager._signal_convergence_factor(2.0, -1.0, 0.0)
        assert factor == pytest.approx(0.7)

    def test_all_zero_signals_neutral(self, risk_manager):
        factor = risk_manager._signal_convergence_factor(0.0, 0.0, 0.0)
        assert factor == pytest.approx(1.0)


# ------------------------------------------------------------------
# get_risk_manager factory
# ------------------------------------------------------------------


def test_get_risk_manager_defaults():
    rm = get_risk_manager()
    assert isinstance(rm, RiskManager)
    assert rm.stop_loss_pct == 10.0


def test_get_risk_manager_from_config():
    config = {
        "risk": {
            "stop_loss_pct": 8.0,
            "trailing_stop_pct": 6.0,
            "max_portfolio_drawdown_pct": 15.0,
            "max_sector_concentration": 30.0,
            "min_confidence_to_buy": 0.70,
        },
        "portfolio": {
            "min_position_pct": 5.0,
            "max_position_pct": 15.0,
            "cash_reserve_pct": 10.0,
        },
        "sectors": {
            "energi": ["EQNR.OL", "SUBC.OL"],
            "finans": ["DNB.OL"],
        },
    }
    rm = get_risk_manager(config)
    assert rm.stop_loss_pct == 8.0
    assert rm.trailing_stop_pct == 6.0
    assert rm.max_portfolio_drawdown_pct == 15.0
    assert rm.min_confidence_to_buy == 0.70
    assert rm.cash_reserve_pct == 10.0
    # Sector map populated
    assert rm._sector_map.get("EQNR") == "Energi"
    assert rm._sector_map.get("DNB") == "Finans"
