"""
Tester for ASK-motoren: EEA-compliance, innskuddsgrenser, skjermingsfradrag og uttaksskatt.
"""
import pytest

from core.ask_engine import (
    ASKEngine,
    ASK_ANNUAL_LIMIT_NOK,
    WITHDRAWAL_TAX_RATE,
    DEFAULT_RISK_FREE_RATE,
    get_engine,
)


@pytest.fixture
def engine() -> ASKEngine:
    return ASKEngine()


# ------------------------------------------------------------------
# EEA-compliance
# ------------------------------------------------------------------


class TestEEAEligibility:
    def test_oslo_bors_ol_suffix_eligible(self, engine):
        assert engine.is_eea_eligible("EQNR.OL") is True

    def test_ol_suffix_case_insensitive(self, engine):
        assert engine.is_eea_eligible("eqnr.ol") is True

    def test_oslo_bors_ose_suffix_eligible(self, engine):
        assert engine.is_eea_eligible("DNB.OSE") is True

    def test_stockholm_eligible(self, engine):
        assert engine.is_eea_eligible("ERIC.ST") is True

    def test_paris_eligible(self, engine):
        assert engine.is_eea_eligible("AIR.PA") is True

    def test_frankfurt_eligible(self, engine):
        assert engine.is_eea_eligible("SAP.DE") is True

    def test_us_not_eligible(self, engine):
        assert engine.is_eea_eligible("AAPL.US") is False

    def test_london_not_eligible(self, engine):
        assert engine.is_eea_eligible("BP.L") is False

    def test_tokyo_not_eligible(self, engine):
        assert engine.is_eea_eligible("7203.T") is False

    def test_hong_kong_not_eligible(self, engine):
        assert engine.is_eea_eligible("0700.HK") is False

    def test_filter_keeps_only_eligible(self, engine):
        tickers = ["EQNR.OL", "AAPL.US", "DNB.OL", "BP.L", "TEL.OL"]
        result = engine.filter_eea_eligible(tickers)
        assert result == ["EQNR.OL", "DNB.OL", "TEL.OL"]

    def test_filter_all_eligible(self, engine):
        tickers = ["EQNR.OL", "DNB.OL", "NHY.OL"]
        result = engine.filter_eea_eligible(tickers)
        assert result == tickers

    def test_filter_empty_list(self, engine):
        assert engine.filter_eea_eligible([]) == []


# ------------------------------------------------------------------
# Innskuddsgrense
# ------------------------------------------------------------------


class TestDepositLimit:
    def test_can_deposit_within_limit(self, engine):
        assert engine.can_deposit(50_000.0, 100_000.0) is True

    def test_can_deposit_exact_limit(self, engine):
        assert engine.can_deposit(74_200.0, 100_000.0) is True  # Sum = 174 200

    def test_cannot_deposit_over_limit(self, engine):
        assert engine.can_deposit(80_000.0, 100_000.0) is False  # Sum = 180 000 > 174 200

    def test_available_deposit_full_room(self, engine):
        avail = engine.available_deposit_nok(0.0)
        assert avail == ASK_ANNUAL_LIMIT_NOK

    def test_available_deposit_partial_room(self, engine):
        avail = engine.available_deposit_nok(100_000.0)
        assert avail == pytest.approx(74_200.0)

    def test_available_deposit_no_room(self, engine):
        avail = engine.available_deposit_nok(200_000.0)
        assert avail == 0.0

    def test_available_deposit_at_limit(self, engine):
        avail = engine.available_deposit_nok(ASK_ANNUAL_LIMIT_NOK)
        assert avail == 0.0


# ------------------------------------------------------------------
# Skjermingsfradrag
# ------------------------------------------------------------------


class TestShielding:
    def test_annual_shielding_with_default_rate(self, engine):
        # rate = 4.0%, minus 0.5pp = 3.5%
        shielding = engine.calculate_annual_shielding(100_000.0)
        assert shielding == pytest.approx(3_500.0)

    def test_annual_shielding_zero_capital(self, engine):
        assert engine.calculate_annual_shielding(0.0) == 0.0

    def test_annual_shielding_low_rate_clamps_to_zero(self):
        # Hvis risikofri rente er under 0.5 pp → ingen fradrag
        eng = ASKEngine(risk_free_rate=0.004)  # 0.4% < 0.5%
        assert eng.calculate_annual_shielding(100_000.0) == 0.0

    def test_accumulate_shielding_adds_to_existing(self, engine):
        accumulated = engine.accumulate_shielding(
            current_accumulated_nok=5_000.0,
            capital_nok=100_000.0,
        )
        # Eksisterende 5000 + ny 3500 = 8500
        assert accumulated == pytest.approx(8_500.0)

    def test_accumulate_shielding_from_zero(self, engine):
        accumulated = engine.accumulate_shielding(0.0, 100_000.0)
        assert accumulated == pytest.approx(3_500.0)


# ------------------------------------------------------------------
# Uttaksskatt
# ------------------------------------------------------------------


class TestWithdrawalTax:
    def test_no_gain_no_tax(self, engine):
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=100_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=5_000.0,
        )
        assert result["tax"] == 0.0
        assert result["taxable_gain"] == 0.0
        assert result["gross_gain"] == 0.0
        assert result["net_after_tax"] == pytest.approx(100_000.0)

    def test_full_gain_no_shielding(self, engine):
        # Uttak 150k, kostpris 100k, ingen fradrag → 50k skattepliktig
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=150_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=0.0,
        )
        assert result["gross_gain"] == pytest.approx(50_000.0)
        assert result["taxable_gain"] == pytest.approx(50_000.0)
        assert result["tax"] == pytest.approx(50_000.0 * WITHDRAWAL_TAX_RATE)

    def test_gain_with_shielding_reduces_taxable(self, engine):
        # 50k gevinst, 10k skjermingsfradrag → 40k skattepliktig
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=150_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=10_000.0,
        )
        assert result["shielding_used"] == pytest.approx(10_000.0)
        assert result["taxable_gain"] == pytest.approx(40_000.0)
        assert result["tax"] == pytest.approx(40_000.0 * WITHDRAWAL_TAX_RATE)

    def test_shielding_caps_at_gross_gain(self, engine):
        # 5k gevinst men 20k fradrag → kun 5k fradrag brukt, 0 skatt
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=105_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=20_000.0,
        )
        assert result["shielding_used"] == pytest.approx(5_000.0)
        assert result["taxable_gain"] == 0.0
        assert result["tax"] == 0.0

    def test_loss_no_tax(self, engine):
        # Tap ved uttak → ingen skatt
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=80_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=0.0,
        )
        assert result["gross_gain"] == 0.0
        assert result["tax"] == 0.0

    def test_net_after_tax_calculation(self, engine):
        # Netto = uttak - skatt
        result = engine.calculate_withdrawal_tax(
            withdrawal_nok=120_000.0,
            cost_basis_nok=100_000.0,
            accumulated_shielding_nok=0.0,
        )
        expected_net = 120_000.0 - (20_000.0 * WITHDRAWAL_TAX_RATE)
        assert result["net_after_tax"] == pytest.approx(expected_net)


# ------------------------------------------------------------------
# Rebalansering
# ------------------------------------------------------------------


class TestRebalancing:
    def test_rebalancing_cost_with_small_trade(self, engine):
        trades = [{"amount_nok": 5_000.0}]
        cost = engine.rebalancing_cost(trades)
        # 5000 × 0.00075 = 3.75 < 25 → min fee applies
        assert cost == 25.0

    def test_rebalancing_cost_with_large_trade(self, engine):
        trades = [{"amount_nok": 100_000.0}]
        cost = engine.rebalancing_cost(trades)
        # 100 000 × 0.00075 = 75 NOK
        assert cost == pytest.approx(75.0)

    def test_rebalancing_cost_multiple_trades(self, engine):
        trades = [
            {"amount_nok": 100_000.0},  # 75 NOK
            {"amount_nok": 5_000.0},    # 25 NOK (min)
        ]
        cost = engine.rebalancing_cost(trades)
        assert cost == pytest.approx(100.0)

    def test_is_rebalancing_worthwhile_large_diff(self, engine):
        current = {"EQNR.OL": 10.0, "DNB.OL": 10.0}
        target = {"EQNR.OL": 20.0, "DNB.OL": 10.0}
        result = engine.is_rebalancing_worthwhile(
            current_allocation=current,
            target_allocation=target,
            portfolio_value=200_000.0,
        )
        assert result["num_trades"] == 1

    def test_is_rebalancing_worthwhile_no_significant_diff(self, engine):
        current = {"EQNR.OL": 10.0}
        target = {"EQNR.OL": 11.0}  # 1% diff < threshold 2%
        result = engine.is_rebalancing_worthwhile(
            current_allocation=current,
            target_allocation=target,
            portfolio_value=100_000.0,
        )
        assert result["num_trades"] == 0


# ------------------------------------------------------------------
# Singleton
# ------------------------------------------------------------------


def test_get_engine_returns_same_instance():
    e1 = get_engine()
    e2 = get_engine()
    assert e1 is e2
