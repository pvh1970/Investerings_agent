"""
ASK-motor: Regler og beregninger for Aksjesparekonto.

Nøkkelregler:
- Kun EEA-domisilterte aksjer og aksjefond (min 80% egenkapital)
- Ingen skatt ved intern rebalansering
- Uttaksskatt: 37.84% på gevinst over skjermingsfradrag
- Skjermingsfradrag akkumuleres årlig (kapital × risikofri rente)
- Innskuddsgrense 2026: 174 200 NOK
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional


# Alle Oslo Børs-listede norske aksjer er EEA-eligible
# .OL suffix = Oslo Børs = alltid innenfor EEA
EEA_EXCHANGE_SUFFIXES = {".OL", ".OSE", ".OB"}

# Andre EEA-børser (hvis agenten skulle handle disse)
EEA_OTHER_SUFFIXES = {
    ".ST",   # Stockholm
    ".CO",   # København
    ".HE",   # Helsinki
    ".AS",   # Amsterdam
    ".PA",   # Paris
    ".DE",   # Frankfurt
    ".MI",   # Milano
    ".MC",   # Madrid
}

# Ikke-EEA (aldri tillatt i ASK)
NON_EEA_SUFFIXES = {".US", ".L", ".T", ".HK", ".SS", ".SZ"}


@dataclass
class ASKState:
    """Tilstand for en aksjesparekonto."""
    account_id: str
    year: int = field(default_factory=lambda: date.today().year)
    deposits_this_year_nok: float = 0.0
    cost_basis_nok: float = 0.0                  # Totalt innbetalt kapital
    accumulated_shielding_nok: float = 0.0        # Akkumulert skjermingsfradrag
    unrealized_gain_nok: float = 0.0
    total_value_nok: float = 0.0

    @property
    def remaining_deposit_room_nok(self) -> float:
        """Gjenværende innskuddsrom dette året."""
        return max(0.0, ASK_ANNUAL_LIMIT_NOK - self.deposits_this_year_nok)


# Konstanter (2026)
ASK_ANNUAL_LIMIT_NOK = 174_200.0
WITHDRAWAL_TAX_RATE = 0.3784
DEFAULT_RISK_FREE_RATE = 0.040  # Norges Bank styringsrente ~4%


class ASKEngine:
    """
    Håndterer ASK-regler, compliance-sjekk og skatteberegninger.
    """

    def __init__(
        self,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        annual_limit_nok: float = ASK_ANNUAL_LIMIT_NOK,
    ):
        self.risk_free_rate = risk_free_rate
        self.annual_limit_nok = annual_limit_nok

    # ------------------------------------------------------------------
    # EEA-compliance
    # ------------------------------------------------------------------

    def is_eea_eligible(self, ticker: str) -> bool:
        """
        Sjekk om et verdipapir er tillatt i ASK (EEA-domisiltert).

        Alle .OL-aksjer er alltid EEA-eligible.
        """
        ticker_upper = ticker.upper()
        for suffix in EEA_EXCHANGE_SUFFIXES:
            if ticker_upper.endswith(suffix.upper()):
                return True
        for suffix in EEA_OTHER_SUFFIXES:
            if ticker_upper.endswith(suffix.upper()):
                return True
        return False

    def filter_eea_eligible(self, tickers: List[str]) -> List[str]:
        """Filtrer bort ikke-EEA verdipapirer."""
        eligible = [t for t in tickers if self.is_eea_eligible(t)]
        rejected = [t for t in tickers if not self.is_eea_eligible(t)]
        if rejected:
            import logging
            logging.getLogger(__name__).warning(
                "ASK: Avvist %d ikke-EEA verdipapirer: %s", len(rejected), rejected
            )
        return eligible

    # ------------------------------------------------------------------
    # Innskuddssjekk
    # ------------------------------------------------------------------

    def can_deposit(self, amount_nok: float, current_deposits_nok: float) -> bool:
        """Sjekk om et innskudd er innenfor årsgrensen."""
        return (current_deposits_nok + amount_nok) <= self.annual_limit_nok

    def available_deposit_nok(self, current_deposits_nok: float) -> float:
        """Beregn gjenværende innskuddsrom."""
        return max(0.0, self.annual_limit_nok - current_deposits_nok)

    # ------------------------------------------------------------------
    # Skjermingsfradrag
    # ------------------------------------------------------------------

    def calculate_annual_shielding(self, capital_nok: float) -> float:
        """
        Beregn årets skjermingsfradrag.

        Skjermingsfradrag = kapital × (Norges Bank rente – 0.5pp)
        Ubrukt fradrag akkumuleres og fremføres.
        """
        return capital_nok * max(0.0, self.risk_free_rate - 0.005)

    def accumulate_shielding(
        self,
        current_accumulated_nok: float,
        capital_nok: float,
    ) -> float:
        """Legg til årets skjermingsfradrag på akkumulert beløp."""
        annual = self.calculate_annual_shielding(capital_nok)
        return current_accumulated_nok + annual

    # ------------------------------------------------------------------
    # Uttaksskatt
    # ------------------------------------------------------------------

    def calculate_withdrawal_tax(
        self,
        withdrawal_nok: float,
        cost_basis_nok: float,
        accumulated_shielding_nok: float,
    ) -> dict:
        """
        Beregn skatt ved uttak fra ASK.

        Returns:
            dict med:
              - taxable_gain: skattepliktig gevinst
              - tax: skattebeløp
              - net_after_tax: netto etter skatt
              - shielding_used: brukt skjermingsfradrag
        """
        gross_gain = max(0.0, withdrawal_nok - cost_basis_nok)
        shielding_used = min(gross_gain, accumulated_shielding_nok)
        taxable_gain = gross_gain - shielding_used
        tax = taxable_gain * WITHDRAWAL_TAX_RATE
        return {
            "withdrawal": withdrawal_nok,
            "cost_basis": cost_basis_nok,
            "gross_gain": gross_gain,
            "shielding_used": shielding_used,
            "taxable_gain": taxable_gain,
            "tax": tax,
            "net_after_tax": withdrawal_nok - tax,
        }

    # ------------------------------------------------------------------
    # Rebalanserings-kostnad (kun meglerkostnader, ingen skatt)
    # ------------------------------------------------------------------

    def rebalancing_cost(
        self,
        trades: List[dict],
        fee_pct: float = 0.00075,
        min_fee_nok: float = 25.0,
    ) -> float:
        """
        Beregn total kostnad for rebalansering (kun meglerprovisjoner).
        Ingen kapitalgevinstskatt ved intern rebalansering i ASK!

        Args:
            trades: [{"ticker": "EQNR.OL", "amount_nok": 10000}, ...]
        """
        total_fees = 0.0
        for trade in trades:
            amount = abs(trade.get("amount_nok", 0))
            fee = max(min_fee_nok, amount * fee_pct)
            total_fees += fee
        return total_fees

    def is_rebalancing_worthwhile(
        self,
        current_allocation: dict,
        target_allocation: dict,
        portfolio_value: float,
        fee_pct: float = 0.00075,
        min_fee_nok: float = 25.0,
        threshold_pct: float = 2.0,
    ) -> dict:
        """
        Vurder om rebalansering er lønnsomt etter gebyrer.

        Returns dict med anbefaling og begrunnelse.
        """
        trades = []
        for ticker, target_pct in target_allocation.items():
            current_pct = current_allocation.get(ticker, 0.0)
            diff_pct = abs(target_pct - current_pct)
            if diff_pct >= threshold_pct:
                amount_nok = (diff_pct / 100) * portfolio_value
                trades.append({"ticker": ticker, "amount_nok": amount_nok})

        total_fee = self.rebalancing_cost(trades, fee_pct, min_fee_nok)
        fee_pct_of_portfolio = (total_fee / portfolio_value * 100) if portfolio_value > 0 else 0

        return {
            "recommended": fee_pct_of_portfolio < 0.5,  # Lønnsomt hvis gebyr < 0.5% av portf.
            "num_trades": len(trades),
            "estimated_fees_nok": total_fee,
            "fee_pct_of_portfolio": fee_pct_of_portfolio,
            "trades": trades,
        }


# Singleton
_engine: Optional[ASKEngine] = None


def get_engine(risk_free_rate: float = DEFAULT_RISK_FREE_RATE) -> ASKEngine:
    global _engine
    if _engine is None:
        _engine = ASKEngine(risk_free_rate=risk_free_rate)
    return _engine
