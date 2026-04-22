"""
Porteføljetilstand: holder styr på posisjoner, kontanter og historikk.
Immutabel design — alle oppdateringer returnerer nye objekter.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Position:
    """En enkelt posisjon i porteføljen."""
    ticker: str
    shares: float
    avg_cost_nok: float          # Gjennomsnittlig kostpris per aksje
    current_price_nok: float
    entry_date: datetime

    @property
    def cost_basis_nok(self) -> float:
        return self.shares * self.avg_cost_nok

    @property
    def market_value_nok(self) -> float:
        return self.shares * self.current_price_nok

    @property
    def unrealized_gain_nok(self) -> float:
        return self.market_value_nok - self.cost_basis_nok

    @property
    def unrealized_gain_pct(self) -> float:
        if self.cost_basis_nok == 0:
            return 0.0
        return (self.unrealized_gain_nok / self.cost_basis_nok) * 100

    def with_price(self, new_price: float) -> "Position":
        return replace(self, current_price_nok=new_price)

    def with_additional_shares(
        self, extra_shares: float, price_nok: float
    ) -> "Position":
        """Kjøp flere aksjer — beregn ny gjennomsnittskostpris."""
        new_shares = self.shares + extra_shares
        new_cost = (
            (self.shares * self.avg_cost_nok + extra_shares * price_nok) / new_shares
        )
        return replace(self, shares=new_shares, avg_cost_nok=new_cost, current_price_nok=price_nok)


@dataclass(frozen=True)
class Portfolio:
    """
    Immutabel porteføljetilstand.
    Alle endringer returnerer ny Portfolio-instans.
    """
    cash_nok: float
    positions: Dict[str, Position] = field(default_factory=dict)
    deposits_this_year_nok: float = 0.0
    accumulated_shielding_nok: float = 0.0
    inception_date: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)

    # --- Aggregerte egenskaper ---

    @property
    def positions_value_nok(self) -> float:
        return sum(p.market_value_nok for p in self.positions.values())

    @property
    def total_value_nok(self) -> float:
        return self.cash_nok + self.positions_value_nok

    @property
    def total_cost_basis_nok(self) -> float:
        return sum(p.cost_basis_nok for p in self.positions.values())

    @property
    def total_unrealized_gain_nok(self) -> float:
        return sum(p.unrealized_gain_nok for p in self.positions.values())

    @property
    def total_unrealized_gain_pct(self) -> float:
        basis = self.total_cost_basis_nok
        if basis == 0:
            return 0.0
        return (self.total_unrealized_gain_nok / basis) * 100

    @property
    def cash_pct(self) -> float:
        total = self.total_value_nok
        if total == 0:
            return 100.0
        return (self.cash_nok / total) * 100

    @property
    def num_positions(self) -> int:
        return len(self.positions)

    def position_pct(self, ticker: str) -> float:
        """Posisjonsstørrelse som % av total portefølje."""
        total = self.total_value_nok
        if total == 0 or ticker not in self.positions:
            return 0.0
        return (self.positions[ticker].market_value_nok / total) * 100

    def allocation(self) -> Dict[str, float]:
        """Returner alle posisjoner som % av portefølje."""
        total = self.total_value_nok
        if total == 0:
            return {}
        result = {
            ticker: (pos.market_value_nok / total) * 100
            for ticker, pos in self.positions.items()
        }
        result["__CASH__"] = self.cash_pct
        return result

    # --- Mutasjonsmetoder (returnerer ny Portfolio) ---

    def update_prices(self, prices: Dict[str, float]) -> "Portfolio":
        """Oppdater markedsverdier med nye kurser."""
        new_positions = {
            ticker: pos.with_price(prices[ticker]) if ticker in prices else pos
            for ticker, pos in self.positions.items()
        }
        return replace(self, positions=new_positions, last_updated=datetime.now())

    def add_position(
        self,
        ticker: str,
        shares: float,
        price_nok: float,
        fee_nok: float = 0.0,
    ) -> "Portfolio":
        """
        Kjøp aksjer og oppdater kontantbeholdning.
        Returnerer ny Portfolio.
        """
        total_cost = shares * price_nok + fee_nok
        if total_cost > self.cash_nok:
            raise ValueError(
                f"Ikke nok kontanter: trenger {total_cost:.0f} NOK, har {self.cash_nok:.0f} NOK"
            )

        new_positions = dict(self.positions)
        if ticker in new_positions:
            new_positions[ticker] = new_positions[ticker].with_additional_shares(shares, price_nok)
        else:
            new_positions[ticker] = Position(
                ticker=ticker,
                shares=shares,
                avg_cost_nok=price_nok,
                current_price_nok=price_nok,
                entry_date=datetime.now(),
            )

        return replace(
            self,
            cash_nok=self.cash_nok - total_cost,
            positions=new_positions,
            last_updated=datetime.now(),
        )

    def reduce_position(
        self,
        ticker: str,
        shares: float,
        price_nok: float,
        fee_nok: float = 0.0,
    ) -> Tuple["Portfolio", float]:
        """
        Selg aksjer. Returnerer (ny Portfolio, realisert gevinst NOK).
        """
        if ticker not in self.positions:
            raise ValueError(f"Ingen posisjon i {ticker}")

        pos = self.positions[ticker]
        sell_shares = min(shares, pos.shares)
        proceeds = sell_shares * price_nok - fee_nok
        realized_gain = sell_shares * (price_nok - pos.avg_cost_nok) - fee_nok

        new_positions = dict(self.positions)
        remaining = pos.shares - sell_shares
        if remaining < 0.001:
            del new_positions[ticker]
        else:
            new_positions[ticker] = replace(pos, shares=remaining, current_price_nok=price_nok)

        new_portfolio = replace(
            self,
            cash_nok=self.cash_nok + proceeds,
            positions=new_positions,
            last_updated=datetime.now(),
        )
        return new_portfolio, realized_gain

    def deposit(self, amount_nok: float) -> "Portfolio":
        """Sett inn kontanter (teller mot årsgrensen)."""
        return replace(
            self,
            cash_nok=self.cash_nok + amount_nok,
            deposits_this_year_nok=self.deposits_this_year_nok + amount_nok,
            last_updated=datetime.now(),
        )

    def add_shielding(self, amount_nok: float) -> "Portfolio":
        """Legg til skjermingsfradrag (kalles ved årsskifte)."""
        return replace(
            self,
            accumulated_shielding_nok=self.accumulated_shielding_nok + amount_nok,
            last_updated=datetime.now(),
        )

    def reset_annual_deposits(self) -> "Portfolio":
        """Nullstill årets innskuddsgrense (kalles 1. januar)."""
        return replace(self, deposits_this_year_nok=0.0, last_updated=datetime.now())

    # --- Serialisering ---

    def to_dict(self) -> dict:
        return {
            "cash_nok": self.cash_nok,
            "deposits_this_year_nok": self.deposits_this_year_nok,
            "accumulated_shielding_nok": self.accumulated_shielding_nok,
            "inception_date": self.inception_date.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "positions": {
                ticker: {
                    "ticker": pos.ticker,
                    "shares": pos.shares,
                    "avg_cost_nok": pos.avg_cost_nok,
                    "current_price_nok": pos.current_price_nok,
                    "entry_date": pos.entry_date.isoformat(),
                }
                for ticker, pos in self.positions.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Portfolio":
        positions = {
            ticker: Position(
                ticker=ticker,
                shares=pos["shares"],
                avg_cost_nok=pos["avg_cost_nok"],
                current_price_nok=pos["current_price_nok"],
                entry_date=datetime.fromisoformat(pos["entry_date"]),
            )
            for ticker, pos in data.get("positions", {}).items()
        }
        return cls(
            cash_nok=data["cash_nok"],
            positions=positions,
            deposits_this_year_nok=data.get("deposits_this_year_nok", 0.0),
            accumulated_shielding_nok=data.get("accumulated_shielding_nok", 0.0),
            inception_date=datetime.fromisoformat(data["inception_date"]),
            last_updated=datetime.fromisoformat(data["last_updated"]),
        )

    # --- Risikometrikk ---

    def max_drawdown(self, value_history: List[float]) -> float:
        """Beregn max drawdown fra en liste av porteføljeverdier."""
        if not value_history:
            return 0.0
        peak = value_history[0]
        max_dd = 0.0
        for v in value_history:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100 if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def summary(self) -> dict:
        """Kompakt oppsummering av porteføljen."""
        return {
            "total_value_nok": round(self.total_value_nok, 0),
            "cash_nok": round(self.cash_nok, 0),
            "cash_pct": round(self.cash_pct, 1),
            "positions_value_nok": round(self.positions_value_nok, 0),
            "num_positions": self.num_positions,
            "unrealized_gain_nok": round(self.total_unrealized_gain_nok, 0),
            "unrealized_gain_pct": round(self.total_unrealized_gain_pct, 2),
            "positions": {
                ticker: {
                    "shares": round(pos.shares, 4),
                    "price_nok": round(pos.current_price_nok, 2),
                    "value_nok": round(pos.market_value_nok, 0),
                    "gain_pct": round(pos.unrealized_gain_pct, 2),
                    "pct_of_portfolio": round(self.position_pct(ticker), 1),
                }
                for ticker, pos in self.positions.items()
            },
        }


def create_portfolio(start_capital_nok: float) -> Portfolio:
    """Opprett en ny paper-trading portefølje."""
    return Portfolio(
        cash_nok=start_capital_nok,
        deposits_this_year_nok=start_capital_nok,
    )
