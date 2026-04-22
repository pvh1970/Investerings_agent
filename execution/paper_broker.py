"""
Paper trading broker: simulerer kjøp og salg med realistiske gebyrer.
Holder styr på alle handler og portef\u00f8ljehistorikk.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from core.portfolio import Portfolio, create_portfolio

logger = logging.getLogger(__name__)


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    PARTIAL = "PARTIAL"


@dataclass
class Order:
    order_id: str
    ticker: str
    side: OrderSide
    shares: float
    price_nok: float
    fee_nok: float
    total_nok: float            # Inkl. gebyr
    status: OrderStatus
    timestamp: datetime
    reasoning: str = ""         # Begrunnelse fra agenten
    realized_gain_nok: float = 0.0


@dataclass(frozen=True)
class PendingOrder:
    """Ventende limitordre som skal sjekkes mot neste dags OHLC."""
    ticker: str
    action: Literal["BUY", "SELL"]
    shares: float
    limit_price: float
    amount_nok: float       # Målbeløp (NOK) for kjøp
    created_date: str       # ISO dato ordren ble lagt inn
    expires_date: str       # ISO dato ordren utløper
    reasoning: str
    confidence: float

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "action": self.action,
            "shares": self.shares,
            "limit_price": self.limit_price,
            "amount_nok": self.amount_nok,
            "created_date": self.created_date,
            "expires_date": self.expires_date,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PendingOrder":
        return cls(
            ticker=d["ticker"],
            action=d["action"],
            shares=d["shares"],
            limit_price=d["limit_price"],
            amount_nok=d["amount_nok"],
            created_date=d["created_date"],
            expires_date=d["expires_date"],
            reasoning=d["reasoning"],
            confidence=d["confidence"],
        )


@dataclass
class BrokerConfig:
    name: str = "nordnet"
    fee_pct: float = 0.00075    # 0.075%
    min_fee_nok: float = 25.0
    slippage_pct: float = 0.001  # 0.1% simulert slippage


class PaperBroker:
    """
    Simulerer en norsk megler for paper trading.
    Bruker realistiske gebyrer og slippage.
    """

    def __init__(
        self,
        start_capital_nok: float = 100_000.0,
        broker_config: Optional[BrokerConfig] = None,
    ):
        self.config = broker_config or BrokerConfig()
        self.portfolio: Portfolio = create_portfolio(start_capital_nok)
        self.order_history: List[Order] = []
        self.portfolio_history: List[dict] = []
        self.pending_orders: List[PendingOrder] = []
        self._order_counter = 0
        self._snapshot_portfolio()

    # ------------------------------------------------------------------
    # Gebyrberegning
    # ------------------------------------------------------------------

    def calculate_fee(self, amount_nok: float) -> float:
        """Beregn meglerprovisjonen."""
        return max(self.config.min_fee_nok, amount_nok * self.config.fee_pct)

    def apply_slippage(self, price: float, side: OrderSide) -> float:
        """Legg til slippage (kjøp litt dyrere, selg litt billigere)."""
        if side == OrderSide.BUY:
            return price * (1 + self.config.slippage_pct)
        return price * (1 - self.config.slippage_pct)

    # ------------------------------------------------------------------
    # Ordre-utførelse
    # ------------------------------------------------------------------

    def buy(
        self,
        ticker: str,
        amount_nok: float,
        price_nok: float,
        reasoning: str = "",
    ) -> Order:
        """
        Kjøp for et beløp i NOK.

        Args:
            ticker: f.eks. "EQNR.OL"
            amount_nok: Beløp å investere (eks. gebyr)
            price_nok: Nåværende kurs
            reasoning: Begrunnelse fra agenten
        """
        exec_price = self.apply_slippage(price_nok, OrderSide.BUY)
        fee = self.calculate_fee(amount_nok)
        total_needed = amount_nok + fee
        shares = amount_nok / exec_price

        self._order_counter += 1
        order_id = f"ORD-{self._order_counter:05d}"

        if total_needed > self.portfolio.cash_nok:
            logger.warning(
                "BUY avvist %s: trenger %.0f NOK, har %.0f NOK",
                ticker, total_needed, self.portfolio.cash_nok,
            )
            return Order(
                order_id=order_id,
                ticker=ticker,
                side=OrderSide.BUY,
                shares=0,
                price_nok=exec_price,
                fee_nok=fee,
                total_nok=total_needed,
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                reasoning=reasoning,
            )

        try:
            new_portfolio = self.portfolio.add_position(ticker, shares, exec_price, fee)
            self.portfolio = new_portfolio
            order = Order(
                order_id=order_id,
                ticker=ticker,
                side=OrderSide.BUY,
                shares=shares,
                price_nok=exec_price,
                fee_nok=fee,
                total_nok=total_needed,
                status=OrderStatus.FILLED,
                timestamp=datetime.now(),
                reasoning=reasoning,
            )
            self.order_history.append(order)
            self._snapshot_portfolio()
            logger.info(
                "KJ\u00d8PT %s: %.2f aksjer @ %.2f NOK (gebyr: %.2f NOK) | %s",
                ticker, shares, exec_price, fee, reasoning[:80],
            )
            return order
        except ValueError as e:
            logger.error("BUY feil for %s: %s", ticker, e)
            return Order(
                order_id=order_id,
                ticker=ticker,
                side=OrderSide.BUY,
                shares=0,
                price_nok=exec_price,
                fee_nok=fee,
                total_nok=total_needed,
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                reasoning=str(e),
            )

    def sell(
        self,
        ticker: str,
        shares: Optional[float] = None,
        price_nok: float = 0.0,
        reasoning: str = "",
        sell_all: bool = False,
    ) -> Order:
        """
        Selg aksjer.

        Args:
            ticker: Aksjen å selge
            shares: Antall aksjer (eller None + sell_all=True for alt)
            price_nok: Nåværende kurs
            reasoning: Begrunnelse fra agenten
            sell_all: Selg hele posisjonen
        """
        exec_price = self.apply_slippage(price_nok, OrderSide.SELL)
        self._order_counter += 1
        order_id = f"ORD-{self._order_counter:05d}"

        if ticker not in self.portfolio.positions:
            logger.warning("SELL avvist: ingen posisjon i %s", ticker)
            return Order(
                order_id=order_id,
                ticker=ticker,
                side=OrderSide.SELL,
                shares=0,
                price_nok=exec_price,
                fee_nok=0,
                total_nok=0,
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                reasoning="Ingen posisjon",
            )

        pos = self.portfolio.positions[ticker]
        sell_shares = pos.shares if sell_all else (shares or pos.shares)
        proceeds = sell_shares * exec_price
        fee = self.calculate_fee(proceeds)

        new_portfolio, realized_gain = self.portfolio.reduce_position(
            ticker, sell_shares, exec_price, fee
        )
        self.portfolio = new_portfolio

        order = Order(
            order_id=order_id,
            ticker=ticker,
            side=OrderSide.SELL,
            shares=sell_shares,
            price_nok=exec_price,
            fee_nok=fee,
            total_nok=proceeds - fee,
            status=OrderStatus.FILLED,
            timestamp=datetime.now(),
            reasoning=reasoning,
            realized_gain_nok=realized_gain,
        )
        self.order_history.append(order)
        self._snapshot_portfolio()
        logger.info(
            "SOLGT %s: %.2f aksjer @ %.2f NOK | Gevinst: %.0f NOK | %s",
            ticker, sell_shares, exec_price, realized_gain, reasoning[:80],
        )
        return order

    # ------------------------------------------------------------------
    # Ventende ordrer (to-fase-arkitektur)
    # ------------------------------------------------------------------

    def add_pending_order(self, order: PendingOrder) -> None:
        """Legg til ventende limitordre. Erstatter eksisterende for samme ticker+action."""
        self.pending_orders = [
            o for o in self.pending_orders
            if not (o.ticker == order.ticker and o.action == order.action)
        ]
        self.pending_orders.append(order)
        logger.info(
            "Pending ordre lagt til: %s %s @ %.2f (utløper %s)",
            order.action, order.ticker, order.limit_price, order.expires_date,
        )

    def remove_pending_order(self, ticker: str, action: str) -> bool:
        """Fjern ventende ordre for ticker+action. Returnerer True hvis fjernet."""
        before = len(self.pending_orders)
        self.pending_orders = [
            o for o in self.pending_orders
            if not (o.ticker == ticker and o.action == action)
        ]
        return len(self.pending_orders) < before

    def get_pending_orders(self) -> List[PendingOrder]:
        """Returner kopi av alle ventende ordrer."""
        return list(self.pending_orders)

    def expire_pending_orders(self, as_of_date: str) -> int:
        """Fjern ordrer som har utløpt. Returnerer antall fjernet."""
        before = len(self.pending_orders)
        self.pending_orders = [o for o in self.pending_orders if o.expires_date >= as_of_date]
        expired = before - len(self.pending_orders)
        if expired:
            logger.info("%d utløpte pending ordrer fjernet", expired)
        return expired

    # ------------------------------------------------------------------
    # Prisopdatering
    # ------------------------------------------------------------------

    def update_prices(self, prices: Dict[str, float]) -> None:
        """Oppdater markedsverdier uten å handle."""
        self.portfolio = self.portfolio.update_prices(prices)
        self._snapshot_portfolio()

    # ------------------------------------------------------------------
    # Stop-loss sjekk
    # ------------------------------------------------------------------

    def check_stop_losses(
        self,
        prices: Dict[str, float],
        stop_loss_pct: float = 10.0,
        trailing_stop_pct: float = 8.0,
    ) -> List[str]:
        """
        Sjekk alle posisjoner for stop-loss.
        Returnerer liste av tickers som bør selges.
        """
        to_sell = []
        for ticker, pos in self.portfolio.positions.items():
            current = prices.get(ticker, pos.current_price_nok)
            loss_pct = (pos.avg_cost_nok - current) / pos.avg_cost_nok * 100
            if loss_pct >= stop_loss_pct:
                logger.warning(
                    "STOP-LOSS trigget for %s: tap %.1f%% (grense: %.1f%%)",
                    ticker, loss_pct, stop_loss_pct,
                )
                to_sell.append(ticker)
        return to_sell

    # ------------------------------------------------------------------
    # Rapportering
    # ------------------------------------------------------------------

    def _snapshot_portfolio(self) -> None:
        """Lagre øyeblikksbilde av portef\u00f8ljeverdien."""
        self.portfolio_history.append({
            "timestamp": datetime.now().isoformat(),
            "total_value_nok": round(self.portfolio.total_value_nok, 0),
            "cash_nok": round(self.portfolio.cash_nok, 0),
            "positions_value_nok": round(self.portfolio.positions_value_nok, 0),
            "num_positions": self.portfolio.num_positions,
        })

    def performance_summary(self, start_value: float) -> dict:
        """Beregn ytelsesmetrikk."""
        current = self.portfolio.total_value_nok
        total_return_pct = ((current - start_value) / start_value * 100) if start_value > 0 else 0
        history_values = [h["total_value_nok"] for h in self.portfolio_history]
        max_dd = self.portfolio.max_drawdown(history_values)

        total_fees = sum(o.fee_nok for o in self.order_history if o.status == OrderStatus.FILLED)
        realized_gains = sum(
            o.realized_gain_nok for o in self.order_history
            if o.side == OrderSide.SELL and o.status == OrderStatus.FILLED
        )

        return {
            "start_value_nok": round(start_value, 0),
            "current_value_nok": round(current, 0),
            "total_return_pct": round(total_return_pct, 2),
            "unrealized_gain_nok": round(self.portfolio.total_unrealized_gain_nok, 0),
            "realized_gain_nok": round(realized_gains, 0),
            "total_fees_nok": round(total_fees, 0),
            "max_drawdown_pct": round(max_dd, 2),
            "num_trades": len(self.order_history),
            "num_positions": self.portfolio.num_positions,
        }

    def get_trade_history(self) -> List[dict]:
        """Alle handler som dict-liste."""
        return [
            {
                "order_id": o.order_id,
                "timestamp": o.timestamp.isoformat(),
                "ticker": o.ticker,
                "side": o.side.value,
                "shares": round(o.shares, 4),
                "price_nok": round(o.price_nok, 2),
                "fee_nok": round(o.fee_nok, 2),
                "total_nok": round(o.total_nok, 0),
                "status": o.status.value,
                "realized_gain_nok": round(o.realized_gain_nok, 0),
                "reasoning": o.reasoning,
            }
            for o in self.order_history
        ]

    # ------------------------------------------------------------------
    # Tilstandspersistens
    # ------------------------------------------------------------------

    def save(self, path: str = "reports/portfolio_state.json") -> None:
        """Lagre porteføljetilstand til disk."""
        state = {
            "saved_at": datetime.now().isoformat(),
            "portfolio": self.portfolio.to_dict(),
            "order_counter": self._order_counter,
            "pending_orders": [o.to_dict() for o in self.pending_orders],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        logger.info("Porteføljetilstand lagret til %s", path)

    def load(self, path: str = "reports/portfolio_state.json") -> bool:
        """
        Last porteføljetilstand fra disk.
        Returnerer True hvis tilstand ble lastet, False hvis ingen fil finnes.
        """
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
            self.portfolio = Portfolio.from_dict(state["portfolio"])
            self._order_counter = state.get("order_counter", 0)
            self.pending_orders = [
                PendingOrder.from_dict(d) for d in state.get("pending_orders", [])
            ]
            self._snapshot_portfolio()
            logger.info(
                "Porteføljetilstand lastet fra %s (%d posisjoner, %.0f NOK kontant)",
                path, self.portfolio.num_positions, self.portfolio.cash_nok,
            )
            return True
        except FileNotFoundError:
            return False
        except Exception as e:
            logger.warning("Kunne ikke laste porteføljetilstand fra %s: %s", path, e)
            return False
