"""
Handelslogg: strukturert logging av alle handlebeslutninger og begrunnelser.
Skriver til JSON og opsjonelt til Rich-formatert konsollutskrift.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.table import Table
    from rich import print as rprint
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class TradeLogger:
    """
    Loggfører alle handlebeslutninger med full begrunnelse.

    Format:
    - JSON-fil for maskinlesbar historikk
    - Rich-formatert konsolltabell for menneskelig lesing
    """

    def __init__(
        self,
        log_path: str = "reports/trade_log.json",
        console_output: bool = True,
        use_rich: bool = True,
    ):
        self.log_path = log_path
        self.console_output = console_output
        self.use_rich = use_rich and RICH_AVAILABLE
        self._entries: List[dict] = []
        self._load_existing()

        if self.use_rich:
            self._console = Console()

    def _load_existing(self) -> None:
        """Last inn eksisterende logg ved oppstart."""
        path = Path(self.log_path)
        if path.exists():
            try:
                with open(path, encoding="utf-8") as f:
                    self._entries = json.load(f)
            except Exception as e:
                logger.warning("Kunne ikke laste handelslogg: %s", e)
                self._entries = []

    # ------------------------------------------------------------------
    # Logg-metoder
    # ------------------------------------------------------------------

    def log_buy(self, ticker: str, order, decision) -> None:
        """Logg et kj\u00f8p."""
        entry = {
            "type": "BUY",
            "timestamp": order.timestamp.isoformat(),
            "ticker": ticker,
            "order_id": order.order_id,
            "shares": round(order.shares, 4),
            "price_nok": round(order.price_nok, 2),
            "amount_nok": round(order.total_nok, 0),
            "fee_nok": round(order.fee_nok, 2),
            "status": order.status.value,
            "llm_action": decision.action,
            "llm_confidence": round(decision.confidence, 2),
            "llm_size_pct": round(decision.size_pct, 2),
            "reasoning": decision.reasoning,
            "key_factors": decision.key_factors,
            "risks": decision.risks,
            "target_price": decision.target_price,
            "stop_loss_price": decision.stop_loss_price,
        }
        self._write_entry(entry)
        if self.console_output:
            self._print_buy(entry)

    def log_sell(self, ticker: str, order, decision) -> None:
        """Logg et salg."""
        entry = {
            "type": "SELL",
            "timestamp": order.timestamp.isoformat(),
            "ticker": ticker,
            "order_id": order.order_id,
            "shares": round(order.shares, 4),
            "price_nok": round(order.price_nok, 2),
            "proceeds_nok": round(order.total_nok, 0),
            "fee_nok": round(order.fee_nok, 2),
            "realized_gain_nok": round(order.realized_gain_nok, 0),
            "status": order.status.value,
            "llm_action": decision.action,
            "llm_confidence": round(decision.confidence, 2),
            "reasoning": decision.reasoning,
            "key_factors": decision.key_factors,
            "risks": decision.risks,
        }
        self._write_entry(entry)
        if self.console_output:
            self._print_sell(entry)

    def log_stop_loss(self, ticker: str, reason: str, order) -> None:
        """Logg et automatisk stop-loss-salg."""
        entry = {
            "type": "STOP_LOSS",
            "timestamp": order.timestamp.isoformat(),
            "ticker": ticker,
            "order_id": order.order_id,
            "shares": round(order.shares, 4),
            "price_nok": round(order.price_nok, 2),
            "proceeds_nok": round(order.total_nok, 0),
            "fee_nok": round(order.fee_nok, 2),
            "realized_gain_nok": round(order.realized_gain_nok, 0),
            "status": order.status.value,
            "reason": reason,
        }
        self._write_entry(entry)
        if self.console_output:
            self._print_stop_loss(entry)

    def log_hold(self, ticker: str, decision, price: float) -> None:
        """Logg en HOLD-beslutning (ingen ordre)."""
        entry = {
            "type": "HOLD",
            "timestamp": datetime.now().isoformat(),
            "ticker": ticker,
            "price_nok": round(price, 2),
            "llm_action": decision.action,
            "llm_confidence": round(decision.confidence, 2),
            "reasoning": decision.reasoning[:150],
        }
        self._write_entry(entry)

    def log_run_summary(
        self,
        decisions: List,
        executed: int,
        performance: dict,
    ) -> None:
        """Logg sammendrag for en kj\u00f8ring."""
        entry = {
            "type": "RUN_SUMMARY",
            "timestamp": datetime.now().isoformat(),
            "decisions_count": len(decisions),
            "executed": executed,
            "buys": sum(1 for d in decisions if d.action == "BUY"),
            "sells": sum(1 for d in decisions if d.action == "SELL"),
            "holds": sum(1 for d in decisions if d.action == "HOLD"),
            "performance": performance,
        }
        self._write_entry(entry)
        if self.console_output:
            self._print_run_summary(entry)

    # ------------------------------------------------------------------
    # Konsollutskrift
    # ------------------------------------------------------------------

    def _print_buy(self, entry: dict) -> None:
        if self.use_rich:
            self._console.print(
                f"[green]BUY[/green] {entry['ticker']} — "
                f"{entry['shares']:.2f} aksjer @ {entry['price_nok']:.2f} NOK "
                f"(konfidens: {entry['llm_confidence']:.0%})"
            )
            self._console.print(f"  [dim]Begrunnelse: {entry['reasoning'][:120]}[/dim]")
        else:
            print(
                f"[BUY] {entry['ticker']} @ {entry['price_nok']:.2f} NOK "
                f"| {entry['reasoning'][:80]}"
            )

    def _print_sell(self, entry: dict) -> None:
        gain = entry.get("realized_gain_nok", 0)
        gain_str = f"+{gain:.0f} NOK" if gain >= 0 else f"{gain:.0f} NOK"
        if self.use_rich:
            color = "green" if gain >= 0 else "red"
            self._console.print(
                f"[{color}]SELL[/{color}] {entry['ticker']} — "
                f"{entry['shares']:.2f} aksjer @ {entry['price_nok']:.2f} NOK "
                f"| Gevinst: [{color}]{gain_str}[/{color}]"
            )
        else:
            print(f"[SELL] {entry['ticker']} @ {entry['price_nok']:.2f} NOK | {gain_str}")

    def _print_stop_loss(self, entry: dict) -> None:
        if self.use_rich:
            self._console.print(
                f"[red]STOP-LOSS[/red] {entry['ticker']} @ {entry['price_nok']:.2f} NOK "
                f"| {entry['reason'][:80]}"
            )
        else:
            print(f"[STOP-LOSS] {entry['ticker']} | {entry['reason'][:80]}")

    def _print_run_summary(self, entry: dict) -> None:
        perf = entry.get("performance", {})
        if self.use_rich:
            table = Table(title="Portef\u00f8ljesammendrag", show_header=True)
            table.add_column("Metric", style="cyan")
            table.add_column("Verdi", justify="right")

            table.add_row("Total verdi", f"{perf.get('current_value_nok', 0):,.0f} NOK")
            table.add_row("Avkastning", f"{perf.get('total_return_pct', 0):+.2f}%")
            table.add_row("Urealisert", f"{perf.get('unrealized_gain_nok', 0):+,.0f} NOK")
            table.add_row("Realisert", f"{perf.get('realized_gain_nok', 0):+,.0f} NOK")
            table.add_row("Gebyrer totalt", f"{perf.get('total_fees_nok', 0):,.0f} NOK")
            table.add_row("Max drawdown", f"{perf.get('max_drawdown_pct', 0):.2f}%")
            table.add_row("Antall handler", str(perf.get('num_trades', 0)))
            table.add_row("Antall posisjoner", str(perf.get('num_positions', 0)))

            self._console.print(table)
        else:
            print(f"\n=== PORTEFØLJE ===")
            for k, v in perf.items():
                print(f"  {k}: {v}")
            print()

    def print_portfolio_table(self, portfolio_summary: dict) -> None:
        """Skriv ut en portef\u00f8ljetabell."""
        if not self.use_rich:
            print(json.dumps(portfolio_summary, indent=2, ensure_ascii=False))
            return

        positions = portfolio_summary.get("positions", [])
        if not positions:
            self._console.print("[yellow]Ingen posisjoner i portef\u00f8ljen[/yellow]")
            return

        table = Table(title="Portef\u00f8lje", show_header=True, header_style="bold blue")
        table.add_column("Ticker")
        table.add_column("Aksjer", justify="right")
        table.add_column("Snitt kost", justify="right")
        table.add_column("Nå", justify="right")
        table.add_column("Verdi", justify="right")
        table.add_column("Gevinst", justify="right")
        table.add_column("Gevinst %", justify="right")

        for pos in positions:
            gain = pos.get("unrealized_gain_nok", 0)
            gain_pct = pos.get("unrealized_gain_pct", 0) * 100
            color = "green" if gain >= 0 else "red"
            table.add_row(
                pos["ticker"],
                f"{pos['shares']:.2f}",
                f"{pos['avg_cost_nok']:.2f}",
                f"{pos['current_price_nok']:.2f}",
                f"{pos['market_value_nok']:,.0f}",
                f"[{color}]{gain:+,.0f}[/{color}]",
                f"[{color}]{gain_pct:+.1f}%[/{color}]",
            )

        self._console.print(table)

    # ------------------------------------------------------------------
    # JSON-skriving
    # ------------------------------------------------------------------

    def _write_entry(self, entry: dict) -> None:
        """Legg til en oppføring og skriv til fil."""
        self._entries.append(entry)
        self._flush()

    def _flush(self) -> None:
        """Skriv alle oppføringer til JSON-fil."""
        try:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error("Feil ved skriving av handelslogg: %s", e)

    def get_all_entries(self) -> List[dict]:
        return list(self._entries)

    def get_entries_by_type(self, entry_type: str) -> List[dict]:
        return [e for e in self._entries if e.get("type") == entry_type]
