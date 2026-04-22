"""
Inngangspunkt for investeringsagenten.

Bruk:
    python main.py                          # Kj\u00f8r \u00e9n runde paper trading
    python main.py --mode paper --days 7    # Simuler 7 dager
    python main.py --mode paper --once      # Kj\u00f8r \u00e9n gang og avslutt
    python main.py --backtest               # Kj\u00f8r backtesting
    python main.py --status                 # Vis portef\u00f8ljestatus
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

# Opprett logg-katalog før logging settes opp
Path("reports/logs").mkdir(parents=True, exist_ok=True)

# Konfigurer logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("reports/logs/agent.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

from core.orchestrator import Orchestrator
from execution.paper_broker import PaperBroker


def load_config(path: str = "config/config.yaml") -> dict:
    """Last konfigurasjon fra YAML-fil."""
    config_path = Path(path)
    if not config_path.exists():
        logger.warning("Ingen config.yaml funnet — bruker standardinnstillinger")
        return {}
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info("Konfigurasjon lastet fra %s", path)
    return cfg or {}


def load_env() -> None:
    """Last .env-fil hvis python-dotenv er installert."""
    try:
        from dotenv import load_dotenv
        if Path(".env").exists():
            load_dotenv()
            logger.info(".env lastet")
    except ImportError:
        pass


STATE_FILE = "reports/portfolio_state.json"


def run_once(orchestrator: Orchestrator) -> None:
    """Kj\u00f8r \u00e9n analyse- og handlerunde."""
    result = orchestrator.run(mode="paper")
    logger.info(
        "Ferdig: %d kandidater, %d handler utf\u00f8rt, %.1fs",
        result.candidates_scanned,
        result.orders_executed,
        result.duration_seconds,
    )
    if result.errors:
        logger.warning("Feil under kj\u00f8ring:")
        for err in result.errors:
            logger.warning("  - %s", err)
    orchestrator.broker.save(STATE_FILE)


def run_days(orchestrator: Orchestrator, days: int, interval_hours: float = 24.0) -> None:
    """
    Kj\u00f8r agenten i N dager (simulert — kj\u00f8rer N ganger med pause).
    For \u00e6kta daglig kj\u00f8ring, bruk Windows Task Scheduler eller cron.
    """
    logger.info("Starter %d-dagers kj\u00f8ring (intervall: %.1f timer)", days, interval_hours)
    interval_seconds = interval_hours * 3600

    for day in range(1, days + 1):
        logger.info("-" * 40)
        logger.info("Dag %d / %d", day, days)
        run_once(orchestrator)

        if day < days:
            logger.info("Venter %.0f sekunder til neste kj\u00f8ring...", interval_seconds)
            time.sleep(interval_seconds)

    perf = orchestrator.get_performance()
    print_performance(perf)


def print_performance(perf: dict) -> None:
    """Skriv ut ytelsesrapport."""
    p = perf.get("performance", {})
    print("\n" + "=" * 50)
    print("YTELSESRAPPORT")
    print("=" * 50)
    print(f"  Start kapital:     {p.get('start_value_nok', 0):>12,.0f} NOK")
    print(f"  N\u00e5v\u00e6rende verdi:    {p.get('current_value_nok', 0):>12,.0f} NOK")
    print(f"  Total avkastning:  {p.get('total_return_pct', 0):>+11.2f}%")
    print(f"  Urealisert:        {p.get('unrealized_gain_nok', 0):>+12,.0f} NOK")
    print(f"  Realisert:         {p.get('realized_gain_nok', 0):>+12,.0f} NOK")
    print(f"  Gebyrer totalt:    {p.get('total_fees_nok', 0):>12,.0f} NOK")
    print(f"  Max drawdown:      {p.get('max_drawdown_pct', 0):>+11.2f}%")
    print(f"  Antall handler:    {p.get('num_trades', 0):>12d}")
    print(f"  Antall posisjoner: {p.get('num_positions', 0):>12d}")
    print("=" * 50)

    mem = perf.get("memory_stats", {})
    if mem.get("total_trades", 0) > 0:
        print(f"\nHANDELSSTATISTIKK")
        print(f"  Treffsannsynlighet: {mem.get('win_rate', 0):.0%}")
        print(f"  Snitt avkastning:   {mem.get('avg_return_pct', 0):+.2f}%")


def print_status(orchestrator: Orchestrator) -> None:
    """Vis n\u00e5v\u00e6rende portef\u00f8ljestatus."""
    portfolio = orchestrator.broker.portfolio
    summary = portfolio.summary()

    print("\n" + "=" * 50)
    print("PORTEFØLJER STATUS")
    print("=" * 50)
    print(f"  Total verdi:  {summary['total_value_nok']:>12,.0f} NOK")
    print(f"  Kontanter:    {summary['cash_nok']:>12,.0f} NOK")
    print(f"  Aksjer:       {summary['positions_value_nok']:>12,.0f} NOK")
    print(f"  Posisjoner:   {summary['num_positions']:>12d}")
    print()

    if portfolio.positions:
        print(f"  {'Ticker':<12} {'Aksjer':>8} {'Snitt':>10} {'Nå':>10} {'Verdi':>12} {'Gevinst %':>10}")
        print("  " + "-" * 66)
        for ticker, pos in portfolio.positions.items():
            print(
                f"  {ticker:<12} "
                f"{pos.shares:>8.2f} "
                f"{pos.avg_cost_nok:>10.2f} "
                f"{pos.current_price_nok:>10.2f} "
                f"{pos.market_value_nok:>12,.0f} "
                f"{pos.unrealized_gain_pct:>+9.1f}%"
            )


def run_signal_phase(orchestrator: Orchestrator, date: Optional[str] = None) -> None:
    """Kjør signalfasen: skann markedet og kølegg limitordrer."""
    from datetime import date as dt_date
    analysis_date = date or dt_date.today().isoformat()
    result = orchestrator.run_signal_phase(mode="paper", analysis_date=analysis_date)
    logger.info(
        "Signalfase ferdig [%s]: %d kandidater, %d pending ordrer kølagt, %.1fs",
        analysis_date,
        result.candidates_scanned,
        result.orders_executed,
        result.duration_seconds,
    )
    if result.errors:
        for err in result.errors:
            logger.warning("  - %s", err)
    orchestrator.broker.save(STATE_FILE)
    pending = orchestrator.broker.get_pending_orders()
    if pending:
        print(f"\n{len(pending)} ventende limitordrer:")
        for po in pending:
            print(f"  {po.action:<4} {po.ticker:<12} {po.shares:.2f} aksjer @ {po.limit_price:.2f} NOK  (utløper {po.expires_date})")


def run_fill_phase(orchestrator: Orchestrator, date: Optional[str] = None) -> None:
    """Kjør fyllfasen: sjekk OHLC og utfør ordrer som ble fylt."""
    from datetime import date as dt_date
    trade_date = date or dt_date.today().isoformat()
    result = orchestrator.run_fill_phase(trade_date=trade_date, mode="paper")
    logger.info(
        "Fyllfase ferdig [%s]: %d ordrer utført, %.1fs",
        trade_date,
        result.orders_executed,
        result.duration_seconds,
    )
    if result.errors:
        for err in result.errors:
            logger.warning("  - %s", err)
    orchestrator.broker.save(STATE_FILE)
    print_status(orchestrator)


def run_backtest(config: dict) -> None:
    """Kj\u00f8r backtesting mot historiske data."""
    try:
        from backtest.engine import BacktestEngine
        engine = BacktestEngine(config=config)
        results = engine.run()
        engine.print_results(results)
    except ImportError as e:
        logger.error("Backtesting modul ikke klar: %s", e)
        print("Backtesting ikke tilgjengelig enn\u00e5. Kj\u00f8r paper trading f\u00f8rst.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Investeringsagent for norsk aksjesparekonto (ASK)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Eksempler:
  python main.py                     # Kjør én runde (signal + fill i én operasjon)
  python main.py --days 30           # Simuler 30 dager (kjører 30 ganger)
  python main.py --status            # Vis nåværende portefølje
  python main.py --backtest          # Kjør historisk backtest
  python main.py --config my.yaml    # Bruk alternativ konfigurasjonsfil

To-fase-modus (for automatisk daglig kjøring):
  python main.py --signal            # Morgen: skann + analyser + kølegg limitordrer
  python main.py --fill-check        # Ettermiddag: sjekk OHLC og utfør fylte ordrer
  python main.py --signal --date 2026-04-22   # Spesifiser dato
        """,
    )
    parser.add_argument(
        "--mode", default="paper", choices=["paper", "live"],
        help="Kj\u00f8ringsmodus (default: paper)",
    )
    parser.add_argument(
        "--days", type=int, default=1,
        help="Antall dager \u00e5 kj\u00f8re (default: 1)",
    )
    parser.add_argument(
        "--interval", type=float, default=0.0,
        help="Timer mellom kjøringer ved --days > 1 (default: 0.0 = simulasjon uten pause)",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Vis portef\u00f8ljestatus og avslutt",
    )
    parser.add_argument(
        "--backtest", action="store_true",
        help="Kj\u00f8r historisk backtesting",
    )
    parser.add_argument(
        "--config", default="config/config.yaml",
        help="Sti til konfigurasjonsfil (default: config/config.yaml)",
    )
    parser.add_argument(
        "--signal", action="store_true",
        help="Kjør signalfasen (skann + analyser + kølegg limitordrer) og lagre tilstand",
    )
    parser.add_argument(
        "--fill-check", action="store_true",
        help="Kjør fyllfasen (sjekk OHLC mot ventende ordrer, utfør de som ble fylt)",
    )
    parser.add_argument(
        "--date", default=None,
        help="Dato for signal-/fyllfasen (ISO format YYYY-MM-DD, default: i dag)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Aktiver debug-logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    load_env()
    config = load_config(args.config)

    if args.mode == "live":
        print("ADVARSEL: Live-handel er ikke implementert enn\u00e5.")
        print("Kj\u00f8r 'python main.py --mode paper' for paper trading.")
        sys.exit(1)

    if args.backtest:
        run_backtest(config)
        return

    # Opprett orchestrator med paper broker
    start_capital = config.get("portfolio", {}).get("start_capital_nok", 100_000.0)
    broker = PaperBroker(start_capital_nok=start_capital)
    if not broker.load(STATE_FILE):
        logger.info("Ingen lagret tilstand funnet — starter med ny portefølje (%.0f NOK)", start_capital)
    orchestrator = Orchestrator(config=config, broker=broker)

    if args.status:
        print_status(orchestrator)
        return

    if args.signal:
        run_signal_phase(orchestrator, date=args.date)
        return

    if args.fill_check:
        run_fill_phase(orchestrator, date=args.date)
        return

    try:
        if args.days > 1:
            run_days(orchestrator, days=args.days, interval_hours=args.interval)
        else:
            run_once(orchestrator)
            print_status(orchestrator)
    except KeyboardInterrupt:
        logger.info("Avbrutt av bruker")
        print("\nAvbrutt. Skriver ut status...")
        print_status(orchestrator)


if __name__ == "__main__":
    main()
