# CLAUDE.md — Investeringsagent

## Prosjektoversikt

Autonom AI-investeringsagent for norsk aksjesparekonto (ASK).
Paper trading simulator med multi-agent arkitektur.

## Kjøre agenten

```bash
python main.py                    # Én analyse-runde + vis portefølje
python main.py --days 7           # Simuler 7 dager (ingen pause mellom)
python main.py --status           # Vis nåværende portefølje (lastet fra disk)
python main.py --backtest         # Historisk backtesting
python main.py --debug            # Med debug-logging

# To-fase-modus (speil live trading-arkitektur):
python main.py --signal           # Morgen: skann + analyser + kølegg limitordrer
python main.py --fill-check       # Ettermiddag: sjekk OHLC og utfør fylte ordrer
python main.py --signal --date 2026-04-22   # Spesifiser dato eksplisitt
```

## Automatisk daglig kjøring (Windows Task Scheduler)

```
tasks/
  signal_phase.ps1   — kjøres kl. 09:00 man–fre (signalfasen)
  fill_phase.ps1     — kjøres kl. 17:30 man–fre (fyllfasen)
  register_tasks.ps1 — registrerer begge oppgaver i Task Scheduler (kjør én gang som admin)
```

Sett opp automatisk kjøring:
```powershell
# Kjør én gang som administrator:
powershell -ExecutionPolicy Bypass -File tasks\register_tasks.ps1
```

## Kjøre tester

```bash
python -m pytest tests/ -v        # Alle tester (270 stk)
python -m pytest tests/test_technical_analyst.py -v
python -m pytest tests/test_paper_broker.py -v
python -m pytest tests/test_risk_manager.py -v
```

Alle 270 tester skal passere. Ingen LLM API-nøkkel nødvendig for tester.

## Konfigurasjon

- **`config/config.yaml`** — alle parametere (megler, risiko, LLM, sektorer)
- **`.env`** — API-nøkler (kopier fra `.env.example`)

Uten API-nøkkel kjører agenten i paper mode med HOLD-beslutninger (ingen LLM-kall).

## Arkitektur

```
main.py → Orchestrator → MarketScanner   (finner kandidater)
                       → TechnicalAnalyst (RSI, MACD, SMA)
                       → FundamentalAnalyst (P/E, EPS, OpenBB/FMP)
                       → SentimentAnalyst  (nyheter — disabled by default)
                       → RiskManager      (Kelly, stop-loss, ASK-compliance)
                       → PortfolioManager  (LLM-beslutning: BUY/SELL/HOLD)
                       → PaperBroker      (simulerer ordre med gebyr + slippage)
                       → Memory           (DuckDB læringslogg)

Porteføljetilstand lagres til reports/portfolio_state.json etter hver kjøring
og lastes automatisk ved neste oppstart.
```

## Datakilder

```
OpenBB Platform v4
  └── FMP provider    → EV/EBITDA, PEG, analytikerkonsensus (krever FMP_API_KEY)
                        Kun US-aksjer på gratis tier; internasjonale → yfinance fallback
  └── yfinance        → Fallback for alle tickers

data/openbb_fundamentals.py  — FMP-feltnavnkartlegging og fallback-logikk
data/market_data.py          — Direkte yfinance for prisnivå og tekniske data
```

## Viktige detaljer

### ASK-regler (hard-coded i `core/ask_engine.py`)
- Kun EEA-domisil: `.OL`-suffiks godkjent automatisk
- Skjermingsfradrag akkumuleres årlig
- Uttaksskatt: 37.84%

### Gebyrmodell (`execution/paper_broker.py`)
- Nordnet: 0.075%, min 25 NOK
- Slippage: 0.1% ved kjøp, -0.1% ved salg

### Porteføljetilstand (`reports/portfolio_state.json`)
- Lagres automatisk etter hver `run_once()`-kjøring
- Lastes ved oppstart — agenten husker posisjoner mellom dager
- `--status` viser lagret portefølje uten å kjøre ny analyse
- Filen er gitignored (kjøretidstilstand, ikke kildekode)

### LLM-fallback
Manglende API-nøkkel → `portfolio_manager.decide()` returnerer HOLD (ingen krasj).

### Sentiment
Disabled by default i `config.yaml` (`sentiment.enabled: false`).
Aktiver kun hvis du har tid til treg web-scraping per kjøring.

### `_simple_analysis()` (teknisk analyse uten pandas-ta)
RSI-vekt er 1.0 (ikke 2.0) slik at SMA-trend (±2.0) alltid dominerer.
Dette er bevisst — i en sterk trend er RSI-overkjøpt ikke et like sterkt signal.

### FMP-feltnavnkartlegging
FMP via OpenBB bruker andre feltnavn enn forventet:
- P/E: `price_to_earnings` (ikke `pe_ratio`)
- Pris: `last_price` (ikke `price`)
- 52u: `year_high` / `year_low`
- ROE/ROA: kun tilgjengelig via `metrics`-endepunkt (ikke `ratios`)

## Rapporter og logger

```
reports/portfolio_state.json  # Porteføljetilstand (auto-lagret/-lastet)
reports/logs/agent.log        # Løpende logg
reports/trade_log.json        # Alle handler med begrunnelse
reports/learning_log.json     # Læringslogg (DuckDB eller JSON fallback)
```

## Neste steg (fase 5)

1. Kjør `python main.py --days 30` og observer beslutninger
2. Evaluer `reports/trade_log.json` — er begrunnelsene fornuftige?
3. Juster `risk.min_confidence_to_buy` og `portfolio.max_position_pct` etter behov
4. Vurder å aktivere sentimentanalyse (`sentiment.enabled: true`) for bedre signaler
