# Investeringsagent

Autonom AI-agent for papirhandel innenfor norsk aksjesparekonto (ASK).
Analyserer Oslo Børs-aksjer med teknisk, fundamental og sentimentanalyse,
og tar kjøp/salg-beslutninger via LLM med full begrunnelseslogg.
Husker porteføljen mellom kjøringer. Støtter en to-fase daglig kjøring
(signal om morgenen, fill-sjekk etter børsslutt) som speiler live trading.

## Kom i gang

### 1. Installer avhengigheter

```bash
pip install -r requirements.txt
```

### 2. API-nøkler (valgfri, men anbefalt)

Kopier `.env.example` til `.env` og legg inn nøkler:

```bash
cp .env.example .env
```

**LLM (velg én):**

| Leverandør | Nøkkel | Gratis? |
|-----------|--------|---------|
| [Google Gemini](https://aistudio.google.com/app/apikey) | `GOOGLE_API_KEY` | Ja |
| OpenAI | `OPENAI_API_KEY` | Nei |
| Mistral | `MISTRAL_API_KEY` | Begrenset |
| Anthropic | `ANTHROPIC_API_KEY` | Nei |

**Markedsdata (valgfri forbedring):**

| Leverandør | Nøkkel | Hva du får |
|-----------|--------|-----------|
| [Financial Modeling Prep](https://financialmodelingprep.com/developer/docs/) | `FMP_API_KEY` | EV/EBITDA, PEG, analytikerkonsensus |

Uten nøkler kjører agenten med HOLD-beslutninger og yfinance-data.

### 3. Kjør

```bash
# Én analyse-runde (henter kandidater → analyserer → beslutter → lagrer portefølje)
python main.py

# Simuler 30 dager (30 runder, ingen pause)
python main.py --days 30

# Vis nåværende portefølje (laster lagret tilstand)
python main.py --status
```

### 4. Verifiser at alt fungerer

```bash
python -m pytest tests/ -v
```

Skal gi `270 passed`.

---

## To-fase daglig kjøring

Agenten er designet for å kjøres i to faser per dag, slik at limitordrer legges
kl. 09:00 og sjekkes mot faktisk OHLC kl. 17:30:

```bash
# Morgen (f.eks. 09:00): analyser markedet, kø limitordrer
python main.py --signal

# Ettermiddag (f.eks. 17:30): sjekk hvilke ordrer som ble fylt
python main.py --fill-check

# Spesifiser dato eksplisitt (nyttig for testing/replay)
python main.py --signal --date 2026-04-22
python main.py --fill-check --date 2026-04-22
```

### Automatiser med cron (Linux/macOS)

```cron
# crontab -e
0 9  * * 1-5  cd /path/to/Investerings_agent && python main.py --signal    >> logs/signal.log 2>&1
30 17 * * 1-5  cd /path/to/Investerings_agent && python main.py --fill-check >> logs/fill.log 2>&1
```

### Automatiser med Windows Task Scheduler

```powershell
# Kjør én gang som administrator:
powershell -ExecutionPolicy Bypass -File tasks\register_tasks.ps1
```

Registrerer `InvesteringsagentSignal` (09:00) og `InvesteringsagentFyll` (17:30) man–fre.

---

## Hva gjør agenten?

Én kjøring gjør dette i rekkefølge:

| Steg | Agent | Hva |
|------|-------|-----|
| 1 | MarketScanner | Henter ~30 Oslo Børs-kandidater filtrert på volum/markedsverdi |
| 2 | TechnicalAnalyst | RSI, MACD, SMA-trend → bullish/bearish score |
| 3 | FundamentalAnalyst | P/E, EPS, vekst via OpenBB/FMP → yfinance fallback |
| 4 | MacroAnalyst | OBX-regime (bull/sideways/bear) via SMA50/SMA200 |
| 5 | RiskManager | Kelly Criterion med regime-skalering, stop-loss, ASK-compliance |
| 6 | PortfolioManager | LLM syntetiserer alle signaler + regime-kontekst → BUY/SELL/HOLD |
| 7 | PaperBroker | Simulerer ordre med Nordnet-gebyrer (0.075%, min 25 NOK) og slippage |
| 8 | Memory | Lagrer handel og læringspunkter i DuckDB |
| 9 | State | Porteføljetilstand skrives til `reports/portfolio_state.json` |

Neste kjøring laster eksisterende posisjoner og vurderer HOLD/SELL før nye kjøp.

### Makroregime-logikk

`MacroAnalyst` klassifiserer markedet basert på OBX vs. 50d og 200d SMA:

| Regime | Betingelse | Kelly-multiplikator |
|--------|-----------|---------------------|
| BULL | OBX over begge SMA | 1.00× |
| SIDEWAYS | OBX mellom SMA50 og SMA200 | 0.75× |
| BEAR | OBX under begge SMA | 0.50× |

Regime-konteksten injiseres i LLM-promptet slik at modellen kan ta hensyn
til markedssituasjonen i sin begrunnelse.

---

## ASK-regler som håndheves

- **Kun EEA-aksjer**: Oslo Børs (`.OL`) er alltid godkjent. Utenlandske tickers avvises.
- **Transaksjonsgebyrer**: Nordnet-modell, minimum 25 NOK per handel
- **Stop-loss**: 10% fast + 8% trailing (konfigurerbart)
- **Maksimal sektorkonsentrasjon**: 35% per sektor
- **Kontantreserve**: Alltid 5% likvid

---

## Datakilder

```
OpenBB Platform v4
  └── FMP provider    → EV/EBITDA, PEG, analytikerkonsensus (krever FMP_API_KEY)
  └── yfinance        → Fallback for alle tickers, alltid tilgjengelig

yfinance (direkte)    → Prisnivå, RSI/MACD, 52-ukers high/low, OBX-historikk
```

FMP gratis tier dekker US-aksjer. Internasjonale tickers (`.OL`) faller
automatisk tilbake til yfinance.

---

## Konfigurasjon

Alle parametere i [`config/config.yaml`](config/config.yaml):

```yaml
portfolio:
  start_capital_nok: 100000    # Virtuell startkapital
  max_positions: 15
  max_position_pct: 20.0       # Maks 20% i én aksje

risk:
  stop_loss_pct: 10.0
  min_confidence_to_buy: 0.65  # LLM-confidence terskel

llm:
  provider: "gemini"           # gemini | openai | mistral | anthropic
```

---

## Rapporter og tilstand

```
reports/portfolio_state.json   # Porteføljetilstand (lastes ved neste kjøring)
reports/logs/agent.log         # Løpende logg
reports/logs/signal_*.log      # Stdout/stderr fra signal-fase (Task Scheduler)
reports/logs/fill_*.log        # Stdout/stderr fra fill-fase (Task Scheduler)
reports/trade_log.json         # Alle handler med LLM-begrunnelse
reports/learning_log.json      # Hva agenten har lært
```

---

## Struktur

```
agents/
  market_scanner.py      Finn Oslo Børs-kandidater
  technical_analyst.py   RSI, MACD, SMA-analyse
  fundamental_analyst.py P/E, inntjening, balanse (OpenBB/FMP + yfinance fallback)
  sentiment_analyst.py   E24/DN nyheter (disabled by default)
  macro_analyst.py       OBX-regime: bull/sideways/bear + Kelly-multiplikator
  risk_manager.py        Kelly Criterion med regime-skalering, stop-loss, sektorgrenser
  portfolio_manager.py   LLM-beslutning (BUY/SELL/HOLD) med regime-kontekst
core/
  orchestrator.py        Koordinerer alle agenter, to-fase-arkitektur
  portfolio.py           Porteføljetilstand (immutabel, serialiserbar)
  ask_engine.py          ASK skatteberegning og compliance
  memory.py              DuckDB læringslogg
data/
  market_data.py         yfinance-adapter for .OL-aksjer
  openbb_fundamentals.py OpenBB/FMP-adapter med yfinance-fallback
  openbb_adapter.py      Historiske kurser via OpenBB
execution/
  paper_broker.py        Paper trading simulator med ventende limitordrer
  ohlc_fill_simulator.py Sjekker om limitordrer ble fylt basert på OHLC
tasks/
  signal_phase.ps1       Windows: morgen-kjøring (09:00)
  fill_phase.ps1         Windows: ettermiddag-kjøring (17:30)
  register_tasks.ps1     Registrer begge i Windows Task Scheduler (kjør som admin)
backtest/
  engine.py              Historisk backtesting
tests/                   270 enhetstester (ingen API-nøkkel nødvendig)
```

---

## Fase-plan

- [x] **Fase 1–3**: Fundament, agenter, orkestrering
- [x] **Fase 4**: Backtesting-motor
- [x] **Fase 4b**: OpenBB/FMP fundamentaldata + porteføljetilstand på tvers av kjøringer
- [x] **Fase 3c**: MacroAnalyst + OBX-regime med Kelly-skalering og LLM-kontekst
- [x] **Fase 4c**: To-fase daglig kjøring (signal + fill) med Windows Task Scheduler
- [ ] **Fase 5**: Kjør paper trading 30+ dager på Linux/cron, evaluer resultater
- [ ] **Fase 6**: Live handel via Nordnet eller Saxo API

---

## Krav

- Python 3.11+
- Se `requirements.txt` for alle avhengigheter
- `pandas-ta` anbefalt for full teknisk analyse (faller tilbake til enkel SMA/RSI uten)
