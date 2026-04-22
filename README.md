# Investeringsagent

Autonom AI-agent for papirhandel innenfor norsk aksjesparekonto (ASK).
Analyserer Oslo Børs-aksjer med teknisk, fundamental og sentiment-analyse,
og tar kjøp/salg-beslutninger via LLM med full begrunnelseslogg.
Husker porteføljen mellom kjøringer og vurderer daglig om posisjoner skal
beholdes, selges eller om nye skal åpnes.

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

**Markedsdata (valgfri forbedring):**

| Leverandør | Nøkkel | Hva du får |
|-----------|--------|-----------|
| [Financial Modeling Prep](https://financialmodelingprep.com/developer/docs/) | `FMP_API_KEY` | EV/EBITDA, PEG, analytikerkonsensus for US-aksjer |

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

Skal gi `191 passed`.

---

## Hva gjør agenten?

Én kjøring gjør dette i rekkefølge:

| Steg | Agent | Hva |
|------|-------|-----|
| 1 | MarketScanner | Henter ~30 Oslo Børs-kandidater filtrert på volum/markedsverdi |
| 2 | TechnicalAnalyst | RSI, MACD, SMA-trend → bullish/bearish score |
| 3 | FundamentalAnalyst | P/E, EPS, vekst via OpenBB/FMP → yfinance fallback |
| 4 | RiskManager | Kelly Criterion posisjonsstørrelse, stop-loss, ASK-compliance |
| 5 | PortfolioManager | LLM syntetiserer alle signaler → BUY/SELL/HOLD + begrunnelse |
| 6 | PaperBroker | Simulerer ordre med Nordnet-gebyrer (0.075%, min 25 NOK) og slippage |
| 7 | Memory | Lagrer handel og læringspunkter i DuckDB |
| 8 | State | Porteføljetilstand skrives til `reports/portfolio_state.json` |

Neste kjøring laster eksisterende posisjoner og vurderer HOLD/SELL før nye kjøp.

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

yfinance (direkte)    → Prisnivå, RSI/MACD, 52-ukers high/low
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
reports/trade_log.json         # Alle handler med LLM-begrunnelse
reports/learning_log.json      # Hva agenten har lært
```

---

## Struktur

```
agents/
  market_scanner.py      Finn Oslo Børs-kandidater
  technical_analyst.py   RSI, MACD, SMA-analyse
  fundamental_analyst.py P/E, inntjening, balanse
  sentiment_analyst.py   E24/DN nyheter (disabled by default)
  risk_manager.py        Kelly Criterion, stop-loss, sektorgrenser
  portfolio_manager.py   LLM-beslutning (BUY/SELL/HOLD)
core/
  orchestrator.py        Koordinerer alle agenter
  portfolio.py           Porteføljetilstand (immutabel, serialiserbar)
  ask_engine.py          ASK skatteberegning og compliance
  memory.py              DuckDB læringslogg
data/
  market_data.py         yfinance-adapter for .OL-aksjer
  openbb_fundamentals.py OpenBB/FMP-adapter med yfinance-fallback
  openbb_adapter.py      Historiske kurser via OpenBB
execution/
  paper_broker.py        Paper trading simulator (save/load tilstand)
backtest/
  engine.py              Historisk backtesting
tests/                   191 enhetstester (ingen API-nøkkel nødvendig)
```

---

## Fase-plan

- [x] **Fase 1–3**: Fundament, agenter, orkestrering
- [x] **Fase 4**: Backtesting-motor
- [x] **Fase 4b**: OpenBB/FMP fundamentaldata + porteføljetilstand på tvers av kjøringer
- [ ] **Fase 5**: Kjør paper trading 30+ dager, evaluer resultater
- [ ] **Fase 6**: Live handel via Nordnet eller Saxo API

---

## Krav

- Python 3.11+
- Se `requirements.txt` for alle avhengigheter
- `pandas-ta` anbefalt for full teknisk analyse (faller tilbake til enkel SMA/RSI uten)
