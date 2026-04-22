"""
Portef\u00f8ljemanager: LLM-basert beslutningsagent.
Syntetiserer tekniske, fundamentale og sentiment-signaler til konkrete handlebeslutninger.
St\u00f8tter Gemini, OpenAI, Mistral og Anthropic via konfigurasjon.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from agents.macro_analyst import MarketRegime

logger = logging.getLogger(__name__)

_REGIME_GUIDANCE: Dict[str, str] = {
    "bull": (
        "Markedet er i BULL-regime (OBX over begge glidende gjennomsnitt). "
        "Trend er din venn — vurder å kjøpe på tilbakegang og hold vinnere lenger."
    ),
    "sideways": (
        "Markedet er i SIDEWAYS-regime (OBX mellom 50d og 200d SMA). "
        "Vær selektiv: foretrekk defensiv eksponering og sett strengere krav til konfidens."
    ),
    "bear": (
        "Markedet er i BEAR-regime (OBX under begge glidende gjennomsnitt). "
        "Kapitalvern prioriteres: unngå nye kjøp med lav konfidens, "
        "vurder å redusere eksisterende posisjoner og hold høy kontantandel."
    ),
}


@dataclass
class TradeDecision:
    ticker: str
    action: str                    # "BUY" | "SELL" | "HOLD" | "WATCH"
    size_pct: float                # Prosent av portef\u00f8lje (0 for HOLD/SELL-all)
    confidence: float              # 0.0 til 1.0
    reasoning: str
    key_factors: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    target_price: Optional[float] = None
    stop_loss_price: Optional[float] = None


class PortfolioManager:
    """
    LLM-basert portef\u00f8ljemanager.

    Bruker en valgt LLM-leverand\u00f8r til \u00e5 ta handlebeslutninger basert p\u00e5:
    - Teknisk analyse (RSI, MACD, Bollinger, EMA)
    - Fundamental analyse (P/E, EPS, dividende, gjeld)
    - Sentiment-analyse (nyheter, Reddit)
    - Portef\u00f8ljetilstand og risikokrav
    - Historiske "lessons learned" fra memory
    """

    SYSTEM_PROMPT = """Du er en erfaren kvantitativ analytiker og porteføljeforsvalter
som spesialiserer seg på norske aksjer på Oslo Børs.

Din jobb er å ta presise handlebeslutninger basert på teknisk analyse, fundamental
analyse og sentiment-data. Du opererer innenfor en norsk aksjesparekonto (ASK) der
rebalansering er skattefri.

RETNINGSLINJER:
1. Baser beslutninger på konkrete data, ikke spekulasjon
2. Vær konservativ — det er bedre å gå glipp av en mulighet enn å tape kapital
3. Diversifiser — unngå for stor eksponering i én aksje eller sektor
4. Lær av historiske feil — les "Erfaringer fra tidligere handler" nøye
5. Begrunn ALLTID beslutningen med spesifikke tall og indikatorer

Svar KUN med gyldig JSON i dette formatet:
{
  "action": "BUY" | "SELL" | "HOLD" | "WATCH",
  "size_pct": <float 0-20, prosent av portefølje>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<detaljert begrunnelse>",
  "key_factors": ["<faktor1>", "<faktor2>", ...],
  "risks": ["<risiko1>", "<risiko2>", ...],
  "target_price": <float eller null>,
  "stop_loss_price": <float eller null>
}"""

    # Minimum sekunder mellom LLM-kall (per leverandør)
    _RPM_LIMITS: Dict[str, float] = {
        "gemini": 4.5,    # 15 RPM → 4.0s min, bruker 4.5s for margin
        "openai": 1.0,
        "mistral": 1.0,
        "anthropic": 1.0,
    }

    def __init__(
        self,
        provider: str = "gemini",
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._model = model or self._default_model()
        self._client = None
        self._last_call_time: float = 0.0

    def _default_model(self) -> str:
        defaults = {
            "gemini": "gemini-3.1-flash-lite-preview",
            "openai": "gpt-4o-mini",
            "mistral": "mistral-small-latest",
            "anthropic": "claude-sonnet-4-6",
        }
        return defaults.get(self.provider, "gemini-3.1-flash-lite-preview")

    def _get_client(self):
        """Lazy-initialiser LLM-klient."""
        if self._client is not None:
            return self._client

        if self.provider == "gemini":
            try:
                from google import genai
                api_key = os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("GOOGLE_API_KEY ikke satt")
                self._client = genai.Client(api_key=api_key)
            except ImportError:
                raise ImportError("Installer: pip install google-genai")

        elif self.provider == "openai":
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY ikke satt")
                self._client = OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("Installer: pip install openai")

        elif self.provider == "mistral":
            try:
                from mistralai import Mistral
                api_key = os.getenv("MISTRAL_API_KEY")
                if not api_key:
                    raise ValueError("MISTRAL_API_KEY ikke satt")
                self._client = Mistral(api_key=api_key)
            except ImportError:
                raise ImportError("Installer: pip install mistralai")

        elif self.provider == "anthropic":
            try:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("ANTHROPIC_API_KEY ikke satt")
                self._client = anthropic.Anthropic(api_key=api_key)
            except ImportError:
                raise ImportError("Installer: pip install anthropic")

        else:
            raise ValueError(f"Ukjent LLM-leverandør: {self.provider}")

        return self._client

    def decide(
        self,
        ticker: str,
        current_price: float,
        technical_data: dict,
        fundamental_data: dict,
        sentiment_data: dict,
        portfolio_summary: dict,
        risk_summary: dict,
        lessons_learned: Optional[List[str]] = None,
        market_regime: Optional["MarketRegime"] = None,
    ) -> TradeDecision:
        """
        Tar en handlebeslutning for en gitt aksje.

        Returns:
            TradeDecision med action, størrelse, konfidens og begrunnelse.
        """
        prompt = self._build_prompt(
            ticker=ticker,
            current_price=current_price,
            technical_data=technical_data,
            fundamental_data=fundamental_data,
            sentiment_data=sentiment_data,
            portfolio_summary=portfolio_summary,
            risk_summary=risk_summary,
            lessons_learned=lessons_learned or [],
            market_regime=market_regime,
        )

        try:
            raw_response = self._call_llm(prompt)
            decision = self._parse_response(raw_response, ticker, current_price)
            logger.info(
                "LLM beslutning for %s: %s (konfidens: %.0f%%)",
                ticker, decision.action, decision.confidence * 100,
            )
            return decision
        except Exception as e:
            logger.error("LLM feil for %s: %s", ticker, e)
            return TradeDecision(
                ticker=ticker,
                action="HOLD",
                size_pct=0.0,
                confidence=0.0,
                reasoning=f"LLM-feil: {str(e)[:100]}",
            )

    def decide_batch(
        self,
        candidates: List[dict],
        portfolio_summary: dict,
        risk_summary: dict,
        lessons_learned: Optional[List[str]] = None,
        market_regime: Optional["MarketRegime"] = None,
    ) -> List[TradeDecision]:
        """Analyser en liste med kandidater og ta beslutninger for alle."""
        decisions = []
        for c in candidates:
            try:
                decision = self.decide(
                    ticker=c["ticker"],
                    current_price=c.get("price_nok", 0.0),
                    technical_data=c.get("technical", {}),
                    fundamental_data=c.get("fundamental", {}),
                    sentiment_data=c.get("sentiment", {}),
                    portfolio_summary=portfolio_summary,
                    risk_summary=risk_summary,
                    lessons_learned=lessons_learned,
                    market_regime=market_regime,
                )
                decisions.append(decision)
            except Exception as e:
                logger.error("Feil i batch-beslutning for %s: %s", c.get("ticker"), e)
        return decisions

    # ------------------------------------------------------------------
    # Prompt-bygging
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        ticker: str,
        current_price: float,
        technical_data: dict,
        fundamental_data: dict,
        sentiment_data: dict,
        portfolio_summary: dict,
        risk_summary: dict,
        lessons_learned: List[str],
        market_regime: Optional["MarketRegime"] = None,
    ) -> str:
        parts = [
            f"## Analyse: {ticker} — Nåværende kurs: {current_price:.2f} NOK",
            "",
            "### Teknisk analyse",
            json.dumps(technical_data, ensure_ascii=False, indent=2),
            "",
            "### Fundamental analyse",
            json.dumps(fundamental_data, ensure_ascii=False, indent=2),
            "",
            "### Sentiment-analyse",
            json.dumps(sentiment_data, ensure_ascii=False, indent=2),
            "",
            "### Porteføljetilstand",
            json.dumps(portfolio_summary, ensure_ascii=False, indent=2),
            "",
            "### Risikoprofil",
            json.dumps(risk_summary, ensure_ascii=False, indent=2),
        ]

        if market_regime is not None:
            parts += [
                "",
                "### Makroregime (OBX-markedsstatus)",
                market_regime.summary(),
                "",
                _REGIME_GUIDANCE[market_regime.regime.value],
            ]

        if lessons_learned:
            parts += [
                "",
                "### Erfaringer fra tidligere handler (lær av disse!)",
                "\n".join(f"- {lesson}" for lesson in lessons_learned[-10:]),
            ]

        parts += [
            "",
            "Basert på dataene over: ta en handlebeslutning for " + ticker + ".",
            "Svar KUN med gyldig JSON.",
        ]

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # LLM-kall per leverandør
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        """Kall LLM med rate-limiting og retry ved 429."""
        min_interval = self._RPM_LIMITS.get(self.provider, 1.0)
        elapsed = time.time() - self._last_call_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        for attempt in range(2):
            try:
                self._last_call_time = time.time()
                return self._do_call_llm(prompt)
            except Exception as e:
                err_str = str(e)
                is_rate_limit = (
                    "429" in err_str
                    or "RESOURCE_EXHAUSTED" in err_str
                    or "rate_limit" in err_str.lower()
                    or "too many requests" in err_str.lower()
                )
                if is_rate_limit and attempt == 0:
                    wait = 65
                    logger.warning(
                        "429 rate limit fra %s — venter %ds og prøver igjen...",
                        self.provider, wait,
                    )
                    time.sleep(wait)
                    self._last_call_time = 0.0  # Nullstill timer etter lang pause
                else:
                    raise
        raise RuntimeError("LLM-kall mislyktes etter retry")  # Nås ikke normalt

    def _do_call_llm(self, prompt: str) -> str:
        client = self._get_client()

        if self.provider == "gemini":
            from google import genai as _genai
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=_genai.types.GenerateContentConfig(
                    system_instruction=self.SYSTEM_PROMPT,
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                ),
            )
            return response.text

        elif self.provider == "openai":
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content

        elif self.provider == "mistral":
            from mistralai import UserMessage, SystemMessage
            response = client.chat.complete(
                model=self._model,
                messages=[
                    SystemMessage(content=self.SYSTEM_PROMPT),
                    UserMessage(content=prompt),
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content

        elif self.provider == "anthropic":
            response = client.messages.create(
                model=self._model,
                max_tokens=self.max_tokens,
                system=self.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        raise ValueError(f"Ukjent leverandør: {self.provider}")

    # ------------------------------------------------------------------
    # JSON-parsing av LLM-svar
    # ------------------------------------------------------------------

    def _parse_response(
        self, raw: str, ticker: str, current_price: float
    ) -> TradeDecision:
        """Parse JSON fra LLM-svar, med fallback ved feil."""
        # Finn JSON-blokk i svaret
        text = raw.strip()
        if "```" in text:
            # Fjern markdown-kodeblokk
            start = text.find("{")
            end = text.rfind("}") + 1
            text = text[start:end]

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning("JSON-parse feil: %s\nRå svar: %s", e, raw[:200])
            return TradeDecision(
                ticker=ticker,
                action="HOLD",
                size_pct=0.0,
                confidence=0.0,
                reasoning=f"Parse-feil: {str(e)[:100]}. Rå: {raw[:100]}",
            )

        action = data.get("action", "HOLD").upper()
        if action not in ("BUY", "SELL", "HOLD", "WATCH"):
            action = "HOLD"

        return TradeDecision(
            ticker=ticker,
            action=action,
            size_pct=float(data.get("size_pct", 0.0)),
            confidence=float(data.get("confidence", 0.5)),
            reasoning=data.get("reasoning", "Ingen begrunnelse"),
            key_factors=data.get("key_factors", []),
            risks=data.get("risks", []),
            target_price=data.get("target_price"),
            stop_loss_price=data.get("stop_loss_price"),
        )

    def to_dict(self, decision: TradeDecision) -> dict:
        return {
            "ticker": decision.ticker,
            "action": decision.action,
            "size_pct": round(decision.size_pct, 2),
            "confidence": round(decision.confidence, 2),
            "reasoning": decision.reasoning,
            "key_factors": decision.key_factors,
            "risks": decision.risks,
            "target_price": decision.target_price,
            "stop_loss_price": decision.stop_loss_price,
        }


def get_portfolio_manager(config: Optional[dict] = None) -> PortfolioManager:
    """Opprett PortfolioManager fra config-dict."""
    if config is None:
        return PortfolioManager()

    llm_cfg = config.get("llm", {})
    provider = llm_cfg.get("provider", "gemini")
    models = llm_cfg.get("model", {})
    model = models.get(provider)

    return PortfolioManager(
        provider=provider,
        model=model,
        temperature=llm_cfg.get("temperature", 0.1),
        max_tokens=llm_cfg.get("max_tokens", 2000),
    )
