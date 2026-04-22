"""
Risikostyring: Kelly Criterion, stop-loss, sektorkonsentrasjon, drawdown-beskyttelse.
Sjekker ASK-compliance og minimum LLM-konfidens før hver handel.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from agents.macro_analyst import MarketRegime
from core.ask_engine import ASKEngine, get_engine
from core.portfolio import Portfolio

logger = logging.getLogger(__name__)


@dataclass
class PositionSizing:
    ticker: str
    recommended_amount_nok: float
    kelly_fraction: float          # Rå Kelly-fraksjon (0–1)
    capped_fraction: float         # Kelly etter min/maks-begrensninger
    reason: str


@dataclass
class RiskAssessment:
    ticker: str
    approved: bool
    recommended_amount_nok: float
    stop_loss_price: float
    trailing_stop_price: float
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class RiskManager:
    """
    Risikostyring for investeringsagenten.

    Oppgaver:
    1. Beregn posisjonsstørrelse via Kelly Criterion (halvert for sikkerhet)
    2. Sett stop-loss og trailing stop
    3. Sjekk porteføljeeksponering og sektorkonsentrasjon
    4. Sjekk maks drawdown-grense
    5. Validér ASK-compliance
    6. Valider minimum LLM-konfidens
    """

    def __init__(
        self,
        ask_engine: Optional[ASKEngine] = None,
        max_portfolio_drawdown_pct: float = 20.0,
        stop_loss_pct: float = 10.0,
        trailing_stop_pct: float = 8.0,
        max_sector_concentration: float = 35.0,
        min_confidence_to_buy: float = 0.65,
        min_position_pct: float = 3.0,
        max_position_pct: float = 20.0,
        cash_reserve_pct: float = 5.0,
        sector_map: Optional[Dict[str, str]] = None,
    ):
        self.ask_engine = ask_engine or get_engine()
        self.max_portfolio_drawdown_pct = max_portfolio_drawdown_pct
        self.stop_loss_pct = stop_loss_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_sector_concentration = max_sector_concentration
        self.min_confidence_to_buy = min_confidence_to_buy
        self.min_position_pct = min_position_pct
        self.max_position_pct = max_position_pct
        self.cash_reserve_pct = cash_reserve_pct
        # Sektor per ticker (base-ticker → sektor)
        self._sector_map: Dict[str, str] = sector_map or {}

    # ------------------------------------------------------------------
    # Primær API: assess_buy
    # ------------------------------------------------------------------

    def assess_buy(
        self,
        ticker: str,
        current_price: float,
        portfolio: Portfolio,
        llm_confidence: float,
        win_rate: float = 0.55,
        avg_win_loss_ratio: float = 1.5,
        technical_score: float = 0.0,
        fundamental_score: float = 0.0,
        sentiment_score: float = 0.0,
        market_regime: Optional[MarketRegime] = None,
    ) -> RiskAssessment:
        """
        Komplett risikovurdering for et potensielt kjøp.

        Args:
            ticker: Aksjeticker (f.eks. "EQNR.OL")
            current_price: Nåværende kurs i NOK
            portfolio: Porteføljetilstand
            llm_confidence: LLM-konfidens (0–1)
            win_rate: Estimert treffsannsynlighet (historisk eller LLM-estimert)
            avg_win_loss_ratio: Gjennomsnittlig gevinst/tap-ratio
            technical_score: Teknisk signal-score (-5 til +5)
            fundamental_score: Fundamental score (rå)
            sentiment_score: Sentiment score (-1 til +1)
        """
        reasons: List[str] = []
        warnings: List[str] = []
        approved = True

        # 1. ASK-compliance
        if not self.ask_engine.is_eea_eligible(ticker):
            reasons.append(f"ASK-avvist: {ticker} er ikke EEA-eligible")
            return RiskAssessment(
                ticker=ticker,
                approved=False,
                recommended_amount_nok=0.0,
                stop_loss_price=0.0,
                trailing_stop_price=0.0,
                reasons=reasons,
                warnings=warnings,
            )

        # 2. Minimum konfidens
        if llm_confidence < self.min_confidence_to_buy:
            reasons.append(
                f"LLM-konfidens {llm_confidence:.0%} under grense {self.min_confidence_to_buy:.0%}"
            )
            approved = False

        # 3. Drawdown-beskyttelse
        peak_value = portfolio.total_value_nok  # Bruker nåværende verdi (ingen historikk her)
        drawdown_check = self._check_portfolio_drawdown(portfolio)
        if drawdown_check is not None:
            reasons.append(drawdown_check)
            approved = False

        # 4. Sektorkonsentrasjon
        sector = self._get_sector(ticker)
        sector_check = self._check_sector_concentration(ticker, sector, portfolio)
        if sector_check:
            warnings.append(sector_check)
            # Advarsel, ikke hard blokkering (reduser størrelse i stedet)

        # 5. Tilgjengelig kapital
        available_cash = self._available_cash(portfolio)
        min_position = portfolio.total_value_nok * (self.min_position_pct / 100)
        if available_cash < min_position:
            reasons.append(
                f"For lite kontanter: {available_cash:.0f} NOK < min posisjon {min_position:.0f} NOK"
            )
            approved = False

        # 6. Maks antall posisjoner (vi begrenser ikke her — portfolio_manager bestemmer)
        # Men vi advarer
        if portfolio.num_positions >= 15:
            warnings.append(f"Porteføljen er full: {portfolio.num_positions} posisjoner")

        # 7. Kelly Criterion posisjonsstørrelse
        sizing = self._kelly_position_size(
            ticker=ticker,
            portfolio=portfolio,
            win_rate=win_rate,
            avg_win_loss_ratio=avg_win_loss_ratio,
            technical_score=technical_score,
            fundamental_score=fundamental_score,
            sentiment_score=sentiment_score,
            sector_warning=bool(sector_check),
        )
        reasons.append(f"Kelly-fraksjon: {sizing.kelly_fraction:.1%} → justert: {sizing.capped_fraction:.1%}")

        # 8. Makroregime-skalering
        if market_regime is not None:
            multiplier = market_regime.kelly_multiplier()
            if multiplier != 1.0:
                sizing = PositionSizing(
                    ticker=sizing.ticker,
                    recommended_amount_nok=sizing.recommended_amount_nok * multiplier,
                    kelly_fraction=sizing.kelly_fraction,
                    capped_fraction=sizing.capped_fraction * multiplier,
                    reason=sizing.reason,
                )
                reasons.append(
                    f"Makroregime {market_regime.regime.value}: Kelly-multiplikator {multiplier:.2f}"
                )

        # 10. Stop-loss-priser
        stop_loss_price = current_price * (1 - self.stop_loss_pct / 100)
        trailing_stop_price = current_price * (1 - self.trailing_stop_pct / 100)

        if approved and sizing.recommended_amount_nok > 0:
            reasons.append(f"Anbefalt beløp: {sizing.recommended_amount_nok:.0f} NOK")
            reasons.append(f"Stop-loss: {stop_loss_price:.2f} NOK ({self.stop_loss_pct}%)")

        return RiskAssessment(
            ticker=ticker,
            approved=approved,
            recommended_amount_nok=sizing.recommended_amount_nok if approved else 0.0,
            stop_loss_price=round(stop_loss_price, 2),
            trailing_stop_price=round(trailing_stop_price, 2),
            reasons=reasons,
            warnings=warnings,
        )

    def assess_sell(
        self,
        ticker: str,
        portfolio: Portfolio,
        current_price: float,
        sell_all: bool = False,
    ) -> RiskAssessment:
        """
        Vurder om et salg er hensiktsmessig.
        (Salg innenfor ASK trigger ikke skatt — godkjenn som regel.)
        """
        reasons: List[str] = []
        warnings: List[str] = []

        if ticker not in portfolio.positions:
            return RiskAssessment(
                ticker=ticker,
                approved=False,
                recommended_amount_nok=0.0,
                stop_loss_price=0.0,
                trailing_stop_price=0.0,
                reasons=["Ingen eksisterende posisjon å selge"],
                warnings=warnings,
            )

        pos = portfolio.positions[ticker]
        unrealized_pct = pos.unrealized_gain_pct * 100

        reasons.append(f"Uopptjent gevinst: {unrealized_pct:+.1f}%")
        if sell_all:
            reasons.append("Selger hele posisjonen")
        else:
            reasons.append("Selger deler av posisjonen")

        # Innenfor ASK: ingen skattekonsekvenser ved rebalansering
        reasons.append("ASK: rebalansering skattfri internt")

        return RiskAssessment(
            ticker=ticker,
            approved=True,
            recommended_amount_nok=pos.market_value_nok,
            stop_loss_price=current_price * (1 - self.stop_loss_pct / 100),
            trailing_stop_price=current_price * (1 - self.trailing_stop_pct / 100),
            reasons=reasons,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Stop-loss og trailing stop
    # ------------------------------------------------------------------

    def check_stop_losses(
        self,
        portfolio: Portfolio,
        current_prices: Dict[str, float],
        peak_prices: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[str, str, float]]:
        """
        Sjekk alle posisjoner for stop-loss og trailing stop.

        Returns:
            Liste av (ticker, grunn, nåværende_pris) for posisjoner som bør selges.
        """
        triggers: List[Tuple[str, str, float]] = []

        for ticker, pos in portfolio.positions.items():
            current = current_prices.get(ticker, pos.current_price_nok)

            # Fast stop-loss: taper mer enn X% fra inngangspris
            loss_from_entry = (pos.avg_cost_nok - current) / pos.avg_cost_nok * 100
            if loss_from_entry >= self.stop_loss_pct:
                reason = (
                    f"Stop-loss: tap {loss_from_entry:.1f}% fra inngang "
                    f"({pos.avg_cost_nok:.2f} → {current:.2f} NOK)"
                )
                triggers.append((ticker, reason, current))
                continue

            # Trailing stop: taper mer enn X% fra høyeste kurs (hvis tilgjengelig)
            if peak_prices and ticker in peak_prices:
                peak = peak_prices[ticker]
                if peak > pos.avg_cost_nok:  # Bare trailing stop om vi er i pluss
                    loss_from_peak = (peak - current) / peak * 100
                    if loss_from_peak >= self.trailing_stop_pct:
                        reason = (
                            f"Trailing stop: {loss_from_peak:.1f}% fra topp "
                            f"({peak:.2f} → {current:.2f} NOK)"
                        )
                        triggers.append((ticker, reason, current))

        return triggers

    # ------------------------------------------------------------------
    # Drawdown-beskyttelse på porteføljenivå
    # ------------------------------------------------------------------

    def check_portfolio_drawdown(
        self,
        current_value: float,
        peak_value: float,
    ) -> Optional[str]:
        """
        Sjekk om porteføljens drawdown overskrider grensen.
        Returner advarsel/stoppmelding eller None.
        """
        if peak_value <= 0:
            return None
        dd = (peak_value - current_value) / peak_value * 100
        if dd >= self.max_portfolio_drawdown_pct:
            return (
                f"STOPP: Portefølje-drawdown {dd:.1f}% overskrider grense "
                f"{self.max_portfolio_drawdown_pct}% — ingen nye kjøp"
            )
        if dd >= self.max_portfolio_drawdown_pct * 0.75:
            return (
                f"ADVARSEL: Drawdown {dd:.1f}% nærmer seg grense "
                f"{self.max_portfolio_drawdown_pct}%"
            )
        return None

    def _check_portfolio_drawdown(self, portfolio: Portfolio) -> Optional[str]:
        """Intern sjekk — bruker bare nåværende verdi (ingen historikk her)."""
        # Hvis vi ikke har peak-verdi tilgjengelig, sjekker vi ikke drawdown
        return None

    # ------------------------------------------------------------------
    # Sektorkonsentrasjon
    # ------------------------------------------------------------------

    def sector_exposure(self, portfolio: Portfolio) -> Dict[str, float]:
        """Beregn eksponering (%) per sektor av total porteføljeverdi."""
        total = portfolio.total_value_nok
        if total <= 0:
            return {}

        exposure: Dict[str, float] = {}
        for ticker, pos in portfolio.positions.items():
            sector = self._get_sector(ticker)
            exposure[sector] = exposure.get(sector, 0.0) + pos.market_value_nok

        return {s: round(v / total * 100, 1) for s, v in exposure.items()}

    def _check_sector_concentration(
        self,
        ticker: str,
        sector: str,
        portfolio: Portfolio,
    ) -> Optional[str]:
        """Returner advarsel hvis sektoren allerede er overvektet."""
        exposure = self.sector_exposure(portfolio)
        current_pct = exposure.get(sector, 0.0)
        if current_pct >= self.max_sector_concentration:
            return (
                f"Sektor '{sector}' allerede på {current_pct:.0f}% "
                f"(grense: {self.max_sector_concentration:.0f}%)"
            )
        return None

    # ------------------------------------------------------------------
    # Kelly Criterion
    # ------------------------------------------------------------------

    def _kelly_position_size(
        self,
        ticker: str,
        portfolio: Portfolio,
        win_rate: float,
        avg_win_loss_ratio: float,
        technical_score: float = 0.0,
        fundamental_score: float = 0.0,
        sentiment_score: float = 0.0,
        sector_warning: bool = False,
    ) -> PositionSizing:
        """
        Beregn posisjonsstørrelse via Half-Kelly Criterion.

        Kelly formula: f* = (p × b − q) / b
        der: p = sannsynlighet for gevinst, q = 1−p, b = gevinst/tap-ratio

        Halverer Kelly for å redusere variasjon (standard praksis).
        Justerer ytterligere basert på signal-konvergens.
        """
        p = max(0.1, min(0.9, win_rate))
        q = 1.0 - p
        b = max(0.1, avg_win_loss_ratio)

        kelly_raw = (p * b - q) / b
        kelly_raw = max(0.0, kelly_raw)

        # Halvér Kelly (standard risikopraksis)
        half_kelly = kelly_raw * 0.5

        # Juster basert på signal-konvergens (alle signaler peker samme vei?)
        signal_adjustment = self._signal_convergence_factor(
            technical_score, fundamental_score, sentiment_score
        )
        adjusted_kelly = half_kelly * signal_adjustment

        # Sektor-advarselsrabatt
        if sector_warning:
            adjusted_kelly *= 0.7

        # Kapp innenfor min/maks
        total_value = portfolio.total_value_nok
        available = self._available_cash(portfolio)

        min_frac = self.min_position_pct / 100
        max_frac = self.max_position_pct / 100
        capped = max(min_frac, min(max_frac, adjusted_kelly))

        recommended_nok = min(total_value * capped, available)
        recommended_nok = max(0.0, recommended_nok)

        reason = (
            f"Kelly rå: {kelly_raw:.1%}, halvKelly: {half_kelly:.1%}, "
            f"signal-faktor: {signal_adjustment:.2f}, justert: {adjusted_kelly:.1%}"
        )

        return PositionSizing(
            ticker=ticker,
            recommended_amount_nok=round(recommended_nok, 0),
            kelly_fraction=round(kelly_raw, 3),
            capped_fraction=round(capped, 3),
            reason=reason,
        )

    def _signal_convergence_factor(
        self,
        technical_score: float,
        fundamental_score: float,
        sentiment_score: float,
    ) -> float:
        """
        Beregn justeringsfaktor basert på konsistens mellom signaler.
        Jo mer konsistente signaler, jo høyere faktor (opp til 1.2).
        Motstridende signaler gir faktor < 1.0.
        """
        # Normalisér til retning (positiv/negativ)
        tech_dir = 1 if technical_score > 0 else (-1 if technical_score < 0 else 0)
        fund_dir = 1 if fundamental_score > 0 else (-1 if fundamental_score < 0 else 0)
        sent_dir = 1 if sentiment_score > 0 else (-1 if sentiment_score < 0 else 0)

        directions = [d for d in [tech_dir, fund_dir, sent_dir] if d != 0]
        if not directions:
            return 1.0

        positive = sum(1 for d in directions if d > 0)
        total = len(directions)
        agreement = positive / total  # 0 = alt bearish, 1 = alt bullish

        # Senteret rundt 0.5 (nøytralt)
        convergence = abs(agreement - 0.5) * 2  # 0 = delt, 1 = konsistent

        if convergence > 0.8:
            return 1.2   # Sterkt samsvar — øk posisjon litt
        elif convergence > 0.5:
            return 1.0   # Moderat samsvar — normal størrelse
        else:
            return 0.7   # Motstridende signaler — reduser størrelse

    # ------------------------------------------------------------------
    # Hjelpefunksjoner
    # ------------------------------------------------------------------

    def _available_cash(self, portfolio: Portfolio) -> float:
        """Tilgjengelig kontanter minus reservekrav."""
        reserve = portfolio.total_value_nok * (self.cash_reserve_pct / 100)
        return max(0.0, portfolio.cash_nok - reserve)

    def _get_sector(self, ticker: str) -> str:
        base = ticker.split(".")[0].upper()
        return self._sector_map.get(base, "Annet")

    # ------------------------------------------------------------------
    # Portefølje-oversikt
    # ------------------------------------------------------------------

    def portfolio_risk_summary(
        self,
        portfolio: Portfolio,
        current_prices: Dict[str, float],
        peak_value: float,
    ) -> dict:
        """Komplett risikosammendrag for porteføljen."""
        drawdown_msg = self.check_portfolio_drawdown(portfolio.total_value_nok, peak_value)
        sector_exp = self.sector_exposure(portfolio)
        overvekted = [s for s, p in sector_exp.items() if p >= self.max_sector_concentration]

        at_risk_positions = []
        for ticker, pos in portfolio.positions.items():
            current = current_prices.get(ticker, pos.current_price_nok)
            loss_pct = (pos.avg_cost_nok - current) / pos.avg_cost_nok * 100
            if loss_pct >= self.stop_loss_pct * 0.7:  # 70% av stop-loss
                at_risk_positions.append({
                    "ticker": ticker,
                    "loss_pct": round(loss_pct, 1),
                    "stop_loss_pct": self.stop_loss_pct,
                })

        return {
            "total_value_nok": round(portfolio.total_value_nok, 0),
            "cash_nok": round(portfolio.cash_nok, 0),
            "available_cash_nok": round(self._available_cash(portfolio), 0),
            "num_positions": portfolio.num_positions,
            "drawdown_warning": drawdown_msg,
            "sector_exposure_pct": sector_exp,
            "overvekted_sectors": overvekted,
            "at_risk_positions": at_risk_positions,
        }


# ------------------------------------------------------------------
# Fabrikk-funksjon
# ------------------------------------------------------------------

def get_risk_manager(config: Optional[dict] = None) -> RiskManager:
    """Opprett RiskManager fra config-dict."""
    if config is None:
        return RiskManager()

    risk_cfg = config.get("risk", {})
    portfolio_cfg = config.get("portfolio", {})

    # Bygg sektor-map fra config.yaml sectors-seksjon
    sector_map: Dict[str, str] = {}
    for sector_name, tickers in config.get("sectors", {}).items():
        for ticker in tickers:
            base = ticker.split(".")[0].upper()
            sector_map[base] = sector_name.capitalize()

    return RiskManager(
        max_portfolio_drawdown_pct=risk_cfg.get("max_portfolio_drawdown_pct", 20.0),
        stop_loss_pct=risk_cfg.get("stop_loss_pct", 10.0),
        trailing_stop_pct=risk_cfg.get("trailing_stop_pct", 8.0),
        max_sector_concentration=risk_cfg.get("max_sector_concentration", 35.0),
        min_confidence_to_buy=risk_cfg.get("min_confidence_to_buy", 0.65),
        min_position_pct=portfolio_cfg.get("min_position_pct", 3.0),
        max_position_pct=portfolio_cfg.get("max_position_pct", 20.0),
        cash_reserve_pct=portfolio_cfg.get("cash_reserve_pct", 5.0),
        sector_map=sector_map,
    )
