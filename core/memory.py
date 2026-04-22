"""
Trade-minne og l\u00e6ringslogg: lagrer handelshistorikk og "lessons learned" i DuckDB.
Gir LLM-agenten kontekst fra tidligere beslutninger og utfall.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import duckdb
    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False
    logger.warning("duckdb ikke installert. Kj\u00f8r: pip install duckdb")


@dataclass
class TradeRecord:
    trade_id: str
    ticker: str
    action: str                   # BUY | SELL
    shares: float
    price_nok: float
    amount_nok: float
    fee_nok: float
    timestamp: str
    reasoning: str
    confidence: float
    technical_score: float
    fundamental_score: float
    sentiment_score: float
    outcome_pct: Optional[float] = None   # Satt når posisjonen lukkes
    lesson_learned: Optional[str] = None


@dataclass
class LessonRecord:
    lesson_id: str
    ticker: str
    lesson: str
    context: str
    outcome_pct: float
    created_at: str
    applied_count: int = 0


class TradingMemory:
    """
    Persistent minne for investeringsagenten.

    Lagrer:
    - Alle handler med begrunnelse og utfall
    - "Lessons learned" etter tap eller uventede gevinster
    - Statistikk per aksje og sektor

    Bruker DuckDB for rask SQL-sp\u00f8rring med fallback til JSON.
    """

    def __init__(self, db_path: str = "reports/memory.duckdb"):
        self.db_path = db_path
        self._conn = None
        self._json_fallback: List[dict] = []
        self._lessons_fallback: List[dict] = []
        self._init_db()

    def _init_db(self) -> None:
        """Opprett tabeller hvis de ikke finnes."""
        if not DUCKDB_AVAILABLE:
            logger.info("DuckDB ikke tilgjengelig — bruker JSON-fallback")
            return

        try:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(self.db_path)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id        VARCHAR PRIMARY KEY,
                    ticker          VARCHAR NOT NULL,
                    action          VARCHAR NOT NULL,
                    shares          DOUBLE,
                    price_nok       DOUBLE,
                    amount_nok      DOUBLE,
                    fee_nok         DOUBLE,
                    timestamp       VARCHAR,
                    reasoning       TEXT,
                    confidence      DOUBLE,
                    technical_score DOUBLE,
                    fundamental_score DOUBLE,
                    sentiment_score DOUBLE,
                    outcome_pct     DOUBLE,
                    lesson_learned  TEXT
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS lessons (
                    lesson_id       VARCHAR PRIMARY KEY,
                    ticker          VARCHAR NOT NULL,
                    lesson          TEXT NOT NULL,
                    context         TEXT,
                    outcome_pct     DOUBLE,
                    created_at      VARCHAR,
                    applied_count   INTEGER DEFAULT 0
                )
            """)
            logger.debug("DuckDB initialisert: %s", self.db_path)
        except Exception as e:
            logger.error("DuckDB init feil: %s — bruker JSON-fallback", e)
            self._conn = None

    # ------------------------------------------------------------------
    # Lagre handler
    # ------------------------------------------------------------------

    def record_trade(self, record: TradeRecord) -> None:
        """Lagre en handel i minnet."""
        if self._conn:
            try:
                self._conn.execute("""
                    INSERT OR REPLACE INTO trades VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                """, [
                    record.trade_id, record.ticker, record.action,
                    record.shares, record.price_nok, record.amount_nok,
                    record.fee_nok, record.timestamp, record.reasoning,
                    record.confidence, record.technical_score,
                    record.fundamental_score, record.sentiment_score,
                    record.outcome_pct, record.lesson_learned,
                ])
                return
            except Exception as e:
                logger.warning("DuckDB insert feil: %s", e)

        # JSON-fallback
        self._json_fallback.append({
            "trade_id": record.trade_id,
            "ticker": record.ticker,
            "action": record.action,
            "shares": record.shares,
            "price_nok": record.price_nok,
            "amount_nok": record.amount_nok,
            "fee_nok": record.fee_nok,
            "timestamp": record.timestamp,
            "reasoning": record.reasoning,
            "confidence": record.confidence,
            "technical_score": record.technical_score,
            "fundamental_score": record.fundamental_score,
            "sentiment_score": record.sentiment_score,
            "outcome_pct": record.outcome_pct,
            "lesson_learned": record.lesson_learned,
        })

    def update_trade_outcome(
        self, trade_id: str, outcome_pct: float, lesson: Optional[str] = None
    ) -> None:
        """Oppdater utfall for en handel etter posisjon er lukket."""
        if self._conn:
            try:
                self._conn.execute("""
                    UPDATE trades
                    SET outcome_pct = ?, lesson_learned = ?
                    WHERE trade_id = ?
                """, [outcome_pct, lesson, trade_id])
                return
            except Exception as e:
                logger.warning("DuckDB update feil: %s", e)

        for rec in self._json_fallback:
            if rec["trade_id"] == trade_id:
                rec["outcome_pct"] = outcome_pct
                rec["lesson_learned"] = lesson
                break

    # ------------------------------------------------------------------
    # Lagre erfaringer
    # ------------------------------------------------------------------

    def add_lesson(self, record: LessonRecord) -> None:
        """Lagre en "lesson learned"."""
        if self._conn:
            try:
                self._conn.execute("""
                    INSERT OR REPLACE INTO lessons VALUES (?, ?, ?, ?, ?, ?, ?)
                """, [
                    record.lesson_id, record.ticker, record.lesson,
                    record.context, record.outcome_pct, record.created_at,
                    record.applied_count,
                ])
                return
            except Exception as e:
                logger.warning("DuckDB lesson insert feil: %s", e)

        self._lessons_fallback.append({
            "lesson_id": record.lesson_id,
            "ticker": record.ticker,
            "lesson": record.lesson,
            "context": record.context,
            "outcome_pct": record.outcome_pct,
            "created_at": record.created_at,
        })

    def generate_lessons_from_losses(
        self,
        loss_threshold_pct: float = -10.0,
    ) -> List[str]:
        """
        Hent alle handler med tap over terskelen og generer erfaringstekst.
        Brukes som kontekst til LLM-agenten.
        """
        if self._conn:
            try:
                rows = self._conn.execute("""
                    SELECT ticker, action, reasoning, outcome_pct, lesson_learned,
                           technical_score, fundamental_score, sentiment_score
                    FROM trades
                    WHERE outcome_pct IS NOT NULL
                      AND outcome_pct <= ?
                    ORDER BY outcome_pct ASC
                    LIMIT 20
                """, [loss_threshold_pct]).fetchall()

                return [self._format_lesson_row(r) for r in rows]
            except Exception as e:
                logger.warning("DuckDB lessons query feil: %s", e)

        # JSON-fallback
        losses = [
            r for r in self._json_fallback
            if r.get("outcome_pct") is not None and r["outcome_pct"] <= loss_threshold_pct
        ]
        return [
            self._format_lesson_dict(r)
            for r in sorted(losses, key=lambda x: x["outcome_pct"])[:20]
        ]

    def get_ticker_stats(self, ticker: str) -> dict:
        """Hent statistikk for en spesifikk aksje."""
        if self._conn:
            try:
                row = self._conn.execute("""
                    SELECT
                        COUNT(*) as num_trades,
                        AVG(outcome_pct) as avg_outcome,
                        SUM(CASE WHEN outcome_pct > 0 THEN 1 ELSE 0 END) as num_wins,
                        SUM(CASE WHEN outcome_pct <= 0 THEN 1 ELSE 0 END) as num_losses,
                        MIN(outcome_pct) as worst_trade,
                        MAX(outcome_pct) as best_trade
                    FROM trades
                    WHERE ticker = ? AND outcome_pct IS NOT NULL
                """, [ticker]).fetchone()

                if row and row[0] > 0:
                    num_trades, avg_out, wins, losses, worst, best = row
                    return {
                        "ticker": ticker,
                        "num_trades": num_trades,
                        "avg_outcome_pct": round(avg_out or 0, 2),
                        "win_rate": round((wins or 0) / num_trades, 2),
                        "worst_trade_pct": round(worst or 0, 2),
                        "best_trade_pct": round(best or 0, 2),
                    }
            except Exception as e:
                logger.warning("DuckDB stats feil for %s: %s", ticker, e)

        return {"ticker": ticker, "num_trades": 0}

    def get_recent_lessons(self, limit: int = 10) -> List[str]:
        """Hent de siste lagrede erfaringene."""
        if self._conn:
            try:
                rows = self._conn.execute("""
                    SELECT lesson, ticker, outcome_pct
                    FROM lessons
                    ORDER BY created_at DESC
                    LIMIT ?
                """, [limit]).fetchall()
                return [f"[{r[1]}] {r[0]} (utfall: {r[2]:+.1f}%)" for r in rows]
            except Exception as e:
                logger.warning("DuckDB lessons fetch feil: %s", e)

        return [
            f"[{r['ticker']}] {r['lesson']}"
            for r in self._lessons_fallback[-limit:]
        ]

    def get_all_lessons(self) -> List[str]:
        """Kombiner erfaringer fra tap og lessons-tabellen."""
        loss_lessons = self.generate_lessons_from_losses()
        recent = self.get_recent_lessons(limit=15)
        combined = loss_lessons + recent
        return list(dict.fromkeys(combined))  # Fjern duplikater, behold rekkefølge

    # ------------------------------------------------------------------
    # Portefølje-statistikk
    # ------------------------------------------------------------------

    def overall_stats(self) -> dict:
        """Samlet handelsstatistikk."""
        if self._conn:
            try:
                row = self._conn.execute("""
                    SELECT
                        COUNT(*) as total_trades,
                        SUM(CASE WHEN outcome_pct > 0 THEN 1 ELSE 0 END) as total_wins,
                        AVG(outcome_pct) as avg_return,
                        SUM(fee_nok) as total_fees
                    FROM trades
                    WHERE outcome_pct IS NOT NULL
                """).fetchone()

                if row:
                    total, wins, avg_ret, fees = row
                    return {
                        "total_trades": total or 0,
                        "win_rate": round((wins or 0) / max(total, 1), 2),
                        "avg_return_pct": round(avg_ret or 0, 2),
                        "total_fees_nok": round(fees or 0, 2),
                    }
            except Exception as e:
                logger.warning("DuckDB overall stats feil: %s", e)

        completed = [r for r in self._json_fallback if r.get("outcome_pct") is not None]
        if not completed:
            return {"total_trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "total_fees_nok": 0.0}

        wins = sum(1 for r in completed if r["outcome_pct"] > 0)
        return {
            "total_trades": len(completed),
            "win_rate": round(wins / len(completed), 2),
            "avg_return_pct": round(sum(r["outcome_pct"] for r in completed) / len(completed), 2),
            "total_fees_nok": round(sum(r.get("fee_nok", 0) for r in self._json_fallback), 2),
        }

    # ------------------------------------------------------------------
    # Export / backup
    # ------------------------------------------------------------------

    def export_to_json(self, path: str) -> None:
        """Eksporter hele handelshistorikken til JSON."""
        data = []
        if self._conn:
            try:
                rows = self._conn.execute(
                    "SELECT * FROM trades ORDER BY timestamp DESC"
                ).fetchall()
                cols = [d[0] for d in self._conn.description]
                data = [dict(zip(cols, r)) for r in rows]
            except Exception as e:
                logger.warning("DuckDB export feil: %s", e)

        if not data:
            data = self._json_fallback

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("Handelsshistorikk eksportert til %s (%d handler)", path, len(data))

    # ------------------------------------------------------------------
    # Hjelpefunksjoner
    # ------------------------------------------------------------------

    def _format_lesson_row(self, row: tuple) -> str:
        ticker, action, reasoning, outcome, lesson, tech, fund, sent = row
        parts = [
            f"[{ticker}] {action}: utfall {outcome:+.1f}%",
        ]
        if lesson:
            parts.append(f"Erfaring: {lesson}")
        else:
            parts.append(f"Signaler — Teknisk: {tech:.1f}, Fundamental: {fund:.1f}, Sentiment: {sent:.1f}")
            parts.append(f"Beslutning: {reasoning[:100]}")
        return " | ".join(parts)

    def _format_lesson_dict(self, r: dict) -> str:
        ticker = r.get("ticker", "?")
        action = r.get("action", "?")
        outcome = r.get("outcome_pct", 0)
        lesson = r.get("lesson_learned", "")
        if lesson:
            return f"[{ticker}] {action}: utfall {outcome:+.1f}% — {lesson}"
        return f"[{ticker}] {action}: utfall {outcome:+.1f}%"

    def close(self) -> None:
        """Lukk databaseforbindelsen."""
        if self._conn:
            self._conn.close()
            self._conn = None


def create_memory(db_path: str = "reports/memory.duckdb") -> TradingMemory:
    return TradingMemory(db_path=db_path)
