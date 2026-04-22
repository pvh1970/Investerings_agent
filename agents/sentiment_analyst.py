"""
Sentiment-analytiker: analyserer nyheter og sosiale medier for norske aksjer.
Kilder: E24.no, Dagens Næringsliv (scraping), Reddit (PRAW).
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Prøver å importere PRAW for Reddit
try:
    import praw
    PRAW_AVAILABLE = True
except ImportError:
    PRAW_AVAILABLE = False
    logger.info("praw ikke installert. Reddit-sentiment deaktivert.")

# Sentimentord (norsk og engelsk)
BULLISH_WORDS = [
    "øker", "vekst", "rekord", "stiger", "oppgang", "kjøper", "investerer",
    "overgår", "beat", "strong buy", "oppjusterer", "positiv", "gevinst",
    "rally", "breakout", "bullish", "løfter", "satsing", "kontrakt",
    "ordreinngang", "utbytte", "dividende", "tilbakekjøp",
]
BEARISH_WORDS = [
    "faller", "nedgang", "tap", "nedskriver", "kutter", "sell", "bearish",
    "svakere", "skuffer", "miss", "nedjusterer", "advarsel", "risiko",
    "konkurs", "gjeld", "underskudd", "permittering", "nedbemanning",
    "krise", "bekymring", "usikkerhet", "straffes",
]


@dataclass
class NewsItem:
    headline: str
    source: str
    url: str
    ticker_mentions: List[str]
    sentiment_score: float   # -1.0 (neg) til +1.0 (pos)
    keywords: List[str]


@dataclass
class SentimentSignal:
    ticker: str
    signal: str              # "POSITIVE" | "NEGATIVE" | "NEUTRAL"
    score: float             # -1.0 til +1.0
    num_articles: int = 0
    num_reddit_posts: int = 0
    headlines: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


class SentimentAnalyst:
    """
    Henter og analyserer sentimentdata for norske aksjer.
    """

    def __init__(
        self,
        reddit_client_id: Optional[str] = None,
        reddit_client_secret: Optional[str] = None,
        reddit_user_agent: str = "InvesteringsAgent/1.0",
        subreddits: Optional[List[str]] = None,
        request_delay: float = 1.0,
    ):
        self.reddit_client_id = reddit_client_id or os.getenv("REDDIT_CLIENT_ID")
        self.reddit_client_secret = reddit_client_secret or os.getenv("REDDIT_CLIENT_SECRET")
        self.reddit_user_agent = reddit_user_agent
        self.subreddits = subreddits or ["norge", "personalfinancenorway", "investing"]
        self.request_delay = request_delay
        self._reddit: Optional[object] = None

    def _get_reddit(self) -> Optional[object]:
        """Initialiser Reddit-klient (lazy)."""
        if not PRAW_AVAILABLE:
            return None
        if self._reddit is None:
            if self.reddit_client_id and self.reddit_client_secret:
                try:
                    self._reddit = praw.Reddit(
                        client_id=self.reddit_client_id,
                        client_secret=self.reddit_client_secret,
                        user_agent=self.reddit_user_agent,
                    )
                except Exception as e:
                    logger.warning("Reddit-tilkobling feilet: %s", e)
        return self._reddit

    # ------------------------------------------------------------------
    # E24 nyheter
    # ------------------------------------------------------------------

    def fetch_e24_headlines(self, ticker: str, max_results: int = 10) -> List[NewsItem]:
        """Hent nyheter fra E24 Børs for en gitt aksje."""
        company = ticker.split(".")[0].upper()
        url = f"https://e24.no/bors/article-search?q={company}&limit={max_results}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; InvesteringsAgent/1.0)"}

        items = []
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code != 200:
                return items

            soup = BeautifulSoup(resp.text, "lxml")
            articles = soup.find_all("article", limit=max_results)

            for art in articles:
                headline_el = art.find(["h2", "h3", "h4"])
                if not headline_el:
                    continue
                headline = headline_el.get_text(strip=True)
                link_el = art.find("a", href=True)
                link = link_el["href"] if link_el else ""
                if link and not link.startswith("http"):
                    link = "https://e24.no" + link

                score, keywords = self._score_text(headline)
                items.append(NewsItem(
                    headline=headline,
                    source="E24",
                    url=link,
                    ticker_mentions=[ticker],
                    sentiment_score=score,
                    keywords=keywords,
                ))
        except Exception as e:
            logger.warning("E24-scraping feilet for %s: %s", ticker, e)

        return items

    def fetch_dn_headlines(self, ticker: str, max_results: int = 5) -> List[NewsItem]:
        """Hent nyheter fra DN.no for en gitt aksje."""
        company = ticker.split(".")[0].lower()
        url = f"https://www.dn.no/sok?q={company}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; InvesteringsAgent/1.0)"}

        items = []
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code != 200:
                return items

            soup = BeautifulSoup(resp.text, "lxml")
            for el in soup.find_all(["h2", "h3"], limit=max_results):
                text = el.get_text(strip=True)
                if len(text) < 20:
                    continue
                score, keywords = self._score_text(text)
                items.append(NewsItem(
                    headline=text,
                    source="DN",
                    url=url,
                    ticker_mentions=[ticker],
                    sentiment_score=score,
                    keywords=keywords,
                ))
        except Exception as e:
            logger.warning("DN-scraping feilet for %s: %s", ticker, e)

        return items

    # ------------------------------------------------------------------
    # Reddit
    # ------------------------------------------------------------------

    def fetch_reddit_sentiment(
        self, ticker: str, post_limit: int = 25
    ) -> Tuple[float, int, List[str]]:
        """
        Hent Reddit-sentiment for en aksje.
        Returner (gjennomsnittsscore, antall_posts, nøkkelord).
        """
        reddit = self._get_reddit()
        if not reddit:
            return 0.0, 0, []

        company = ticker.split(".")[0].upper()
        scores = []
        keywords_found = []

        for sub_name in self.subreddits:
            try:
                sub = reddit.subreddit(sub_name)
                for post in sub.search(company, limit=post_limit, sort="new"):
                    text = f"{post.title} {post.selftext}"
                    score, kw = self._score_text(text)
                    scores.append(score)
                    keywords_found.extend(kw)
                    time.sleep(0.1)
            except Exception as e:
                logger.debug("Reddit-søk feilet (%s, %s): %s", sub_name, ticker, e)

        if not scores:
            return 0.0, 0, []

        avg_score = sum(scores) / len(scores)
        unique_kw = list(set(keywords_found))[:10]
        return avg_score, len(scores), unique_kw

    # ------------------------------------------------------------------
    # Sentiment-scoring
    # ------------------------------------------------------------------

    def _score_text(self, text: str) -> Tuple[float, List[str]]:
        """
        Enkel regelbasert sentimentscoring.
        Returner (score -1 til +1, matchede_nøkkelord).
        """
        text_lower = text.lower()
        bull_hits = [w for w in BULLISH_WORDS if w in text_lower]
        bear_hits = [w for w in BEARISH_WORDS if w in text_lower]

        bull_count = len(bull_hits)
        bear_count = len(bear_hits)
        total = bull_count + bear_count

        if total == 0:
            return 0.0, []

        score = (bull_count - bear_count) / total
        keywords = bull_hits + bear_hits
        return round(score, 2), keywords

    # ------------------------------------------------------------------
    # Samlet analyse
    # ------------------------------------------------------------------

    def analyze(self, ticker: str) -> SentimentSignal:
        """
        Komplett sentimentanalyse for en aksje.
        Kombinerer nyheter og Reddit.
        """
        all_news: List[NewsItem] = []
        all_news.extend(self.fetch_e24_headlines(ticker))
        time.sleep(self.request_delay)
        all_news.extend(self.fetch_dn_headlines(ticker))

        reddit_score, reddit_count, reddit_kw = self.fetch_reddit_sentiment(ticker)

        # Vektet snitt
        news_scores = [n.sentiment_score for n in all_news]
        all_headlines = [n.headline for n in all_news[:5]]  # Top 5
        all_keywords: List[str] = []
        for n in all_news:
            all_keywords.extend(n.keywords)

        combined_score = 0.0
        if news_scores or reddit_count > 0:
            weights = [1.0] * len(news_scores)
            if reddit_count > 0:
                weights.append(min(1.0, reddit_count / 10))
                scores_weighted = news_scores + [reddit_score]
            else:
                scores_weighted = news_scores

            if scores_weighted and sum(weights) > 0:
                combined_score = sum(
                    s * w for s, w in zip(scores_weighted, weights)
                ) / sum(weights)

        reasons = []
        if all_news:
            reasons.append(f"Fant {len(all_news)} nyhetsartikler")
        if reddit_count > 0:
            reasons.append(f"Reddit: {reddit_count} innlegg, snitt-sentiment {reddit_score:+.2f}")

        # Kategoriser signal
        if combined_score >= 0.3:
            signal = "POSITIVE"
        elif combined_score <= -0.3:
            signal = "NEGATIVE"
        else:
            signal = "NEUTRAL"

        return SentimentSignal(
            ticker=ticker,
            signal=signal,
            score=round(combined_score, 3),
            num_articles=len(all_news),
            num_reddit_posts=reddit_count,
            headlines=all_headlines,
            keywords=list(set(all_keywords + reddit_kw))[:15],
            reasons=reasons,
        )

    def analyze_batch(
        self, tickers: List[str]
    ) -> Dict[str, SentimentSignal]:
        results = {}
        for ticker in tickers:
            try:
                results[ticker] = self.analyze(ticker)
                time.sleep(self.request_delay)
            except Exception as e:
                logger.error("Sentiment feil for %s: %s", ticker, e)
                results[ticker] = SentimentSignal(
                    ticker=ticker,
                    signal="NEUTRAL",
                    score=0.0,
                    reasons=[f"Feil: {str(e)[:50]}"],
                )
        return results

    def to_dict(self, signal: SentimentSignal) -> dict:
        return {
            "ticker": signal.ticker,
            "signal": signal.signal,
            "score": signal.score,
            "num_articles": signal.num_articles,
            "num_reddit_posts": signal.num_reddit_posts,
            "top_headlines": signal.headlines[:3],
            "keywords": signal.keywords[:10],
            "reasons": signal.reasons,
        }
