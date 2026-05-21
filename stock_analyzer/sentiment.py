"""News fetching and sentiment analysis using VADER."""

import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dataclasses import dataclass
from datetime import datetime


@dataclass
class NewsItem:
    title: str
    publisher: str
    published: str
    score: float    # compound VADER score in [-1, +1]
    label: str      # "positive", "negative", "neutral"


@dataclass
class SentimentResult:
    items: list[NewsItem]
    avg_score: float
    positive_count: int
    negative_count: int
    neutral_count: int
    signal: str          # "bullish", "bearish", "neutral"
    description: str


def _label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def analyze(ticker: str) -> SentimentResult:
    analyzer = SentimentIntensityAnalyzer()
    ticker_obj = yf.Ticker(ticker)

    raw_news = []
    try:
        raw_news = ticker_obj.news or []
    except Exception:
        pass

    items: list[NewsItem] = []
    for article in raw_news[:20]:
        title = ""
        publisher = ""
        published = ""

        if isinstance(article, dict):
            content = article.get("content", {})
            if isinstance(content, dict):
                title = content.get("title", "") or article.get("title", "")
                publisher = (
                    content.get("provider", {}).get("displayName", "")
                    if isinstance(content.get("provider"), dict)
                    else article.get("publisher", "")
                )
                pub_date = content.get("pubDate", "") or article.get("providerPublishTime", "")
                if pub_date:
                    try:
                        if isinstance(pub_date, int):
                            published = datetime.fromtimestamp(pub_date).strftime("%Y-%m-%d")
                        else:
                            published = str(pub_date)[:10]
                    except Exception:
                        published = str(pub_date)[:10]
            else:
                title = article.get("title", "")
                publisher = article.get("publisher", "")
                ts = article.get("providerPublishTime", 0)
                if ts:
                    try:
                        published = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                    except Exception:
                        pass

        if not title:
            continue

        scores = analyzer.polarity_scores(title)
        compound = scores["compound"]
        items.append(NewsItem(
            title=title,
            publisher=publisher,
            published=published,
            score=compound,
            label=_label(compound),
        ))

    if not items:
        return SentimentResult(
            items=[],
            avg_score=0.0,
            positive_count=0,
            negative_count=0,
            neutral_count=0,
            signal="neutral",
            description="No recent news available",
        )

    avg_score = sum(i.score for i in items) / len(items)
    pos = sum(1 for i in items if i.label == "positive")
    neg = sum(1 for i in items if i.label == "negative")
    neu = sum(1 for i in items if i.label == "neutral")

    if avg_score >= 0.10:
        signal = "bullish"
        description = f"Positive sentiment (avg score: {avg_score:+.3f}, {pos}/{len(items)} positive headlines)"
    elif avg_score <= -0.10:
        signal = "bearish"
        description = f"Negative sentiment (avg score: {avg_score:+.3f}, {neg}/{len(items)} negative headlines)"
    else:
        signal = "neutral"
        description = f"Mixed/neutral sentiment (avg score: {avg_score:+.3f})"

    return SentimentResult(
        items=items,
        avg_score=avg_score,
        positive_count=pos,
        negative_count=neg,
        neutral_count=neu,
        signal=signal,
        description=description,
    )
