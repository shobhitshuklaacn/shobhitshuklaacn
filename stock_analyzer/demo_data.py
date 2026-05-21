"""Synthetic demo data for offline / CI testing."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def _gbm(s0: float, mu: float, sigma: float, n: int, seed: int = 42) -> np.ndarray:
    """Geometric Brownian Motion price series."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    returns = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), n)
    prices = s0 * np.exp(np.cumsum(returns))
    return np.concatenate([[s0], prices[:-1]])


def synthetic_history(ticker: str, days: int = 252) -> pd.DataFrame:
    """Return a realistic synthetic OHLCV DataFrame."""
    presets = {
        "DEMO":  (150.0,  0.12, 0.22, 42),
        "BULL":  (200.0,  0.35, 0.25, 7),
        "BEAR":  (300.0, -0.20, 0.30, 13),
        "FLAT":  (100.0,  0.01, 0.15, 99),
    }
    s0, mu, sigma, seed = presets.get(ticker.upper(), (150.0, 0.10, 0.20, hash(ticker) % 9999))

    rng = np.random.default_rng(seed + 1)
    close = _gbm(s0, mu, sigma, days, seed)
    high  = close * (1 + rng.uniform(0.001, 0.025, days))
    low   = close * (1 - rng.uniform(0.001, 0.025, days))
    open_ = close * (1 + rng.uniform(-0.01, 0.01, days))
    volume = rng.integers(5_000_000, 50_000_000, days).astype(float)

    dates = [datetime(2024, 1, 2) + timedelta(days=i) for i in range(days)]
    df = pd.DataFrame({
        "Open":   open_,
        "High":   high,
        "Low":    low,
        "Close":  close,
        "Volume": volume,
    }, index=pd.DatetimeIndex(dates))
    return df


DEMO_HEADLINES = [
    ("Apple announces record quarterly earnings", "Reuters",      "2024-12-01",  0.72),
    ("Supply chain concerns weigh on tech sector", "Bloomberg",   "2024-11-30", -0.41),
    ("Fed signals potential rate cuts in 2025",    "CNBC",        "2024-11-29",  0.55),
    ("Analysts raise price target citing AI growth","Barron's",   "2024-11-28",  0.68),
    ("Regulatory scrutiny increases for big tech",  "WSJ",        "2024-11-27", -0.33),
    ("Strong consumer demand drives revenue beat",  "MarketWatch","2024-11-26",  0.61),
    ("Competition intensifies in smartphone market","FT",         "2024-11-25", -0.28),
    ("New product lineup exceeds expectations",     "TechCrunch", "2024-11-24",  0.74),
    ("Global slowdown fears hit equity markets",    "Reuters",    "2024-11-23", -0.52),
    ("Institutional investors increase holdings",   "Bloomberg",  "2024-11-22",  0.45),
]


def synthetic_news():
    """Return mock NewsItem-like dicts."""
    from .sentiment import NewsItem
    items = []
    for title, publisher, date, score in DEMO_HEADLINES:
        label = "positive" if score > 0.05 else "negative" if score < -0.05 else "neutral"
        items.append(NewsItem(title=title, publisher=publisher, published=date, score=score, label=label))
    return items
