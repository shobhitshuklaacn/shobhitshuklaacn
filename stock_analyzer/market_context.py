"""Macro/market context: VIX, SPY trend, sector performance, beta."""

import yfinance as yf
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


# Map ticker to sector ETF
SECTOR_ETF_MAP = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLE": "Energy",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
    "XLC": "Communication",
}


@dataclass
class MarketSignal:
    name: str
    value: float
    signal: str
    description: str


@dataclass
class MarketResult:
    signals: list[MarketSignal]
    vix: Optional[float]
    spy_trend: Optional[str]
    beta: Optional[float]
    sector: Optional[str]
    sector_signal: Optional[str]
    overall_signal: str
    description: str


def _trend(prices: pd.Series, short: int = 10, long: int = 30) -> str:
    if len(prices) < long:
        return "neutral"
    sma_short = float(prices.rolling(short).mean().iloc[-1])
    sma_long = float(prices.rolling(long).mean().iloc[-1])
    if sma_short > sma_long * 1.005:
        return "bullish"
    if sma_short < sma_long * 0.995:
        return "bearish"
    return "neutral"


def _beta(stock_returns: pd.Series, market_returns: pd.Series) -> Optional[float]:
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    if len(aligned) < 30:
        return None
    cov = aligned.cov().iloc[0, 1]
    var = aligned.iloc[:, 1].var()
    return float(cov / var) if var > 0 else None


def _guess_sector(ticker: str) -> Optional[str]:
    """Try to determine sector from yfinance info."""
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector") or info.get("industryDisp")
    except Exception:
        return None


def analyze(ticker: str, hist: pd.DataFrame) -> MarketResult:
    signals: list[MarketSignal] = []
    stock_close = hist["Close"].squeeze()
    stock_returns = stock_close.pct_change().dropna()

    # --- VIX ---
    vix_val: Optional[float] = None
    try:
        vix_hist = yf.Ticker("^VIX").history(period="5d")
        if not vix_hist.empty:
            vix_val = float(vix_hist["Close"].iloc[-1])
            if vix_val < 15:
                vix_sig, vix_desc = "bullish", f"VIX {vix_val:.1f} — low fear, risk-on environment"
            elif vix_val < 20:
                vix_sig, vix_desc = "bullish", f"VIX {vix_val:.1f} — calm market"
            elif vix_val < 30:
                vix_sig, vix_desc = "neutral", f"VIX {vix_val:.1f} — moderate uncertainty"
            elif vix_val < 40:
                vix_sig, vix_desc = "bearish", f"VIX {vix_val:.1f} — elevated fear"
            else:
                vix_sig, vix_desc = "bearish", f"VIX {vix_val:.1f} — extreme fear / potential capitulation"
            signals.append(MarketSignal("VIX", vix_val, vix_sig, vix_desc))
    except Exception:
        pass

    # --- SPY Market Trend ---
    spy_trend_str: Optional[str] = None
    try:
        spy_hist = yf.Ticker("SPY").history(period="3mo")
        if not spy_hist.empty:
            spy_close = spy_hist["Close"].squeeze()
            spy_trend_str = _trend(spy_close)
            spy_ret_1m = float(spy_close.pct_change(21).iloc[-1]) * 100
            if spy_trend_str == "bullish":
                spy_sig = "bullish"
                spy_desc = f"SPY in uptrend, 1-month return {spy_ret_1m:+.1f}%"
            elif spy_trend_str == "bearish":
                spy_sig = "bearish"
                spy_desc = f"SPY in downtrend, 1-month return {spy_ret_1m:+.1f}%"
            else:
                spy_sig = "neutral"
                spy_desc = f"SPY sideways, 1-month return {spy_ret_1m:+.1f}%"
            signals.append(MarketSignal("S&P 500 Trend", spy_ret_1m, spy_sig, spy_desc))

            # Beta
            spy_returns = spy_close.pct_change().dropna()
            beta_val = _beta(stock_returns, spy_returns)
            if beta_val is not None:
                beta_desc = f"Beta {beta_val:.2f} vs SPY"
                if beta_val > 1.5:
                    beta_desc += " — high leverage to market moves"
                elif beta_val < 0.5:
                    beta_desc += " — defensive / low correlation"
                signals.append(MarketSignal("Beta", beta_val, "neutral", beta_desc))
    except Exception:
        beta_val = None
        spy_trend_str = None

    # --- Sector ---
    sector_name: Optional[str] = None
    sector_signal: Optional[str] = None
    sector_etf: Optional[str] = None

    sector_name = _guess_sector(ticker)

    # Try to find matching sector ETF
    if sector_name:
        for etf, name in SECTOR_ETF_MAP.items():
            if any(word in sector_name for word in name.split()):
                sector_etf = etf
                break

    if sector_etf:
        try:
            sec_hist = yf.Ticker(sector_etf).history(period="3mo")
            if not sec_hist.empty:
                sec_close = sec_hist["Close"].squeeze()
                sec_trend = _trend(sec_close)
                sec_ret = float(sec_close.pct_change(21).iloc[-1]) * 100
                sector_signal = sec_trend
                if sec_trend == "bullish":
                    s, d = "bullish", f"{sector_name} sector ({sector_etf}) in uptrend, {sec_ret:+.1f}% 1mo"
                elif sec_trend == "bearish":
                    s, d = "bearish", f"{sector_name} sector ({sector_etf}) in downtrend, {sec_ret:+.1f}% 1mo"
                else:
                    s, d = "neutral", f"{sector_name} sector ({sector_etf}) sideways, {sec_ret:+.1f}% 1mo"
                signals.append(MarketSignal("Sector Trend", sec_ret, s, d))
        except Exception:
            pass

    # Aggregate
    bull = sum(1 for s in signals if s.signal == "bullish")
    bear = sum(1 for s in signals if s.signal == "bearish")
    if bull > bear:
        overall, desc = "bullish", f"Macro tailwinds: {bull} bullish market signals"
    elif bear > bull:
        overall, desc = "bearish", f"Macro headwinds: {bear} bearish market signals"
    else:
        overall, desc = "neutral", "Neutral macro environment"

    return MarketResult(
        signals=signals,
        vix=vix_val,
        spy_trend=spy_trend_str,
        beta=beta_val if "beta_val" in dir() else None,
        sector=sector_name,
        sector_signal=sector_signal,
        overall_signal=overall,
        description=desc,
    )
