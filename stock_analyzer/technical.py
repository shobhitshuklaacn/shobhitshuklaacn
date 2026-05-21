"""Technical analysis indicators and signals."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class TechnicalSignal:
    name: str
    value: float
    signal: str          # "bullish", "bearish", "neutral"
    weight: float
    description: str


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series):
    fast = _ema(close, 12)
    slow = _ema(close, 26)
    macd_line = fast - slow
    signal_line = _ema(macd_line, 9)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    return upper, sma, lower


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3):
    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _support_resistance(close: pd.Series, window: int = 20):
    """Identify key support and resistance levels using local extrema."""
    highs = close[(close.shift(1) < close) & (close.shift(-1) < close)]
    lows = close[(close.shift(1) > close) & (close.shift(-1) > close)]
    recent_highs = highs.tail(window)
    recent_lows = lows.tail(window)
    resistance = recent_highs.mean() if len(recent_highs) > 0 else close.iloc[-1] * 1.05
    support = recent_lows.mean() if len(recent_lows) > 0 else close.iloc[-1] * 0.95
    return float(support), float(resistance)


def analyze(hist: pd.DataFrame) -> list[TechnicalSignal]:
    """Run all technical indicators and return a list of signals."""
    close = hist["Close"].squeeze()
    high = hist["High"].squeeze()
    low = hist["Low"].squeeze()
    volume = hist["Volume"].squeeze()

    signals: list[TechnicalSignal] = []
    current_price = float(close.iloc[-1])

    # --- RSI ---
    rsi_series = _rsi(close)
    rsi_val = float(rsi_series.iloc[-1])
    if rsi_val < 30:
        rsi_sig, rsi_desc = "bullish", f"Oversold ({rsi_val:.1f})"
    elif rsi_val > 70:
        rsi_sig, rsi_desc = "bearish", f"Overbought ({rsi_val:.1f})"
    elif rsi_val < 45:
        rsi_sig, rsi_desc = "bearish", f"Weakening ({rsi_val:.1f})"
    elif rsi_val > 55:
        rsi_sig, rsi_desc = "bullish", f"Strengthening ({rsi_val:.1f})"
    else:
        rsi_sig, rsi_desc = "neutral", f"Neutral ({rsi_val:.1f})"
    signals.append(TechnicalSignal("RSI (14)", rsi_val, rsi_sig, 1.5, rsi_desc))

    # --- MACD ---
    macd_line, signal_line, histogram = _macd(close)
    macd_val = float(macd_line.iloc[-1])
    sig_val = float(signal_line.iloc[-1])
    hist_val = float(histogram.iloc[-1])
    prev_hist = float(histogram.iloc[-2]) if len(histogram) > 1 else hist_val
    if macd_val > sig_val and hist_val > 0:
        if hist_val > prev_hist:
            macd_sig, macd_desc = "bullish", "Above signal, momentum increasing"
        else:
            macd_sig, macd_desc = "bullish", "Above signal, momentum slowing"
    elif macd_val < sig_val and hist_val < 0:
        if hist_val < prev_hist:
            macd_sig, macd_desc = "bearish", "Below signal, momentum increasing"
        else:
            macd_sig, macd_desc = "bearish", "Below signal, momentum slowing"
    else:
        macd_sig, macd_desc = "neutral", "Near crossover"
    signals.append(TechnicalSignal("MACD", macd_val, macd_sig, 1.5, macd_desc))

    # --- Bollinger Bands ---
    bb_upper, bb_mid, bb_lower = _bollinger_bands(close)
    bb_upper_val = float(bb_upper.iloc[-1])
    bb_lower_val = float(bb_lower.iloc[-1])
    bb_width = (bb_upper_val - bb_lower_val) / float(bb_mid.iloc[-1])
    if current_price < bb_lower_val:
        bb_sig, bb_desc = "bullish", f"Below lower band (${bb_lower_val:.2f}), potential reversal"
    elif current_price > bb_upper_val:
        bb_sig, bb_desc = "bearish", f"Above upper band (${bb_upper_val:.2f}), potential pullback"
    else:
        pct = (current_price - bb_lower_val) / (bb_upper_val - bb_lower_val)
        bb_sig = "bullish" if pct > 0.5 else "bearish"
        bb_desc = f"Inside bands, {pct * 100:.0f}% from lower"
    signals.append(TechnicalSignal("Bollinger Bands", bb_width, bb_sig, 1.0, bb_desc))

    # --- Moving Averages ---
    sma_20 = float(close.rolling(20).mean().iloc[-1])
    sma_50 = float(close.rolling(50).mean().iloc[-1])
    sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    if current_price > sma_50:
        sma50_sig = "bullish"
        sma50_desc = f"Price above 50-SMA (${sma_50:.2f})"
    else:
        sma50_sig = "bearish"
        sma50_desc = f"Price below 50-SMA (${sma_50:.2f})"
    signals.append(TechnicalSignal("SMA 50", sma_50, sma50_sig, 1.2, sma50_desc))

    if sma_200 is not None:
        if current_price > sma_200:
            sma200_sig = "bullish"
            sma200_desc = f"Price above 200-SMA (${sma_200:.2f}) — long-term uptrend"
        else:
            sma200_sig = "bearish"
            sma200_desc = f"Price below 200-SMA (${sma_200:.2f}) — long-term downtrend"
        signals.append(TechnicalSignal("SMA 200", sma_200, sma200_sig, 1.5, sma200_desc))

    # Golden/Death Cross
    if sma_200 is not None:
        if sma_50 > sma_200:
            gc_sig = "bullish"
            gc_desc = f"Golden cross: 50-SMA above 200-SMA"
        else:
            gc_sig = "bearish"
            gc_desc = f"Death cross: 50-SMA below 200-SMA"
        signals.append(TechnicalSignal("MA Cross", sma_50 - sma_200, gc_sig, 1.0, gc_desc))

    # --- Stochastic ---
    k, d = _stochastic(high, low, close)
    k_val = float(k.iloc[-1])
    d_val = float(d.iloc[-1])
    if k_val < 20 and d_val < 20:
        stoch_sig, stoch_desc = "bullish", f"Oversold zone K={k_val:.1f}, D={d_val:.1f}"
    elif k_val > 80 and d_val > 80:
        stoch_sig, stoch_desc = "bearish", f"Overbought zone K={k_val:.1f}, D={d_val:.1f}"
    elif k_val > d_val:
        stoch_sig, stoch_desc = "bullish", f"K crossing above D: {k_val:.1f} > {d_val:.1f}"
    else:
        stoch_sig, stoch_desc = "bearish", f"K below D: {k_val:.1f} < {d_val:.1f}"
    signals.append(TechnicalSignal("Stochastic", k_val, stoch_sig, 1.0, stoch_desc))

    # --- Volume Trend ---
    avg_vol = float(volume.rolling(20).mean().iloc[-1])
    recent_vol = float(volume.iloc[-1])
    vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0
    price_change = float(close.pct_change().iloc[-1])
    if price_change > 0 and vol_ratio > 1.2:
        vol_sig, vol_desc = "bullish", f"Price up on high volume ({vol_ratio:.1f}x avg)"
    elif price_change < 0 and vol_ratio > 1.2:
        vol_sig, vol_desc = "bearish", f"Price down on high volume ({vol_ratio:.1f}x avg)"
    elif price_change > 0 and vol_ratio < 0.8:
        vol_sig, vol_desc = "neutral", f"Price up on low volume ({vol_ratio:.1f}x avg)"
    else:
        vol_sig, vol_desc = "neutral", f"Normal volume ({vol_ratio:.1f}x avg)"
    signals.append(TechnicalSignal("Volume", vol_ratio, vol_sig, 0.8, vol_desc))

    # --- ATR / Volatility context ---
    atr_val = float(_atr(high, low, close).iloc[-1])
    atr_pct = atr_val / current_price * 100
    signals.append(TechnicalSignal(
        "ATR %", atr_pct, "neutral", 0.0,
        f"Daily range ±{atr_pct:.1f}% (${atr_val:.2f})"
    ))

    # --- Price trend (5-day momentum) ---
    momentum_5 = float(close.pct_change(5).iloc[-1]) * 100
    if momentum_5 > 3:
        mom_sig, mom_desc = "bullish", f"+{momentum_5:.1f}% over 5 days"
    elif momentum_5 < -3:
        mom_sig, mom_desc = "bearish", f"{momentum_5:.1f}% over 5 days"
    else:
        mom_sig, mom_desc = "neutral", f"{momentum_5:.1f}% over 5 days"
    signals.append(TechnicalSignal("5-Day Momentum", momentum_5, mom_sig, 0.8, mom_desc))

    support, resistance = _support_resistance(close)
    signals.append(TechnicalSignal(
        "Support/Resistance", current_price, "neutral", 0.0,
        f"Support ${support:.2f} | Resistance ${resistance:.2f}"
    ))

    return signals


def score(signals: list[TechnicalSignal]) -> tuple[float, float]:
    """Return (weighted_score, total_weight). Score in [-1, +1]."""
    total_w = 0.0
    weighted = 0.0
    for s in signals:
        if s.weight == 0 or s.signal == "neutral":
            continue
        total_w += s.weight
        if s.signal == "bullish":
            weighted += s.weight
        else:
            weighted -= s.weight
    if total_w == 0:
        return 0.0, 0.0
    return weighted / total_w, total_w
