"""Options chain analysis: put/call ratio, implied volatility, max pain."""

import numpy as np
import yfinance as yf
from dataclasses import dataclass
from typing import Optional


@dataclass
class OptionsSignal:
    name: str
    value: float
    signal: str
    description: str


@dataclass
class OptionsResult:
    signals: list[OptionsSignal]
    put_call_ratio: Optional[float]
    iv_percentile: Optional[float]
    max_pain: Optional[float]
    current_price: float
    nearest_expiry: str
    overall_signal: str
    description: str


def _put_call_ratio(calls_oi: float, puts_oi: float) -> Optional[float]:
    if calls_oi <= 0:
        return None
    return puts_oi / calls_oi


def _max_pain(calls_df, puts_df, strikes) -> Optional[float]:
    """
    Max pain: strike where total options dollar loss to holders is maximized
    (i.e., where the market maker profit is maximized).
    """
    if calls_df is None or puts_df is None or len(strikes) == 0:
        return None
    pain = {}
    for strike in strikes:
        call_pain = sum(
            max(strike - s, 0) * oi
            for s, oi in zip(calls_df["strike"], calls_df["openInterest"])
        )
        put_pain = sum(
            max(s - strike, 0) * oi
            for s, oi in zip(puts_df["strike"], puts_df["openInterest"])
        )
        pain[strike] = call_pain + put_pain
    if not pain:
        return None
    return float(min(pain, key=pain.get))


def analyze(ticker: str, current_price: float) -> OptionsResult:
    tk = yf.Ticker(ticker)
    signals: list[OptionsSignal] = []

    try:
        expirations = tk.options
    except Exception:
        expirations = []

    if not expirations:
        return OptionsResult(
            signals=[],
            put_call_ratio=None,
            iv_percentile=None,
            max_pain=None,
            current_price=current_price,
            nearest_expiry="N/A",
            overall_signal="neutral",
            description="Options data not available",
        )

    nearest_expiry = expirations[0]

    try:
        chain = tk.option_chain(nearest_expiry)
        calls = chain.calls
        puts = chain.puts
    except Exception:
        return OptionsResult(
            signals=[],
            put_call_ratio=None,
            iv_percentile=None,
            max_pain=None,
            current_price=current_price,
            nearest_expiry=nearest_expiry,
            overall_signal="neutral",
            description="Could not load options chain",
        )

    # Put/Call Ratio by open interest
    total_call_oi = calls["openInterest"].sum() if "openInterest" in calls.columns else 0
    total_put_oi = puts["openInterest"].sum() if "openInterest" in puts.columns else 0
    pcr = _put_call_ratio(float(total_call_oi), float(total_put_oi))

    if pcr is not None:
        if pcr < 0.7:
            pcr_sig, pcr_desc = "bullish", f"Put/Call OI ratio {pcr:.2f} — excessive bullishness (contrarian bearish signal)"
        elif pcr < 1.0:
            pcr_sig, pcr_desc = "bullish", f"Put/Call OI ratio {pcr:.2f} — moderate call dominance"
        elif pcr > 1.5:
            pcr_sig, pcr_desc = "bullish", f"Put/Call OI ratio {pcr:.2f} — heavy put buying (contrarian bullish)"
        elif pcr > 1.0:
            pcr_sig, pcr_desc = "bearish", f"Put/Call OI ratio {pcr:.2f} — put dominance"
        else:
            pcr_sig, pcr_desc = "neutral", f"Put/Call OI ratio {pcr:.2f} — balanced"
        signals.append(OptionsSignal("Put/Call Ratio", pcr, pcr_sig, pcr_desc))

    # Implied Volatility (ATM options)
    iv_vals = []
    for df in [calls, puts]:
        if "impliedVolatility" in df.columns:
            atm = df.iloc[(df["strike"] - current_price).abs().argsort()[:3]]
            iv_vals.extend(atm["impliedVolatility"].dropna().tolist())

    iv_percentile = None
    if iv_vals:
        avg_iv = float(np.mean(iv_vals)) * 100
        # Rough IV percentile heuristic: compare against 30-day historical range
        # Without a full IV history, we categorize by absolute level
        iv_percentile = avg_iv
        if avg_iv > 60:
            iv_sig, iv_desc = "bearish", f"ATM IV {avg_iv:.1f}% — very high, expect large moves / fear"
        elif avg_iv > 35:
            iv_sig, iv_desc = "neutral", f"ATM IV {avg_iv:.1f}% — elevated volatility"
        elif avg_iv > 20:
            iv_sig, iv_desc = "neutral", f"ATM IV {avg_iv:.1f}% — moderate volatility"
        else:
            iv_sig, iv_desc = "bullish", f"ATM IV {avg_iv:.1f}% — low volatility, calm market"
        signals.append(OptionsSignal("Implied Volatility", avg_iv, iv_sig, iv_desc))

    # Max Pain
    if "strike" in calls.columns and "openInterest" in calls.columns:
        all_strikes = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
        max_pain_price = _max_pain(calls, puts, all_strikes)
    else:
        max_pain_price = None

    if max_pain_price is not None:
        diff_pct = (current_price - max_pain_price) / max_pain_price * 100
        if diff_pct > 5:
            mp_sig = "bearish"
            mp_desc = f"Max pain ${max_pain_price:.2f} — price {diff_pct:.1f}% above, gravity pull down"
        elif diff_pct < -5:
            mp_sig = "bullish"
            mp_desc = f"Max pain ${max_pain_price:.2f} — price {abs(diff_pct):.1f}% below, gravity pull up"
        else:
            mp_sig = "neutral"
            mp_desc = f"Max pain ${max_pain_price:.2f} — price near max pain"
        signals.append(OptionsSignal("Max Pain", max_pain_price, mp_sig, mp_desc))

    # Call vs Put volume
    call_vol = float(calls["volume"].sum()) if "volume" in calls.columns else 0
    put_vol = float(puts["volume"].sum()) if "volume" in puts.columns else 0
    if call_vol + put_vol > 0:
        vol_pcr = put_vol / call_vol if call_vol > 0 else 99
        if vol_pcr < 0.8:
            vol_sig, vol_desc = "bullish", f"Call volume dominance (P/C vol: {vol_pcr:.2f})"
        elif vol_pcr > 1.2:
            vol_sig, vol_desc = "bearish", f"Put volume dominance (P/C vol: {vol_pcr:.2f})"
        else:
            vol_sig, vol_desc = "neutral", f"Balanced volume (P/C vol: {vol_pcr:.2f})"
        signals.append(OptionsSignal("Options Volume", vol_pcr, vol_sig, vol_desc))

    # Aggregate
    bull = sum(1 for s in signals if s.signal == "bullish")
    bear = sum(1 for s in signals if s.signal == "bearish")
    if bull > bear:
        overall = "bullish"
        desc = f"{bull} bullish vs {bear} bearish options signals"
    elif bear > bull:
        overall = "bearish"
        desc = f"{bear} bearish vs {bull} bullish options signals"
    else:
        overall = "neutral"
        desc = "Mixed options signals"

    return OptionsResult(
        signals=signals,
        put_call_ratio=pcr,
        iv_percentile=iv_percentile,
        max_pain=max_pain_price,
        current_price=current_price,
        nearest_expiry=nearest_expiry,
        overall_signal=overall,
        description=desc,
    )
