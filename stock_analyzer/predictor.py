"""Aggregate all signals into a final directional prediction."""

from dataclasses import dataclass
from typing import Optional

from . import technical, sentiment, options_chain, market_context


@dataclass
class PredictionResult:
    ticker: str
    current_price: float
    direction: str            # "BULLISH", "BEARISH", "NEUTRAL"
    confidence: float         # 0–100
    price_target_low: float
    price_target_high: float
    technical_score: float    # -1 to +1
    sentiment_score: float
    options_score: float
    market_score: float
    composite_score: float    # -1 to +1
    technical_signals: list
    sentiment_result: object
    options_result: object
    market_result: object
    summary: str


# Category weights (must sum to 1.0)
WEIGHTS = {
    "technical": 0.40,
    "sentiment": 0.20,
    "options":   0.20,
    "market":    0.20,
}


def _signal_to_score(signal: str) -> float:
    return {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0}.get(signal, 0.0)


def _price_targets(current_price: float, atr_pct: float, direction: str, confidence: float) -> tuple[float, float]:
    """Estimate 2-week price target range using ATR and confidence."""
    move_pct = atr_pct * 5 * (confidence / 100)
    if direction == "BULLISH":
        low = current_price * (1 - atr_pct / 100)
        high = current_price * (1 + move_pct / 100)
    elif direction == "BEARISH":
        low = current_price * (1 - move_pct / 100)
        high = current_price * (1 + atr_pct / 100)
    else:
        low = current_price * (1 - atr_pct / 100)
        high = current_price * (1 + atr_pct / 100)
    return round(low, 2), round(high, 2)


def predict(ticker: str, hist) -> PredictionResult:
    current_price = float(hist["Close"].squeeze().iloc[-1])

    # --- Technical ---
    tech_signals = technical.analyze(hist)
    tech_score, _ = technical.score(tech_signals)

    # --- Sentiment ---
    sent_result = sentiment.analyze(ticker)
    sent_score = _signal_to_score(sent_result.signal)

    # --- Options ---
    opts_result = options_chain.analyze(ticker, current_price)
    opts_score = _signal_to_score(opts_result.overall_signal)

    # --- Market Context ---
    mkt_result = market_context.analyze(ticker, hist)
    mkt_score = _signal_to_score(mkt_result.overall_signal)

    # --- Composite ---
    composite = (
        WEIGHTS["technical"] * tech_score +
        WEIGHTS["sentiment"] * sent_score +
        WEIGHTS["options"]   * opts_score +
        WEIGHTS["market"]    * mkt_score
    )

    # Confidence: how far composite is from 0, scaled to 0-100
    confidence = min(abs(composite) * 100, 100)

    if composite > 0.10:
        direction = "BULLISH"
    elif composite < -0.10:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL"

    # ATR % for price targets
    atr_signal = next((s for s in tech_signals if s.name == "ATR %"), None)
    atr_pct = atr_signal.value if atr_signal else 2.0

    low_target, high_target = _price_targets(current_price, atr_pct, direction, confidence)

    # Summary
    factors = []
    if abs(tech_score) > 0.2:
        factors.append(f"technicals {'bullish' if tech_score > 0 else 'bearish'} ({tech_score:+.2f})")
    if sent_score != 0:
        factors.append(f"news sentiment {'bullish' if sent_score > 0 else 'bearish'}")
    if opts_score != 0:
        factors.append(f"options {'bullish' if opts_score > 0 else 'bearish'}")
    if mkt_score != 0:
        factors.append(f"market {'bullish' if mkt_score > 0 else 'bearish'}")
    summary = f"{direction} ({confidence:.0f}% confidence) — " + (", ".join(factors) if factors else "no strong signals")

    return PredictionResult(
        ticker=ticker.upper(),
        current_price=current_price,
        direction=direction,
        confidence=confidence,
        price_target_low=low_target,
        price_target_high=high_target,
        technical_score=tech_score,
        sentiment_score=sent_score,
        options_score=opts_score,
        market_score=mkt_score,
        composite_score=composite,
        technical_signals=tech_signals,
        sentiment_result=sent_result,
        options_result=opts_result,
        market_result=mkt_result,
        summary=summary,
    )
