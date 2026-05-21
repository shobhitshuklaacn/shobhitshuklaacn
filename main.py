#!/usr/bin/env python3
"""
Stock & Options Analyzer
Multi-factor price direction prediction using:
  - Technical analysis (RSI, MACD, Bollinger Bands, Moving Averages, Stochastic, Volume)
  - News sentiment (VADER NLP on recent headlines)
  - Options chain (Put/Call ratio, Implied Volatility, Max Pain)
  - Market context (VIX, SPY trend, sector ETF, Beta)

Usage:
    python main.py AAPL
    python main.py TSLA --period 6mo
    python main.py MSFT NVDA AMZN
    python main.py --demo DEMO        # Offline demo with synthetic data
    python main.py --demo BULL BEAR   # Compare bullish vs bearish scenarios
"""

import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from stock_analyzer import predictor, display

console = Console()

VALID_PERIODS = ["1mo", "3mo", "6mo", "1y", "2y"]


def fetch_history_live(ticker: str, period: str):
    import yfinance as yf
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period)
    if hist.empty:
        console.print(f"[red]No data found for ticker '{ticker}'. Check the symbol and try again.[/red]")
        return None
    if len(hist) < 50:
        console.print(f"[yellow]Warning: Only {len(hist)} days of data. Some indicators may be inaccurate.[/yellow]")
    return hist


def run_live(ticker: str, period: str) -> None:
    ticker = ticker.upper()
    console.rule(f"[bold cyan]Analyzing {ticker}[/bold cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        t = progress.add_task("Fetching market data & running analysis…", total=None)
        hist = fetch_history_live(ticker, period)
        if hist is None:
            return
        result = predictor.predict(ticker, hist)
        progress.update(t, completed=True)

    display.render(result)


def run_demo(ticker: str) -> None:
    from stock_analyzer.demo_data import synthetic_history, synthetic_news
    from stock_analyzer import technical, options_chain, market_context
    from stock_analyzer.sentiment import SentimentResult
    from stock_analyzer.options_chain import OptionsResult
    from stock_analyzer.market_context import MarketResult
    from stock_analyzer.predictor import PredictionResult, WEIGHTS, _signal_to_score, _price_targets

    ticker = ticker.upper()
    console.rule(f"[bold cyan]Demo Analysis — {ticker}[/bold cyan]")

    hist = synthetic_history(ticker)
    current_price = float(hist["Close"].iloc[-1])

    # Technical (fully computed from synthetic prices)
    tech_signals = technical.analyze(hist)
    tech_score, _ = technical.score(tech_signals)

    # Sentiment (synthetic headlines)
    news_items = synthetic_news()
    avg_score = sum(i.score for i in news_items) / len(news_items)
    pos = sum(1 for i in news_items if i.label == "positive")
    neg = sum(1 for i in news_items if i.label == "negative")
    neu = sum(1 for i in news_items if i.label == "neutral")
    sent_signal = "bullish" if avg_score >= 0.10 else "bearish" if avg_score <= -0.10 else "neutral"
    sent_result = SentimentResult(
        items=news_items,
        avg_score=avg_score,
        positive_count=pos,
        negative_count=neg,
        neutral_count=neu,
        signal=sent_signal,
        description=f"Demo sentiment (avg: {avg_score:+.3f})",
    )
    sent_score = _signal_to_score(sent_signal)

    # Options — synthetic stub
    from stock_analyzer.options_chain import OptionsSignal
    opts_signals = [
        OptionsSignal("Put/Call Ratio", 0.82, "bullish", "Put/Call OI ratio 0.82 — moderate call dominance"),
        OptionsSignal("Implied Volatility", 28.4, "neutral", "ATM IV 28.4% — moderate volatility"),
        OptionsSignal("Max Pain", round(current_price * 0.97, 2), "neutral",
                      f"Max pain ${current_price * 0.97:.2f} — price near max pain"),
    ]
    opts_result = OptionsResult(
        signals=opts_signals,
        put_call_ratio=0.82,
        iv_percentile=28.4,
        max_pain=round(current_price * 0.97, 2),
        current_price=current_price,
        nearest_expiry="2025-01-17",
        overall_signal="bullish",
        description="2 bullish vs 1 neutral options signals (demo)",
    )
    opts_score = _signal_to_score(opts_result.overall_signal)

    # Market context — synthetic stub
    from stock_analyzer.market_context import MarketSignal
    mkt_signals = [
        MarketSignal("VIX", 18.2, "bullish", "VIX 18.2 — calm market"),
        MarketSignal("S&P 500 Trend", 3.4, "bullish", "SPY in uptrend, 1-month return +3.4%"),
        MarketSignal("Sector Trend", 4.1, "bullish", "Technology sector (XLK) in uptrend, +4.1% 1mo"),
        MarketSignal("Beta", 1.18, "neutral", "Beta 1.18 vs SPY — moderate market leverage"),
    ]
    mkt_result = MarketResult(
        signals=mkt_signals,
        vix=18.2,
        spy_trend="bullish",
        beta=1.18,
        sector="Technology",
        sector_signal="bullish",
        overall_signal="bullish",
        description="Macro tailwinds: 3 bullish market signals (demo)",
    )
    mkt_score = _signal_to_score(mkt_result.overall_signal)

    composite = (
        WEIGHTS["technical"] * tech_score +
        WEIGHTS["sentiment"] * sent_score +
        WEIGHTS["options"]   * opts_score +
        WEIGHTS["market"]    * mkt_score
    )
    confidence = min(abs(composite) * 100, 100)
    direction = "BULLISH" if composite > 0.10 else "BEARISH" if composite < -0.10 else "NEUTRAL"

    atr_sig = next((s for s in tech_signals if s.name == "ATR %"), None)
    atr_pct = atr_sig.value if atr_sig else 2.0
    low_t, high_t = _price_targets(current_price, atr_pct, direction, confidence)

    factors = []
    if abs(tech_score) > 0.2:
        factors.append(f"technicals {'bullish' if tech_score > 0 else 'bearish'} ({tech_score:+.2f})")
    if sent_score != 0:
        factors.append(f"news {'bullish' if sent_score > 0 else 'bearish'}")
    if opts_score != 0:
        factors.append(f"options {'bullish' if opts_score > 0 else 'bearish'}")
    if mkt_score != 0:
        factors.append(f"market {'bullish' if mkt_score > 0 else 'bearish'}")
    summary = (
        f"{direction} ({confidence:.0f}% confidence) — "
        + (", ".join(factors) if factors else "no strong signals")
        + "  [demo mode — synthetic data]"
    )

    result = PredictionResult(
        ticker=ticker,
        current_price=current_price,
        direction=direction,
        confidence=confidence,
        price_target_low=low_t,
        price_target_high=high_t,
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
    display.render(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-factor stock & options price direction analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "tickers",
        nargs="+",
        metavar="TICKER",
        help="One or more stock tickers (e.g. AAPL TSLA MSFT)",
    )
    parser.add_argument(
        "--period",
        default="1y",
        choices=VALID_PERIODS,
        help="Historical data period (default: 1y)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic data (no network required). Try: --demo DEMO BULL BEAR",
    )
    args = parser.parse_args()

    for ticker in args.tickers:
        if args.demo:
            run_demo(ticker)
        else:
            run_live(ticker, args.period)


if __name__ == "__main__":
    main()
