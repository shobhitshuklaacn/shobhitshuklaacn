"""Rich terminal display for prediction results."""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich import box

from .predictor import PredictionResult

console = Console()

BULL_COLOR = "green"
BEAR_COLOR = "red"
NEUT_COLOR = "yellow"


def _sig_color(signal: str) -> str:
    return {"bullish": BULL_COLOR, "bearish": BEAR_COLOR, "neutral": NEUT_COLOR}.get(signal, "white")


def _bar(score: float, width: int = 20) -> str:
    """Visual bar for a score in [-1, +1]."""
    filled = int(abs(score) * width)
    filled = min(filled, width)
    if score > 0:
        return "[green]" + "█" * filled + "░" * (width - filled) + "[/green]"
    elif score < 0:
        return "[red]" + "█" * filled + "░" * (width - filled) + "[/red]"
    return "[yellow]" + "░" * width + "[/yellow]"


def render(result: PredictionResult) -> None:
    console.print()

    # ─── Header ───────────────────────────────────────────────────
    dir_color = {"BULLISH": BULL_COLOR, "BEARISH": BEAR_COLOR, "NEUTRAL": NEUT_COLOR}[result.direction]
    header = Text()
    header.append(f"  {result.ticker}  ", style=f"bold white on {dir_color}")
    header.append(f"  ${result.current_price:.2f}  ", style="bold white")
    header.append(f"  {result.direction}  ", style=f"bold {dir_color}")
    header.append(f"  {result.confidence:.0f}% confidence  ", style="dim white")
    console.print(Panel(header, box=box.DOUBLE, padding=(0, 2)))

    # ─── Score Summary ─────────────────────────────────────────────
    score_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=False)
    score_table.add_column("Factor", style="bold", width=18)
    score_table.add_column("Score", width=8, justify="right")
    score_table.add_column("Signal", width=30)
    score_table.add_column("Weight", width=8, justify="right")

    rows = [
        ("Technical",  result.technical_score,  40),
        ("Sentiment",  result.sentiment_score,   20),
        ("Options",    result.options_score,      20),
        ("Market",     result.market_score,       20),
    ]
    for name, score, weight in rows:
        sig = "bullish" if score > 0.05 else "bearish" if score < -0.05 else "neutral"
        color = _sig_color(sig)
        score_table.add_row(
            name,
            f"[{color}]{score:+.2f}[/{color}]",
            _bar(score),
            f"{weight}%",
        )

    score_table.add_section()
    comp = result.composite_score
    comp_color = _sig_color("bullish" if comp > 0.05 else "bearish" if comp < -0.05 else "neutral")
    score_table.add_row(
        "[bold]COMPOSITE[/bold]",
        f"[bold {comp_color}]{comp:+.2f}[/bold {comp_color}]",
        _bar(comp),
        "100%",
    )

    console.print(Panel(score_table, title="[bold]Score Summary[/bold]", box=box.ROUNDED))

    # ─── Price Target ──────────────────────────────────────────────
    target_text = Text()
    target_text.append("  2-Week Price Target Range:  ", style="bold")
    target_text.append(f"${result.price_target_low:.2f}", style=f"bold {BEAR_COLOR}")
    target_text.append("  —  ", style="dim")
    target_text.append(f"${result.price_target_high:.2f}", style=f"bold {BULL_COLOR}")
    console.print(Panel(target_text, box=box.SIMPLE_HEAD))

    # ─── Technical Signals ─────────────────────────────────────────
    tech_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=True)
    tech_table.add_column("Indicator", style="bold", width=18)
    tech_table.add_column("Signal", width=10)
    tech_table.add_column("Detail")

    for s in result.technical_signals:
        color = _sig_color(s.signal)
        sig_label = f"[{color}]{'▲' if s.signal == 'bullish' else '▼' if s.signal == 'bearish' else '●'} {s.signal.upper()}[/{color}]"
        tech_table.add_row(s.name, sig_label, s.description)

    console.print(Panel(tech_table, title="[bold]Technical Analysis[/bold]", box=box.ROUNDED))

    # ─── Sentiment ────────────────────────────────────────────────
    sent = result.sentiment_result
    sent_color = _sig_color(sent.signal)
    sent_header = (
        f"[{sent_color}]{sent.signal.upper()}[/{sent_color}]  |  "
        f"Avg score: {sent.avg_score:+.3f}  |  "
        f"[green]{sent.positive_count} positive[/green]  "
        f"[red]{sent.negative_count} negative[/red]  "
        f"[yellow]{sent.neutral_count} neutral[/yellow]  "
        f"out of {len(sent.items)} headlines"
    )

    news_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=True)
    news_table.add_column("Date", width=12)
    news_table.add_column("Score", width=8, justify="right")
    news_table.add_column("Headline")
    news_table.add_column("Source", width=20)

    for item in sent.items[:10]:
        color = _sig_color(item.label)
        news_table.add_row(
            item.published,
            f"[{color}]{item.score:+.3f}[/{color}]",
            item.title[:80] + ("…" if len(item.title) > 80 else ""),
            item.publisher[:20],
        )

    console.print(Panel(
        f"{sent_header}\n" + "\n" * (1 if sent.items else 0),
        title="[bold]News Sentiment[/bold]",
        box=box.ROUNDED,
    ))
    if sent.items:
        console.print(Panel(news_table, box=box.ROUNDED))

    # ─── Options ──────────────────────────────────────────────────
    opts = result.options_result
    opts_lines = [
        f"Nearest expiry: [bold]{opts.nearest_expiry}[/bold]  |  "
        f"Put/Call ratio: [bold]{opts.put_call_ratio:.2f}[/bold]"
        if opts.put_call_ratio is not None else "",
    ]
    if opts.iv_percentile is not None:
        opts_lines.append(f"ATM Implied Volatility: [bold]{opts.iv_percentile:.1f}%[/bold]")
    if opts.max_pain is not None:
        opts_lines.append(f"Max Pain: [bold]${opts.max_pain:.2f}[/bold]")

    opts_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=True)
    opts_table.add_column("Signal", width=18)
    opts_table.add_column("Verdict", width=12)
    opts_table.add_column("Detail")

    for s in opts.signals:
        color = _sig_color(s.signal)
        opts_table.add_row(
            s.name,
            f"[{color}]{s.signal.upper()}[/{color}]",
            s.description,
        )

    console.print(Panel(
        "\n".join(l for l in opts_lines if l),
        title="[bold]Options Chain Analysis[/bold]",
        box=box.ROUNDED,
    ))
    if opts.signals:
        console.print(Panel(opts_table, box=box.ROUNDED))

    # ─── Market Context ───────────────────────────────────────────
    mkt = result.market_result
    mkt_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=True)
    mkt_table.add_column("Factor", width=18)
    mkt_table.add_column("Signal", width=12)
    mkt_table.add_column("Detail")

    for s in mkt.signals:
        color = _sig_color(s.signal)
        mkt_table.add_row(
            s.name,
            f"[{color}]{s.signal.upper()}[/{color}]",
            s.description,
        )

    console.print(Panel(mkt_table, title="[bold]Market Context[/bold]", box=box.ROUNDED))

    # ─── Final Verdict ────────────────────────────────────────────
    verdict = Text()
    verdict.append("\n  PREDICTION:  ", style="bold")
    verdict.append(f"  {result.direction}  ", style=f"bold white on {dir_color}")
    verdict.append(f"  with {result.confidence:.0f}% confidence\n\n  ", style="bold")
    verdict.append(result.summary, style="italic")
    verdict.append("\n")
    console.print(Panel(verdict, title="[bold]Final Verdict[/bold]", box=box.DOUBLE, border_style=dir_color))

    console.print()
    console.print("[dim]Disclaimer: This is for informational purposes only. Not financial advice.[/dim]")
    console.print()
