"""Report: render the markdown file the scheduled GitHub Action commits.

The output is deliberately plain markdown with no images, so it renders on
GitHub, in a terminal and in a diff without any extra tooling.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .config import asset_meta, format_money
from .insights import Insight, stance


def _fmt_pct(value: float, digits: int = 1, signed: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    sign = "+" if signed else ""
    return f"{value * 100:{sign}.{digits}f}%"


def _fmt_num(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def build_markdown(
    insights: dict[str, Insight],
    backtests: dict[str, BacktestResult],
    *,
    generated_at: datetime,
    strategy_label: str,
    cost_bps: float,
    data_note: str,
) -> str:
    """Render the full INSIGHTS.md body."""

    lines: list[str] = []
    add = lines.append

    add("# Market insights")
    add("")
    add(f"Generated {generated_at.strftime('%d %b %Y, %H:%M UTC')} by `scripts/generate_insights.py`.")
    add("")
    add(f"Data: {data_note}")
    add("")
    add("> Rule-based reads of price history, published automatically. Not investment advice.")
    add("")

    # -- overview table ---------------------------------------------------- #
    add("## Watchlist overview")
    add("")
    add("| Symbol | Name | Last | 1 day | 1 month | Trend | RSI(14) | Stance |")
    add("| --- | --- | ---: | ---: | ---: | --- | ---: | --- |")
    for symbol, insight in insights.items():
        add(
            "| `{sym}` | {name} | {last} | {d1} | {m1} | {trend} | {rsi} | {stance} |".format(
                sym=symbol,
                name=insight.name,
                last=format_money(insight.last_close, insight.currency),
                d1=_fmt_pct(insight.change_1d, signed=True),
                m1=_fmt_pct(insight.change_1m, signed=True),
                trend=insight.trend,
                rsi=_fmt_num(insight.rsi, 0),
                stance=stance(insight),
            )
        )
    add("")

    # -- what stands out --------------------------------------------------- #
    add("## What stands out")
    add("")
    ranked = sorted(
        insights.values(),
        key=lambda i: i.change_1m if np.isfinite(i.change_1m) else -np.inf,
        reverse=True,
    )
    if ranked:
        best, worst = ranked[0], ranked[-1]
        add(f"- **Strongest month:** {best.name} (`{best.symbol}`) at {_fmt_pct(best.change_1m, signed=True)} over 21 sessions.")
        add(f"- **Weakest month:** {worst.name} (`{worst.symbol}`) at {_fmt_pct(worst.change_1m, signed=True)}.")
    above = [i for i in insights.values() if i.trend == "uptrend"]
    below = [i for i in insights.values() if i.trend == "downtrend"]
    add(f"- **Trend split:** {len(above)} of {len(insights)} assets are above both their 50- and 200-day averages; {len(below)} are below both.")
    hot = [i for i in insights.values() if i.rsi_zone == "overbought"]
    cold = [i for i in insights.values() if i.rsi_zone == "oversold"]
    if hot:
        add(f"- **Overbought (RSI above 70):** {', '.join(f'`{i.symbol}`' for i in hot)}.")
    if cold:
        add(f"- **Oversold (RSI below 30):** {', '.join(f'`{i.symbol}`' for i in cold)}.")
    add("")

    # -- per asset --------------------------------------------------------- #
    add("## Asset by asset")
    add("")
    for insight in insights.values():
        add(f"### {insight.name} ({insight.symbol})")
        add("")
        for line in insight.lines:
            add(f"- {line}")
        add("")

    # -- backtest ---------------------------------------------------------- #
    if backtests:
        add(f"## Backtest: {strategy_label}")
        add("")
        add(
            f"Long/flat, all-in on a signal, {cost_bps:g} bps of cost per side, executed on the next bar's close. "
            "Parameters are the defaults, not fitted to this data."
        )
        add("")
        add("| Symbol | Strategy | Buy & hold | Edge | Sharpe | Max drawdown | Trades | Win rate |")
        add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        edges = []
        for symbol, result in backtests.items():
            strat = result.strategy_metrics
            bench = result.benchmark_metrics
            edges.append(strat["total_return"] - bench["total_return"])
            add(
                "| `{sym}` | {s} | {b} | {e} | {sh} | {dd} | {t} | {w} |".format(
                    sym=symbol,
                    s=_fmt_pct(strat["total_return"]),
                    b=_fmt_pct(bench["total_return"]),
                    e=_fmt_pct(strat["total_return"] - bench["total_return"], signed=True),
                    sh=_fmt_num(strat["sharpe"]),
                    dd=_fmt_pct(strat["max_drawdown"]),
                    t=int(strat["trades"]) if np.isfinite(strat["trades"]) else 0,
                    w=_fmt_pct(strat["win_rate"], 0),
                )
            )
        add("")
        if edges:
            wins = sum(1 for e in edges if e > 0)
            add(
                f"**Honest summary:** the rule beat buy-and-hold on {wins} of {len(edges)} assets "
                f"(average edge {_fmt_pct(float(np.mean(edges)), signed=True)}). "
                "A trend filter is not a money machine; it trades some upside for smaller losses in long downtrends."
            )
            add("")

    add("## How to read this")
    add("")
    add("- Trend uses the 50- and 200-bar simple moving averages; RSI uses Wilder's 14-bar smoothing.")
    add("- Volatility is the annualised standard deviation of daily returns.")
    add("- Backtest numbers come from the same bundled sample the app ships, so they are reproducible offline.")
    add("")
    add("_Not financial advice. Past behaviour of a rule on past prices says nothing certain about the future._")
    add("")
    return "\n".join(lines)


def build_commit_message(
    insights: dict[str, Insight],
    backtests: dict[str, BacktestResult],
    *,
    generated_at: datetime,
) -> str:
    """The commit message the scheduled Action uses, written by the same script."""

    count = len(insights)
    up = sum(1 for i in insights.values() if i.trend == "uptrend")
    down = sum(1 for i in insights.values() if i.trend == "downtrend")
    headline = f"chore(insights): refresh market insights for {generated_at.strftime('%d %b %Y')}"

    body = [
        headline,
        "",
        f"Watchlist: {count} symbols ({up} uptrend, {down} downtrend, {count - up - down} sideways).",
    ]
    if backtests:
        edges = [
            r.strategy_metrics["total_return"] - r.benchmark_metrics["total_return"] for r in backtests.values()
        ]
        wins = sum(1 for e in edges if e > 0)
        body.append(f"Backtest: strategy beat buy-and-hold on {wins} of {len(edges)} symbols.")
    body.append("")
    body.append("Generated by scripts/generate_insights.py.")
    return "\n".join(body)


def watchlist_table(insights: dict[str, Insight]) -> pd.DataFrame:
    """A dataframe version of the overview table, for the dashboard."""

    rows = []
    for symbol, insight in insights.items():
        rows.append(
            {
                "Symbol": symbol,
                "Name": insight.name,
                "Last": format_money(insight.last_close, insight.currency),
                "1 day": insight.change_1d,
                "1 week": insight.change_1w,
                "1 month": insight.change_1m,
                "Trend": insight.trend,
                "RSI(14)": insight.rsi,
                "vs 52w high": insight.drawdown_from_high,
                "Stance": stance(insight),
                "Currency": insight.currency,
            }
        )
    return pd.DataFrame(rows)
