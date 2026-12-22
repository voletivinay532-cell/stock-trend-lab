#!/usr/bin/env python3
"""Regenerate INSIGHTS.md for the watchlist, offline-safe.

Run by the `insights` GitHub Action on a schedule, and usable by hand:

    python scripts/generate_insights.py                 # live data if available
    python scripts/generate_insights.py --offline       # bundled sample only
    python scripts/generate_insights.py --watchlist "^NSEI,AAPL"

The script writes the markdown file *and* the commit message the Action uses, so
the scheduled commit is authored by the same code that produced the file.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stocktrend import backtest, data, insights, signals  # noqa: E402
from stocktrend.config import DEFAULT_COST_BPS, DEFAULT_WATCHLIST  # noqa: E402
from stocktrend.report import build_commit_message, build_markdown  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build INSIGHTS.md for a watchlist.")
    parser.add_argument("--watchlist", default=",".join(DEFAULT_WATCHLIST), help="Comma separated symbols.")
    parser.add_argument("--period", default="2y", help="Yahoo range: 1y, 2y, 5y, max.")
    parser.add_argument("--strategy", default=signals.DEFAULT_STRATEGY, choices=sorted(signals.STRATEGIES))
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    parser.add_argument("--offline", action="store_true", help="Never touch the network; use bundled sample data.")
    parser.add_argument("--output", default="INSIGHTS.md")
    parser.add_argument("--commit-message-file", default=".insights-commit-msg")
    parser.add_argument("--print-commit-message", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    symbols = [s.strip() for s in args.watchlist.split(",") if s.strip()]
    if not symbols:
        print("no symbols in watchlist", file=sys.stderr)
        return 2

    prefer_live = not args.offline and not data.offline_mode()
    prices = data.get_many(symbols, period=args.period, interval="1d", prefer_live=prefer_live)
    if not prices:
        print("no price data available for any symbol", file=sys.stderr)
        return 1

    reads = insights.analyse_many(prices)
    if not reads:
        print("not enough history to analyse any symbol", file=sys.stderr)
        return 1

    results: dict[str, backtest.BacktestResult] = {}
    for symbol, price_data in prices.items():
        try:
            positions = signals.positions_for(args.strategy, price_data.close())
            results[symbol] = backtest.run_backtest(
                price_data.total_return_series(),
                positions,
                symbol=symbol,
                strategy_key=args.strategy,
                cost_bps=args.cost_bps,
            )
        except Exception:  # noqa: BLE001 - a short history is skipped, not fatal
            continue

    generated_at = datetime.now(timezone.utc)
    live = sum(1 for p in prices.values() if p.is_live)
    data_note = (
        f"{live} of {len(prices)} symbols fetched from Yahoo Finance; "
        f"the rest come from the bundled sample in `data/sample/`."
        if live
        else f"Bundled sample in `data/sample/`, last bar {data.last_updated(prices)}."
    )

    markdown = build_markdown(
        reads,
        results,
        generated_at=generated_at,
        strategy_label=signals.STRATEGIES[args.strategy].label,
        cost_bps=args.cost_bps,
        data_note=data_note,
    )
    output = ROOT / args.output
    output.write_text(markdown, encoding="utf-8")

    message = build_commit_message(reads, results, generated_at=generated_at)
    (ROOT / args.commit_message_file).write_text(message, encoding="utf-8")

    print(f"wrote {output} ({len(markdown):,} chars) for {len(reads)} symbols")
    if args.print_commit_message:
        print(message.splitlines()[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
