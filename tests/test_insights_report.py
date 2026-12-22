"""Insights read sensibly and the published markdown contains what it claims."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from stocktrend import backtest, data, insights, signals
from stocktrend.report import build_commit_message, build_markdown, watchlist_table


@pytest.fixture(scope="module")
def sample() -> dict[str, data.PriceData]:
    return data.get_many(["^NSEI", "BTC-USD", "AAPL"], "2y", prefer_live=False)


def test_analyse_produces_readable_lines(sample):
    insight = insights.analyse(sample["^NSEI"])
    assert insight.symbol == "^NSEI"
    assert insight.trend in {"uptrend", "downtrend", "sideways", "not enough history"}
    assert 0 <= insight.rsi <= 100
    assert len(insight.lines) == 4
    assert all(len(line) > 30 for line in insight.lines)
    assert insight.currency == "INR"
    assert "\u20b9" in insight.lines[0]  # the rupee sign, not a hard-coded dollar


def test_stance_is_one_of_the_known_tags(sample):
    for symbol in sample:
        assert insights.stance(insights.analyse(sample[symbol])) in {
            "constructive", "extended", "avoid", "wait"
        }


def test_analyse_many_skips_short_history():
    short = data.PriceData(
        "TINY",
        pd.DataFrame(
            {"open": [1.0] * 5, "high": [1.0] * 5, "low": [1.0] * 5, "close": [1.0] * 5,
             "adj_close": [1.0] * 5, "volume": [1.0] * 5},
            index=pd.bdate_range("2024-01-01", periods=5),
        ),
        "USD",
        "sample",
    )
    assert "TINY" not in insights.analyse_many({"TINY": short})


def test_markdown_contains_the_sections_it_promises(sample):
    reads = insights.analyse_many(sample)
    results = {}
    for symbol, item in sample.items():
        positions = signals.positions_for("sma_crossover", item.close())
        results[symbol] = backtest.run_backtest(item.total_return_series(), positions, symbol=symbol)

    markdown = build_markdown(
        reads,
        results,
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        strategy_label="SMA crossover",
        cost_bps=10.0,
        data_note="test data",
    )

    for heading in ("# Market insights", "## Watchlist overview", "## What stands out",
                    "## Asset by asset", "## Backtest", "## How to read this"):
        assert heading in markdown
    assert "Not financial advice" in markdown
    assert "`^NSEI`" in markdown
    assert "1 Jan 2026" in markdown


def test_commit_message_is_specific(sample):
    reads = insights.analyse_many(sample)
    message = build_commit_message(reads, {}, generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    first = message.splitlines()[0]
    assert first.startswith("chore(insights): refresh market insights for 01 Jan 2026")
    assert "Watchlist: 3 symbols" in message


def test_watchlist_table_has_a_row_per_symbol(sample):
    table = watchlist_table(insights.analyse_many(sample))
    assert len(table) == len(sample)
    assert {"Symbol", "Trend", "RSI(14)", "Stance"} <= set(table.columns)
