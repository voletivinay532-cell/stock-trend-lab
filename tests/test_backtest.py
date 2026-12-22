"""The backtest engine is where a project usually cheats. These tests guard the cheats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocktrend import backtest


@pytest.fixture
def prices() -> pd.Series:
    index = pd.bdate_range("2022-01-03", periods=260)
    return pd.Series(np.linspace(100, 150, 260), index=index, name="close")


def test_always_long_with_no_costs_equals_buy_and_hold(prices):
    positions = pd.Series(1.0, index=prices.index)
    result = backtest.run_backtest(prices, positions, cost_bps=0.0)
    assert result.equity.iloc[-1] == pytest.approx(result.benchmark.iloc[-1])
    assert result.strategy_metrics["total_return"] == pytest.approx(
        result.benchmark_metrics["total_return"], rel=1e-9
    )


def test_costs_reduce_the_result(prices):
    positions = pd.Series(1.0, index=prices.index)
    free = backtest.run_backtest(prices, positions, cost_bps=0.0)
    charged = backtest.run_backtest(prices, positions, cost_bps=50.0)
    assert charged.equity.iloc[-1] < free.equity.iloc[-1]


def test_no_look_ahead_a_signal_on_the_jump_bar_earns_nothing():
    """A rule that only goes long on the bar it sees a jump cannot capture that jump."""

    index = pd.bdate_range("2022-01-03", periods=5)
    prices = pd.Series([100.0, 100.0, 100.0, 150.0, 150.0], index=index)
    positions = pd.Series([0.0, 0.0, 0.0, 1.0, 0.0], index=index)

    result = backtest.run_backtest(prices, positions, cost_bps=0.0)
    assert result.strategy_metrics["total_return"] == pytest.approx(0.0)


def test_positions_are_shifted_one_bar(prices):
    positions = pd.Series(0.0, index=prices.index)
    positions.iloc[10:] = 1.0
    result = backtest.run_backtest(prices, positions, cost_bps=0.0)
    assert result.positions.iloc[10] == 0.0     # the signal bar itself earns nothing
    assert result.positions.iloc[11] == 1.0


def test_metrics_are_sane(prices):
    positions = pd.Series(np.where(np.arange(len(prices)) % 40 < 20, 1.0, 0.0), index=prices.index)
    result = backtest.run_backtest(prices, positions, cost_bps=10.0)
    metrics = result.strategy_metrics

    assert metrics["max_drawdown"] <= 0.0
    assert 0.0 <= metrics["exposure"] <= 1.0
    assert np.isfinite(metrics["sharpe"])
    assert metrics["trades"] >= 1
    assert metrics["total_return"] == pytest.approx(result.equity.iloc[-1] - 1.0)


def test_trade_log_matches_position_changes():
    index = pd.bdate_range("2022-01-03", periods=7)
    positions = pd.Series([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], index=index)
    equity = pd.Series([1.0, 1.10, 1.20, 1.15, 1.30, 1.35, 1.40], index=index)

    trades = backtest.extract_trades(positions, equity)
    assert len(trades) == 2
    assert trades.iloc[0]["return_pct"] == pytest.approx(0.15)
    assert bool(trades.iloc[0]["open"]) is False
    assert bool(trades.iloc[1]["open"]) is True
    assert trades.iloc[1]["return_pct"] == pytest.approx(1.40 / 1.15 - 1.0)


def test_cagr_doubles_in_a_year():
    equity = pd.Series(np.linspace(1.0, 2.0, 252))
    assert backtest.cagr(equity) == pytest.approx(1.0, abs=0.02)


def test_max_drawdown_known_value():
    equity = pd.Series([1.0, 1.5, 0.75, 1.2])
    assert backtest.max_drawdown(equity) == pytest.approx(-0.5)


def test_verdict_mentions_both_sides(prices):
    positions = pd.Series(1.0, index=prices.index)
    result = backtest.run_backtest(prices, positions, cost_bps=10.0, symbol="TEST")
    verdict = result.verdict()
    assert "buy-and-hold" in verdict
    assert "holding beat the rule" in verdict or "beat holding" in verdict


def test_short_series_is_rejected():
    with pytest.raises(ValueError):
        backtest.run_backtest(pd.Series([1.0, 2.0]), pd.Series([1.0, 1.0]))


def test_metrics_table_has_one_row_per_symbol(prices):
    results = {
        "A": backtest.run_backtest(prices, pd.Series(1.0, index=prices.index), symbol="A"),
        "B": backtest.run_backtest(prices, pd.Series(0.0, index=prices.index), symbol="B"),
    }
    table = backtest.metrics_table(results)
    assert len(table) == 2
    assert set(table["Symbol"]) == {"A", "B"}
    assert table.loc[table["Symbol"] == "B", "Strategy return"].iloc[0] == pytest.approx(0.0)


def test_format_metric_handles_nan():
    assert backtest.format_metric("sharpe", float("nan")) == "n/a"
    assert backtest.format_metric("total_return", 0.1234) == "12.3%"
    assert backtest.format_metric("trades", 7.0) == "7"
