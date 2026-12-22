"""Signals must be causal (no future data) and must always produce 0/1 positions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocktrend import signals


def test_sma_crossover_positions_are_binary(ohlcv_frame):
    positions = signals.sma_crossover_positions(ohlcv_frame["close"], 20, 50)
    assert set(np.unique(positions.to_numpy())) <= {0.0, 1.0}
    assert len(positions) == len(ohlcv_frame)


def test_sma_crossover_goes_long_in_an_uptrend_and_flat_after_it_breaks():
    index = pd.bdate_range("2020-01-01", periods=400)
    close = pd.Series(
        np.concatenate([np.linspace(100, 200, 250), np.linspace(200, 90, 150)]), index=index
    )
    positions = signals.sma_crossover_positions(close, 20, 50)
    assert positions.iloc[240] == 1.0   # rising market: long
    assert positions.iloc[-1] == 0.0    # after the break: flat


def test_positions_ignore_later_bars(ohlcv_frame):
    """Changing the last bars must not change any earlier position."""

    close = ohlcv_frame["close"]
    base = signals.sma_crossover_positions(close, 20, 50)

    tampered = close.copy()
    tampered.iloc[-30:] = tampered.iloc[-30:] * 3.0
    after = signals.sma_crossover_positions(tampered, 20, 50)

    assert base.iloc[:-30].equals(after.iloc[:-30])


def test_macd_trend_needs_both_conditions():
    index = pd.bdate_range("2021-01-04", periods=400)
    close = pd.Series(np.linspace(100, 180, 400), index=index)
    positions = signals.macd_trend_positions(close, 12, 26, 9, 200)
    assert positions.iloc[-1] == 1.0

    falling = pd.Series(np.linspace(180, 100, 400), index=index)
    assert signals.macd_trend_positions(falling, 12, 26, 9, 200).iloc[-1] == 0.0


def test_rsi_reversion_enters_on_recovery_and_exits_high():
    # fall hard (oversold), then recover (enter), then keep rising (exit)
    down = np.linspace(100, 60, 60)
    up = np.linspace(60, 120, 120)
    close = pd.Series(np.concatenate([down, up]), index=pd.bdate_range("2022-01-03", periods=180))
    positions = signals.rsi_reversion_positions(close, 14, 30, 65)
    assert positions.iloc[:60].sum() == 0           # no position while falling
    assert positions.iloc[60:120].sum() > 0          # long during the recovery
    assert positions.iloc[-1] == 0.0                 # out once RSI got high


def test_positions_for_fills_defaults_and_swaps_a_broken_pair():
    close = pd.Series(np.linspace(100, 200, 300), index=pd.bdate_range("2022-01-03", periods=300))
    default = signals.positions_for("sma_crossover", close)
    assert set(np.unique(default.to_numpy())) <= {0.0, 1.0}

    # fast >= slow is a user mistake; the pair is repaired instead of returning all zeros
    repaired = signals.positions_for("sma_crossover", close, fast=200, slow=50)
    assert repaired.sum() > 0


def test_positions_for_rejects_unknown_strategy(trending_close):
    with pytest.raises(KeyError):
        signals.positions_for("moon_phase", trending_close)


def test_every_registered_strategy_produces_a_series(trending_close):
    for key in signals.STRATEGIES:
        positions = signals.positions_for(key, trending_close)
        assert len(positions) == len(trending_close)
        assert set(np.unique(positions.to_numpy())) <= {0.0, 1.0}
        assert not positions.isna().any()


def test_describe_positions_is_readable(trending_close):
    positions = signals.positions_for("sma_crossover", trending_close)
    assert "long since" in signals.describe_positions(positions)
    assert signals.describe_positions(pd.Series(dtype=float)) == "no data"
