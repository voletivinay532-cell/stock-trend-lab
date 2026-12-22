"""The maths is the part that has to be right, so it is checked against known values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocktrend import indicators


def test_sma_matches_hand_calculation():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = indicators.sma(series, 3)
    assert np.isnan(result.iloc[0]) and np.isnan(result.iloc[1])
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[4] == pytest.approx(4.0)


def test_rsi_matches_hand_calculation():
    # closes 10 -> 11 -> 10.5 -> 11.5, window 2 (Wilder smoothing, alpha = 0.5)
    # average gain 0.75, average loss 0.125, RS 6, RSI 100 - 100/7 = 85.714
    series = pd.Series([10.0, 11.0, 10.5, 11.5])
    assert indicators.rsi(series, 2).iloc[-1] == pytest.approx(85.7142857, rel=1e-6)


def test_rsi_is_bounded_and_saturates():
    rising = pd.Series(np.arange(1.0, 40.0))
    falling = pd.Series(np.arange(40.0, 1.0, -1.0))
    assert indicators.rsi(rising, 14).iloc[-1] == pytest.approx(100.0)
    assert indicators.rsi(falling, 14).iloc[-1] == pytest.approx(0.0)

    rng = np.random.default_rng(7)
    walk = pd.Series(100 + np.cumsum(rng.normal(0, 1, 300)))
    values = indicators.rsi(walk, 14).dropna()
    assert len(values) > 0
    assert values.between(0, 100).all()


def test_ema_reacts_faster_than_sma_after_a_jump():
    series = pd.Series([100.0] * 20 + [200.0] * 5)
    assert indicators.ema(series, 10).iloc[-1] > indicators.sma(series, 10).iloc[-1]


def test_macd_hist_is_the_gap_between_line_and_signal(trending_close):
    frame = indicators.macd(trending_close)
    assert list(frame.columns) == ["macd", "signal", "hist"]
    valid = frame.dropna()
    assert np.allclose(valid["hist"], valid["macd"] - valid["signal"])


def test_macd_is_positive_in_a_clean_uptrend(trending_close):
    frame = indicators.macd(trending_close).dropna()
    assert frame["macd"].iloc[-1] > 0


def test_bollinger_bands_straddle_the_middle(trending_close):
    bands = indicators.bollinger(trending_close, window=20).dropna()
    assert (bands["upper"] > bands["mid"]).all()
    assert (bands["mid"] > bands["lower"]).all()
    assert (bands["width"] > 0).all()


def test_atr_on_a_constant_range():
    close = pd.Series([100.0] * 30)
    high = close + 2.0
    low = close - 2.0
    result = indicators.atr(high, low, close, window=5).dropna()
    assert result.iloc[-1] == pytest.approx(4.0)


def test_drawdown_and_max_drawdown():
    series = pd.Series([100.0, 120.0, 90.0, 150.0])
    dd = indicators.drawdown(series)
    assert dd.iloc[2] == pytest.approx(-0.25)
    assert dd.iloc[3] == pytest.approx(0.0)
    assert indicators.max_drawdown(series) == pytest.approx(-0.25)


def test_volatility_of_a_constant_series_is_zero():
    series = pd.Series([100.0] * 50)
    assert indicators.annualized_volatility(series) == pytest.approx(0.0)


def test_crossover_fires_once_per_cross():
    fast = pd.Series([1, 1, 2, 2, 0, 2], dtype=float)
    slow = pd.Series([1.5, 1.5, 1.5, 1.5, 1.5, 1.5], dtype=float)
    assert indicators.crossover(fast, slow).tolist() == [False, False, True, False, False, True]


def test_add_indicators_adds_the_expected_columns(ohlcv_frame):
    enriched = indicators.add_indicators(ohlcv_frame, sma_windows=(20, 50))
    for column in ("sma_20", "sma_50", "rsi", "macd", "macd_signal", "macd_hist",
                   "bb_upper", "bb_lower", "atr", "vol_21d", "drawdown"):
        assert column in enriched.columns
    assert len(enriched) == len(ohlcv_frame)
    assert enriched["close"].equals(ohlcv_frame["close"])


def test_indicators_do_not_mutate_their_input(ohlcv_frame):
    before = ohlcv_frame.copy()
    indicators.add_indicators(ohlcv_frame)
    pd.testing.assert_frame_equal(ohlcv_frame, before)
