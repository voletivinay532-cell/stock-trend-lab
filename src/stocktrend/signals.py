"""Signals: turning indicator maths into a long/flat position for a strategy.

A signal here is deliberately boring: a Series of 1.0 (hold the asset) and 0.0
(cash). No shorting, no leverage. That keeps the backtest honest and comparable
with buy-and-hold, which is the only benchmark that matters for a long-only
retail strategy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import ema, macd, rsi, sma


@dataclass(frozen=True)
class ParamSpec:
    """One tunable knob, with the range the UI should offer."""

    name: str
    label: str
    default: float
    minimum: float
    maximum: float
    step: float
    help: str


@dataclass(frozen=True)
class Strategy:
    """A named rule set plus its parameters."""

    key: str
    label: str
    summary: str
    params: tuple[ParamSpec, ...]

    def defaults(self) -> dict[str, float]:
        return {p.name: p.default for p in self.params}


SMA_CROSSOVER = Strategy(
    key="sma_crossover",
    label="SMA crossover (trend following)",
    summary=(
        "Hold the asset while the fast moving average is above the slow one, sit in cash otherwise. "
        "The classic golden-cross rule: it gives up the top and bottom of every move but tries to stay "
        "out of long downtrends."
    ),
    params=(
        ParamSpec("fast", "Fast SMA", 50, 5, 100, 1, "Short moving average, in bars."),
        ParamSpec("slow", "Slow SMA", 200, 20, 300, 5, "Long moving average, in bars. Must exceed the fast one."),
    ),
)

MACD_TREND = Strategy(
    key="macd_trend",
    label="MACD with a trend filter",
    summary=(
        "Hold while the MACD line is above its signal line AND the price is above its long moving average. "
        "The MACD alone whipsaws in sideways markets; the trend filter is there to keep it out of those."
    ),
    params=(
        ParamSpec("fast", "MACD fast EMA", 12, 4, 30, 1, "Fast EMA span for the MACD line."),
        ParamSpec("slow", "MACD slow EMA", 26, 10, 60, 1, "Slow EMA span for the MACD line."),
        ParamSpec("signal", "Signal EMA", 9, 3, 20, 1, "EMA of the MACD line."),
        ParamSpec("trend_window", "Trend filter SMA", 200, 20, 300, 10, "Price must be above this average to hold."),
    ),
)

RSI_REVERSION = Strategy(
    key="rsi_reversion",
    label="RSI mean reversion (buy the dip)",
    summary=(
        "Buy when RSI climbs back out of oversold, sell when it reaches the upper band. The opposite idea "
        "to trend following: it assumes the move reverses rather than continues."
    ),
    params=(
        ParamSpec("window", "RSI window", 14, 5, 30, 1, "Bars used for the RSI."),
        ParamSpec("entry", "Buy above RSI", 30, 10, 45, 1, "Enter when RSI crosses up through this level."),
        ParamSpec("exit", "Sell above RSI", 65, 50, 90, 1, "Exit once RSI reaches this level."),
    ),
)

STRATEGIES: dict[str, Strategy] = {s.key: s for s in (SMA_CROSSOVER, MACD_TREND, RSI_REVERSION)}
DEFAULT_STRATEGY = SMA_CROSSOVER.key


def _as_position(condition: pd.Series, index: pd.Index) -> pd.Series:
    """Normalise a boolean condition into a 1.0/0.0 float position series."""

    return condition.reindex(index).fillna(False).astype(float)


def sma_crossover_positions(close: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """Long while SMA(fast) is above SMA(slow)."""

    fast_ma = sma(close, int(fast))
    slow_ma = sma(close, int(slow))
    return _as_position(fast_ma > slow_ma, close.index)


def macd_trend_positions(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    trend_window: int = 200,
) -> pd.Series:
    """Long while MACD is above its signal line and price is above the trend SMA."""

    frame = macd(close, int(fast), int(slow), int(signal))
    trend = sma(close, int(trend_window))
    condition = (frame["macd"] > frame["signal"]) & (close > trend)
    return _as_position(condition, close.index)


def rsi_reversion_positions(
    close: pd.Series,
    window: int = 14,
    entry: float = 30.0,
    exit: float = 65.0,
) -> pd.Series:
    """Stateful dip-buying: enter on an up-cross of `entry`, exit once RSI reaches `exit`.

    This one needs a loop because the position depends on whether it was already
    open, not just on today's indicator value.
    """

    values = rsi(close, int(window)).to_numpy(dtype=float)
    positions = np.zeros(len(values), dtype=float)
    holding = False
    for i in range(1, len(values)):
        today, yesterday = values[i], values[i - 1]
        if np.isnan(today) or np.isnan(yesterday):
            positions[i] = 1.0 if holding else 0.0
            continue
        if not holding and yesterday < entry <= today:
            holding = True
        elif holding and today >= exit:
            holding = False
        positions[i] = 1.0 if holding else 0.0
    return pd.Series(positions, index=close.index, dtype=float)


def positions_for(key: str, close: pd.Series, **params: float) -> pd.Series:
    """Build a position series for a strategy key, filling in its defaults."""

    strategy = STRATEGIES.get(key)
    if strategy is None:
        raise KeyError(f"unknown strategy {key!r}; known: {sorted(STRATEGIES)}")
    merged = {**strategy.defaults(), **{k: v for k, v in params.items() if v is not None}}

    if key == SMA_CROSSOVER.key:
        fast, slow = int(merged["fast"]), int(merged["slow"])
        if fast >= slow:
            fast, slow = slow, fast + 1  # keep the pair coherent instead of returning all zeros
        return sma_crossover_positions(close, fast, slow)
    if key == MACD_TREND.key:
        return macd_trend_positions(
            close,
            int(merged["fast"]),
            int(merged["slow"]),
            int(merged["signal"]),
            int(merged["trend_window"]),
        )
    return rsi_reversion_positions(close, int(merged["window"]), float(merged["entry"]), float(merged["exit"]))


def describe_positions(positions: pd.Series) -> str:
    """A one-line description of what the rule is doing right now."""

    if positions.empty:
        return "no data"
    current = float(positions.iloc[-1])
    changed = positions.diff().abs().fillna(positions)
    last_change = positions.index[changed > 0]
    if current > 0:
        since = last_change[-1].date() if len(last_change) else positions.index[0].date()
        return f"long since {since}"
    since = last_change[-1].date() if len(last_change) else positions.index[0].date()
    return f"in cash since {since}"
