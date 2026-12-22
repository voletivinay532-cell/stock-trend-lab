"""Technical indicators, each a pure function of a price series.

Every function takes a pandas Series (or DataFrame of OHLC) and returns a new
Series/DataFrame aligned to the input index. Nothing here mutates its input and
nothing here knows about the network, so all of it is unit-testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average: the mean of the last `window` values."""

    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average: weights recent values more (alpha = 2/(span+1))."""

    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder): 100 - 100/(1+RS), RS = average gain / average loss.

    Wilder's smoothing is an exponential average with alpha = 1/window, which is
    why this uses `ewm` rather than a rolling mean.
    """

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # No losses at all means maximum strength; no gains means minimum.
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    out[avg_gain.isna() | avg_loss.isna()] = np.nan
    return out


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD: the gap between a fast and slow EMA, plus a signal EMA of that gap.

    Returns columns `macd`, `signal` and `hist` (macd - signal).
    """

    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    line = fast_ema - slow_ema
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": signal_line, "hist": line - signal_line})


def bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: a moving average with bands at +/- k population std devs."""

    mid = sma(series, window)
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0.0, np.nan)
    return pd.DataFrame({"mid": mid, "upper": upper, "lower": lower, "width": width})


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True range: the widest of today's range and the two gaps from yesterday's close."""

    prev_close = close.shift(1)
    ranges = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range (Wilder): a smoothed average of true range, a volatility measure in price units."""

    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def returns(series: pd.Series, periods: int = 1) -> pd.Series:
    """Simple percentage change over `periods` bars."""

    return series.pct_change(periods)


def cumulative_returns(series: pd.Series) -> pd.Series:
    """Growth of 1 unit invested at the first observation."""

    base = series.dropna()
    if base.empty:
        return pd.Series(dtype=float)
    return series / base.iloc[0]


def drawdown(series: pd.Series) -> pd.Series:
    """Drawdown from the running peak, as a negative fraction (0 at a new high)."""

    peak = series.cummax()
    return series / peak - 1.0


def max_drawdown(series: pd.Series) -> float:
    """The worst peak-to-trough fall in the series, as a negative fraction."""

    dd = drawdown(series).dropna()
    return float(dd.min()) if not dd.empty else float("nan")


def annualized_volatility(series: pd.Series, periods_per_year: int = 252) -> float:
    """Standard deviation of returns, scaled to a yearly figure by sqrt(time)."""

    rets = series.pct_change().dropna()
    if len(rets) < 2:
        return float("nan")
    return float(rets.std(ddof=1) * np.sqrt(periods_per_year))


def rolling_volatility(series: pd.Series, window: int = 21, periods_per_year: int = 252) -> pd.Series:
    """Rolling annualised volatility of daily returns."""

    return series.pct_change().rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)


def crossover(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """True on the bar where `fast` moves from below `slow` to above it."""

    above = fast > slow
    return above & ~above.shift(1, fill_value=False)


def add_indicators(
    frame: pd.DataFrame,
    *,
    sma_windows: tuple[int, ...] = (20, 50, 200),
    bollinger_window: int = 20,
    rsi_window: int = 14,
    macd_params: tuple[int, int, int] = (12, 26, 9),
) -> pd.DataFrame:
    """Return a copy of an OHLCV frame with the standard indicator columns added.

    Expects columns `open, high, low, close, volume` (lower case) and a
    DatetimeIndex, which is what `stocktrend.data` produces.
    """

    out = frame.copy()
    close = out["close"]

    for window in sma_windows:
        out[f"sma_{window}"] = sma(close, window)
    out["ema_20"] = ema(close, 20)

    bands = bollinger(close, bollinger_window)
    out["bb_mid"] = bands["mid"]
    out["bb_upper"] = bands["upper"]
    out["bb_lower"] = bands["lower"]
    out["bb_width"] = bands["width"]

    out["rsi"] = rsi(close, rsi_window)
    macd_frame = macd(close, *macd_params)
    out["macd"] = macd_frame["macd"]
    out["macd_signal"] = macd_frame["signal"]
    out["macd_hist"] = macd_frame["hist"]

    out["atr"] = atr(out["high"], out["low"], close)
    out["vol_21d"] = rolling_volatility(close, 21)
    out["drawdown"] = drawdown(close)
    return out
