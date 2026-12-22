"""Insights: read one asset's indicators and say what they mean in plain English.

The rules are deliberately explicit and boring, because an insight that cannot
be explained is worse than no insight. Each line names the number behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import asset_meta, format_money
from .data import PriceData
from .indicators import add_indicators, crossover, drawdown


@dataclass
class Insight:
    """Everything the dashboard and the published markdown say about one symbol."""

    symbol: str
    name: str
    currency: str
    last_close: float
    last_date: pd.Timestamp
    change_1d: float
    change_1w: float
    change_1m: float
    change_1y: float
    trend: str
    trend_reason: str
    rsi: float
    rsi_zone: str
    macd_state: str
    drawdown_from_high: float
    high_52w: float
    low_52w: float
    range_position: float
    volatility_21d: float
    volatility_percentile: float
    lines: list[str] = field(default_factory=list)

    def headline(self) -> str:
        """One sentence a non-technical reader can act on."""

        return self.lines[0] if self.lines else f"{self.symbol}: no read available."


def _pct_change(series: pd.Series, bars: int) -> float:
    if len(series) <= bars:
        return float("nan")
    return float(series.iloc[-1] / series.iloc[-1 - bars] - 1.0)


def _trend_read(close: pd.Series, sma50: pd.Series, sma200: pd.Series) -> tuple[str, str]:
    price = close.iloc[-1]
    fast = sma50.iloc[-1] if len(sma50.dropna()) else np.nan
    slow = sma200.iloc[-1] if len(sma200.dropna()) else np.nan

    if np.isnan(fast) or np.isnan(slow):
        return "not enough history", "fewer than 200 bars of history, so the long averages do not exist yet"

    above_both = price > fast > slow
    below_both = price < fast < slow

    recent = min(10, len(close))
    golden = crossover(sma50, sma200).tail(recent).any()
    death = crossover(sma200, sma50).tail(recent).any()

    if above_both:
        state = "uptrend"
        reason = f"price is above both the 50-day ({fast:,.0f}) and 200-day ({slow:,.0f}) averages"
    elif below_both:
        state = "downtrend"
        reason = f"price is below both the 50-day ({fast:,.0f}) and 200-day ({slow:,.0f}) averages"
    else:
        state = "sideways"
        reason = f"the 50-day ({fast:,.0f}) and 200-day ({slow:,.0f}) averages disagree with price"

    if golden:
        reason += "; the 50-day crossed above the 200-day in the last two weeks (a golden cross)"
    elif death:
        reason += "; the 50-day crossed below the 200-day in the last two weeks (a death cross)"
    return state, reason


def _rsi_zone(value: float) -> str:
    if np.isnan(value):
        return "unknown"
    if value >= 70:
        return "overbought"
    if value <= 30:
        return "oversold"
    if value >= 55:
        return "leaning strong"
    if value <= 45:
        return "leaning weak"
    return "neutral"


def _macd_state(frame: pd.DataFrame) -> str:
    if "macd" not in frame or frame["macd"].dropna().empty:
        return "unknown"
    last = frame.iloc[-1]
    if np.isnan(last["macd"]) or np.isnan(last["macd_signal"]):
        return "unknown"
    if last["macd"] > last["macd_signal"]:
        return "momentum improving (MACD above its signal line)"
    return "momentum fading (MACD below its signal line)"


def analyse(price_data: PriceData, *, sma_windows: tuple[int, ...] = (50, 200)) -> Insight:
    """Compute the standard indicator set for one asset and write its plain-English read."""

    frame = add_indicators(price_data.frame, sma_windows=sma_windows)
    close = frame["close"]
    if len(close) < 30:
        raise ValueError(f"{price_data.symbol}: need at least 30 bars to analyse")

    meta = asset_meta(price_data.symbol)
    trend, trend_reason = _trend_read(close, frame["sma_50"], frame["sma_200"])
    rsi_value = float(frame["rsi"].iloc[-1])
    zone = _rsi_zone(rsi_value)
    macd_state = _macd_state(frame)

    window = close.tail(252)
    high_52w = float(window.max())
    low_52w = float(window.min())
    span = high_52w - low_52w
    range_position = float((close.iloc[-1] - low_52w) / span) if span > 0 else float("nan")

    vol_series = frame["vol_21d"].dropna()
    vol_now = float(vol_series.iloc[-1]) if len(vol_series) else float("nan")
    vol_percentile = float((vol_series <= vol_now).mean()) if len(vol_series) > 20 else float("nan")

    dd = drawdown(close)
    dd_now = float(dd.iloc[-1])

    change_1d = _pct_change(close, 1)
    change_1w = _pct_change(close, 5)
    change_1m = _pct_change(close, 21)
    change_1y = _pct_change(close, 252)

    insight = Insight(
        symbol=price_data.symbol,
        name=meta.name,
        currency=price_data.currency,
        last_close=float(close.iloc[-1]),
        last_date=price_data.last_date,
        change_1d=change_1d,
        change_1w=change_1w,
        change_1m=change_1m,
        change_1y=change_1y,
        trend=trend,
        trend_reason=trend_reason,
        rsi=rsi_value,
        rsi_zone=zone,
        macd_state=macd_state,
        drawdown_from_high=dd_now,
        high_52w=high_52w,
        low_52w=low_52w,
        range_position=range_position,
        volatility_21d=vol_now,
        volatility_percentile=vol_percentile,
    )

    price_text = format_money(insight.last_close, insight.currency)
    move_text = f"{change_1d * 100:+.1f}% today" if np.isfinite(change_1d) else "no daily change available"

    insight.lines = [
        f"{insight.name} ({insight.symbol}) last closed at {price_text}, {move_text}. "
        f"The trend reads as {trend}: {trend_reason}.",
        f"RSI(14) is {rsi_value:,.0f}, {zone}; {macd_state}.",
        (
            f"It sits {dd_now * 100:,.1f}% below its highest close of the past year and "
            f"{range_position * 100:,.0f}% of the way up the 52-week range "
            f"({format_money(low_52w, insight.currency)} to {format_money(high_52w, insight.currency)})."
        ),
        (
            f"Recent volatility is {vol_now * 100:,.0f}% annualised, "
            f"higher than {vol_percentile * 100:,.0f}% of the past two years."
            if np.isfinite(vol_now) and np.isfinite(vol_percentile)
            else "Volatility could not be computed (not enough history)."
        ),
    ]
    return insight


def analyse_many(data: dict[str, PriceData]) -> dict[str, Insight]:
    """Analyse every symbol that has enough history, skipping the rest."""

    out: dict[str, Insight] = {}
    for symbol, price_data in data.items():
        try:
            out[symbol] = analyse(price_data)
        except Exception:  # noqa: BLE001 - one thin history should not stop the page
            continue
    return out


def stance(insight: Insight) -> str:
    """A short tag for a table row: what a trend follower would make of this."""

    if insight.trend == "uptrend" and insight.rsi_zone != "overbought":
        return "constructive"
    if insight.trend == "uptrend":
        return "extended"
    if insight.trend == "downtrend":
        return "avoid"
    return "wait"
