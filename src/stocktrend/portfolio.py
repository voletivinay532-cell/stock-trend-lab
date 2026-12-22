"""Portfolio: blend several assets by weight and measure how they move together.

Two honesty notes that the dashboard repeats to the user:

* The blend assumes weights are rebalanced back to target every bar. That is a
  simplification: a real portfolio drifts.
* Assets trade on different calendars (NSE is closed on days Bitcoin is not), so
  prices are forward-filled onto the union of trading days before returns are
  computed. A forward-filled price has a zero return that day, which is right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import PriceData


@dataclass(frozen=True)
class PortfolioResult:
    """A weighted blend plus the pieces used to build it."""

    weights: dict[str, float]
    returns: pd.Series
    equity: pd.Series
    contributions: pd.DataFrame
    correlation: pd.DataFrame
    per_asset: pd.DataFrame

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] - 1.0) if len(self.equity) else float("nan")


def align_prices(data: dict[str, PriceData]) -> pd.DataFrame:
    """Adjusted closes for several symbols on a shared calendar (forward-filled)."""

    series = {symbol: item.total_return_series().rename(symbol) for symbol, item in data.items()}
    if not series:
        return pd.DataFrame()
    frame = pd.concat(series.values(), axis=1).sort_index()
    frame = frame.ffill().dropna(how="all")
    return frame.dropna()


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, first row dropped."""

    return prices.pct_change().dropna(how="all")


def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale weights so they sum to 1, ignoring negatives and zeros."""

    cleaned = {k: max(float(v), 0.0) for k, v in weights.items()}
    total = sum(cleaned.values())
    if total <= 0:
        return {k: 0.0 for k in cleaned}
    return {k: v / total for k, v in cleaned.items()}


def build_portfolio(data: dict[str, PriceData], weights: dict[str, float]) -> PortfolioResult:
    """Blend assets by weight and report returns, contributions and correlation."""

    prices = align_prices(data)
    if prices.empty:
        raise ValueError("no overlapping price history for the selected symbols")

    symbols = [s for s in weights if s in prices.columns]
    if not symbols:
        raise ValueError("none of the weighted symbols have price history")

    norm = normalise_weights({s: weights[s] for s in symbols})
    rets = daily_returns(prices[symbols])

    weighted = rets.mul(pd.Series(norm), axis=1)
    portfolio_returns = weighted.sum(axis=1)
    equity = (1.0 + portfolio_returns).cumprod()

    contributions = weighted.copy()
    contributions["portfolio"] = portfolio_returns

    correlation = rets.corr()

    per_asset = pd.DataFrame(
        {
            "Weight": pd.Series(norm),
            "Total return": prices[symbols].iloc[-1] / prices[symbols].iloc[0] - 1.0,
            "Annualised volatility": rets.std(ddof=1) * np.sqrt(252),
        }
    )

    return PortfolioResult(
        weights=norm,
        returns=portfolio_returns,
        equity=equity,
        contributions=contributions,
        correlation=correlation,
        per_asset=per_asset,
    )


def equal_weights(symbols: list[str]) -> dict[str, float]:
    """Equal weights across the given symbols."""

    if not symbols:
        return {}
    return {symbol: 1.0 / len(symbols) for symbol in symbols}


def diversification_score(correlation: pd.DataFrame) -> float:
    """Average pairwise correlation, 1.0 meaning everything moves together.

    Lower is better: a portfolio of assets that move together is one bet in
    several wrappers.
    """

    if correlation.empty or len(correlation) < 2:
        return float("nan")
    values = correlation.to_numpy()
    upper = values[np.triu_indices_from(values, k=1)]
    return float(np.nanmean(upper))
