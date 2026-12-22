"""Backtest: run a position series against real prices, with costs, and score it.

Two rules make the numbers trustworthy, and both are easy to get wrong:

1. **No look-ahead.** A signal computed from a bar's close cannot be acted on at
   that same close. Positions are shifted one bar forward, so the return of bar t
   is earned by the position held coming into bar t.
2. **Costs are real.** Every change in position pays `cost_bps` of the traded
   value. A strategy that flips often pays for it, and the equity curve shows it.

Nothing here optimises parameters. The numbers are what you get from the
defaults, which is the honest way to report a rule you picked by eye.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TRADING_DAYS_PER_YEAR

METRIC_LABELS: dict[str, str] = {
    "total_return": "Total return",
    "cagr": "CAGR",
    "ann_volatility": "Annualised volatility",
    "sharpe": "Sharpe ratio",
    "sortino": "Sortino ratio",
    "max_drawdown": "Max drawdown",
    "calmar": "Calmar ratio",
    "exposure": "Time in market",
    "trades": "Trades",
    "win_rate": "Win rate",
    "avg_trade": "Average trade",
    "best_trade": "Best trade",
    "worst_trade": "Worst trade",
    "avg_hold_bars": "Average holding period (bars)",
}

PERCENT_METRICS = {"total_return", "cagr", "ann_volatility", "max_drawdown", "exposure", "win_rate", "avg_trade", "best_trade", "worst_trade"}


@dataclass
class BacktestResult:
    """Everything a backtest produced, kept together so the UI can show any slice."""

    symbol: str
    strategy_key: str
    params: dict[str, float]
    prices: pd.Series
    positions: pd.Series
    returns: pd.Series
    equity: pd.Series
    benchmark: pd.Series
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    cost_bps: float = 10.0

    # -- derived views ----------------------------------------------------- #

    @property
    def strategy_metrics(self) -> dict[str, float]:
        return compute_metrics(self.returns, self.equity, self.positions, self.trades)

    @property
    def benchmark_metrics(self) -> dict[str, float]:
        bench_returns = self.benchmark.pct_change().fillna(0.0)
        full = pd.Series(1.0, index=self.benchmark.index)
        return compute_metrics(bench_returns, self.benchmark, full, pd.DataFrame())

    @property
    def beat_benchmark(self) -> bool:
        return self.strategy_metrics["total_return"] > self.benchmark_metrics["total_return"]

    def verdict(self) -> str:
        """One honest sentence comparing the rule with buy-and-hold on the same data."""

        strat = self.strategy_metrics
        bench = self.benchmark_metrics
        edge = strat["total_return"] - bench["total_return"]
        parts = [
            f"{strat['total_return'] * 100:,.1f}% vs {bench['total_return'] * 100:,.1f}% buy-and-hold "
            f"({edge * 100:+,.1f} points)"
        ]
        if edge > 0:
            parts.append("the rule beat holding here")
        else:
            parts.append("holding beat the rule here")
        if strat["max_drawdown"] > bench["max_drawdown"]:
            parts.append(f"with a shallower worst fall ({strat['max_drawdown'] * 100:,.1f}% vs {bench['max_drawdown'] * 100:,.1f}%)")
        else:
            parts.append(f"but a deeper worst fall ({strat['max_drawdown'] * 100:,.1f}% vs {bench['max_drawdown'] * 100:,.1f}%)")
        return "; ".join(parts) + "."


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0 or not np.isfinite(denominator):
        return float("nan")
    return float(numerator / denominator)


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough fall of an equity curve, as a negative fraction."""

    if equity.empty:
        return float("nan")
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate implied by an equity curve."""

    if len(equity) < 2:
        return float("nan")
    years = (len(equity) - 1) / periods_per_year
    if years <= 0:
        return float("nan")
    growth = equity.iloc[-1] / equity.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / years) - 1.0)


def sharpe(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR, risk_free: float = 0.0) -> float:
    """Excess return per unit of volatility, annualised."""

    clean = returns.dropna()
    if len(clean) < 3 or clean.std(ddof=1) == 0:
        return float("nan")
    excess = clean - risk_free / periods_per_year
    return float(excess.mean() / clean.std(ddof=1) * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Like Sharpe but only downside moves count as risk."""

    clean = returns.dropna()
    downside = clean[clean < 0]
    if len(clean) < 3 or len(downside) == 0:
        return float("nan")
    downside_std = downside.std(ddof=1)
    if downside_std == 0:
        return float("nan")
    return float(clean.mean() / downside_std * np.sqrt(periods_per_year))


def extract_trades(positions: pd.Series, equity: pd.Series) -> pd.DataFrame:
    """Turn a position series into a trade log (entry, exit, return, bars held)."""

    if positions.empty:
        return pd.DataFrame(columns=["entry_date", "exit_date", "return_pct", "bars", "open"])

    pos = positions.to_numpy(dtype=float)
    eq = equity.to_numpy(dtype=float)
    index = positions.index
    records: list[dict] = []
    entry_idx: int | None = None

    for i in range(len(pos)):
        if entry_idx is None and pos[i] > 0:
            entry_idx = i
        elif entry_idx is not None and pos[i] <= 0:
            base = eq[entry_idx - 1] if entry_idx > 0 else 1.0
            records.append(
                {
                    "entry_date": index[entry_idx],
                    "exit_date": index[i],
                    "return_pct": float(eq[i] / base - 1.0) if base else float("nan"),
                    "bars": i - entry_idx,
                    "open": False,
                }
            )
            entry_idx = None

    if entry_idx is not None:
        base = eq[entry_idx - 1] if entry_idx > 0 else 1.0
        records.append(
            {
                "entry_date": index[entry_idx],
                "exit_date": index[-1],
                "return_pct": float(eq[-1] / base - 1.0) if base else float("nan"),
                "bars": len(pos) - 1 - entry_idx,
                "open": True,
            }
        )

    frame = pd.DataFrame.from_records(records)
    if not frame.empty:
        frame = frame.sort_values("entry_date").reset_index(drop=True)
    return frame


def compute_metrics(
    returns: pd.Series,
    equity: pd.Series,
    positions: pd.Series,
    trades: pd.DataFrame,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Score an equity curve and its trade log."""

    clean = returns.dropna()
    annual_return = cagr(equity, periods_per_year)
    worst = max_drawdown(equity)
    closed = trades[~trades["open"]] if not trades.empty else trades

    metrics: dict[str, float] = {
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) > 1 else float("nan"),
        "cagr": annual_return,
        "ann_volatility": float(clean.std(ddof=1) * np.sqrt(periods_per_year)) if len(clean) > 2 else float("nan"),
        "sharpe": sharpe(clean, periods_per_year),
        "sortino": sortino(clean, periods_per_year),
        "max_drawdown": worst,
        "calmar": _safe_div(annual_return, abs(worst)) if np.isfinite(worst) else float("nan"),
        "exposure": float(positions.mean()) if len(positions) else float("nan"),
        "trades": float(len(closed)),
        "win_rate": float((closed["return_pct"] > 0).mean()) if len(closed) else float("nan"),
        "avg_trade": float(closed["return_pct"].mean()) if len(closed) else float("nan"),
        "best_trade": float(closed["return_pct"].max()) if len(closed) else float("nan"),
        "worst_trade": float(closed["return_pct"].min()) if len(closed) else float("nan"),
        "avg_hold_bars": float(closed["bars"].mean()) if len(closed) else float("nan"),
    }
    return metrics


def run_backtest(
    prices: pd.Series,
    positions: pd.Series,
    *,
    symbol: str = "",
    strategy_key: str = "",
    params: dict[str, float] | None = None,
    cost_bps: float = 10.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> BacktestResult:
    """Run a long/flat position series over a price series and score it.

    `prices` should be adjusted closes so returns include dividends and splits.
    `positions` is the signal as of each bar's close; it is shifted by one bar
    before it earns anything, which is what removes look-ahead.
    """

    if len(prices) < 3:
        raise ValueError("need at least three price bars to backtest")

    prices = prices.astype(float).dropna()
    bar_returns = prices.pct_change().fillna(0.0)

    signal = positions.reindex(prices.index).fillna(0.0).clip(lower=0.0, upper=1.0)
    held = signal.shift(1).fillna(0.0)

    turnover = held.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(held.iloc[0])
    costs = turnover * (cost_bps / 10_000.0)

    strategy_returns = held * bar_returns - costs
    equity = (1.0 + strategy_returns).cumprod()
    benchmark = prices / prices.iloc[0]

    trades = extract_trades(held, equity)

    return BacktestResult(
        symbol=symbol,
        strategy_key=strategy_key,
        params=params or {},
        prices=prices,
        positions=held,
        returns=strategy_returns,
        equity=equity,
        benchmark=benchmark,
        trades=trades,
        cost_bps=cost_bps,
    )


def format_metric(key: str, value: float) -> str:
    """Format one metric for a table or a metric card."""

    if value is None or not np.isfinite(value):
        return "n/a"
    if key in PERCENT_METRICS:
        return f"{value * 100:,.1f}%"
    if key in {"trades"}:
        return f"{int(value)}"
    if key in {"avg_hold_bars"}:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def metrics_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """One row per symbol comparing the strategy with buy-and-hold."""

    return metrics_table_from_metrics(
        {symbol: (result.strategy_metrics, result.benchmark_metrics) for symbol, result in results.items()}
    )


def metrics_table_from_metrics(
    pairs: dict[str, tuple[dict[str, float], dict[str, float]]]
) -> pd.DataFrame:
    """Build the comparison table from already-computed metrics.

    The dashboard caches metrics rather than whole result objects, so it uses
    this directly instead of rebuilding a `BacktestResult` from parts.
    """

    rows = []
    for symbol, (strat, bench) in pairs.items():
        rows.append(
            {
                "Symbol": symbol,
                "Strategy return": strat["total_return"],
                "Buy & hold return": bench["total_return"],
                "Edge": strat["total_return"] - bench["total_return"],
                "Strategy CAGR": strat["cagr"],
                "Buy & hold CAGR": bench["cagr"],
                "Strategy Sharpe": strat["sharpe"],
                "Buy & hold Sharpe": bench["sharpe"],
                "Strategy max DD": strat["max_drawdown"],
                "Buy & hold max DD": bench["max_drawdown"],
                "Trades": strat["trades"],
                "Win rate": strat["win_rate"],
                "Time in market": strat["exposure"],
            }
        )
    return pd.DataFrame(rows)
