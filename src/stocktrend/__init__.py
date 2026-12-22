"""Stock Trend Lab: indicators, rule-based signals, an honest backtester and a dashboard.

The package is deliberately split so each part can be tested on its own:

    data        fetch, cache and clean OHLCV prices (with a bundled offline sample)
    indicators  the maths: moving averages, RSI, MACD, Bollinger bands, drawdown
    signals     turning indicators into a long/flat position for a strategy
    backtest    running those positions with costs and no look-ahead, then scoring them
    portfolio   blending several assets and measuring how correlated they are
    insights    the plain-English read of one asset
    report      the markdown file the scheduled GitHub Action publishes
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.0.0"
