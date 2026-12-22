"""Shared fixtures. Every test runs offline: the package never needs the network."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Belt and braces: the suite must never hit Yahoo, even if a test forgets.
os.environ["STOCKTREND_OFFLINE"] = "1"
os.environ.setdefault("STOCKTREND_CACHE_DIR", str(ROOT / ".cache-test"))


@pytest.fixture
def ohlcv_frame() -> pd.DataFrame:
    """A deterministic 400-bar OHLCV frame with a clear up-then-down shape."""

    index = pd.bdate_range("2022-01-03", periods=400, name="date")
    trend = np.concatenate([np.linspace(100, 160, 200), np.linspace(160, 120, 200)])
    noise = np.sin(np.arange(400) / 3.0) * 1.5
    close = trend + noise
    frame = pd.DataFrame(
        {
            "open": close - 0.4,
            "high": close + 1.2,
            "low": close - 1.3,
            "close": close,
            "adj_close": close,
            "volume": np.full(400, 1_000_000.0),
        },
        index=index,
    )
    return frame.astype("float64")


@pytest.fixture
def trending_close() -> pd.Series:
    """A clean, monotonically rising close series."""

    index = pd.bdate_range("2023-01-02", periods=300, name="date")
    return pd.Series(np.linspace(50, 150, 300), index=index, name="close")
