"""Portfolio blending and correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocktrend import data, portfolio


def test_align_prices_forward_fills_across_calendars():
    index_a = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    index_b = pd.to_datetime(["2024-01-01", "2024-01-03"])

    def frame(index, values):
        close = pd.Series(values, index=index)
        return pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close, "adj_close": close, "volume": 1.0}
        )

    a = data.PriceData("A", frame(index_a, [10.0, 11.0, 12.0]), "USD", "sample")
    b = data.PriceData("B", frame(index_b, [20.0, 22.0]), "USD", "sample")

    aligned = portfolio.align_prices({"A": a, "B": b})
    assert len(aligned) == 3
    assert aligned["B"].iloc[1] == pytest.approx(20.0)  # carried forward, not dropped


def test_weights_are_normalised():
    assert portfolio.normalise_weights({"A": 2.0, "B": 2.0}) == {"A": 0.5, "B": 0.5}
    assert portfolio.normalise_weights({"A": 1.0, "B": 0.0}) == {"A": 1.0, "B": 0.0}
    assert portfolio.normalise_weights({"A": -1.0, "B": 0.0}) == {"A": 0.0, "B": 0.0}


def test_build_portfolio_blends_returns():
    index = pd.bdate_range("2023-01-02", periods=120)
    rising = pd.Series(np.linspace(100, 150, 120), index=index)
    flat = pd.Series(100.0 + np.sin(np.arange(120) / 4.0), index=index)

    def price_data(symbol, series):
        frame = pd.DataFrame(
            {"open": series, "high": series, "low": series, "close": series, "adj_close": series, "volume": 1.0}
        )
        return data.PriceData(symbol, frame, "USD", "sample")

    result = portfolio.build_portfolio(
        {"UP": price_data("UP", rising), "FLAT": price_data("FLAT", flat)},
        {"UP": 50, "FLAT": 50},
    )

    assert result.weights == {"UP": 0.5, "FLAT": 0.5}
    assert result.equity.iloc[0] == pytest.approx(1.0 + result.returns.iloc[0])
    # half the exposure to a 50% gain is roughly half the return
    assert 0.15 < result.total_return < 0.3
    assert np.allclose(np.diag(result.correlation), 1.0)
    assert abs(result.correlation.loc["UP", "FLAT"]) < 0.3


def test_diversification_score_bounds():
    perfect = pd.DataFrame([[1.0, 1.0], [1.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    independent = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    assert portfolio.diversification_score(perfect) == pytest.approx(1.0)
    assert portfolio.diversification_score(independent) == pytest.approx(0.0)
    assert np.isnan(portfolio.diversification_score(pd.DataFrame()))


def test_build_portfolio_needs_overlap():
    with pytest.raises(ValueError):
        portfolio.build_portfolio({}, {"A": 1.0})
