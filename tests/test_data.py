"""Data handling: cleaning, the offline sample, and graceful failure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocktrend import data


def test_clean_ohlcv_sorts_dedupes_and_drops_bad_rows():
    raw = pd.DataFrame(
        {
            "Open": ["10", "11", None, "12"],
            "High": [11, 12, 13, 13],
            "Low": [9, 10, 11, 11],
            "Close": [10.5, 11.5, None, 12.5],
            "Volume": [100, None, 300, 400],
        },
        index=pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-04", "2024-01-03"]),
    )
    cleaned = data.clean_ohlcv(raw)

    assert list(cleaned.columns) == data.OHLCV_COLUMNS
    assert cleaned.index.is_monotonic_increasing
    assert len(cleaned.index.unique()) == len(cleaned)      # duplicate date collapsed
    assert cleaned.index.name == "date"
    assert cleaned["close"].notna().all()
    assert cleaned.loc["2024-01-03", "close"] == pytest.approx(12.5)  # last value wins
    assert cleaned["volume"].notna().all()


def test_clean_ohlcv_fills_missing_adjusted_close():
    raw = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [5.0], "volume": [10.0]},
        index=pd.to_datetime(["2024-01-02"]),
    )
    cleaned = data.clean_ohlcv(raw)
    assert cleaned["adj_close"].iloc[0] == pytest.approx(5.0)


def test_clean_ohlcv_rejects_empty_and_incomplete_frames():
    with pytest.raises(data.DataError):
        data.clean_ohlcv(pd.DataFrame())
    with pytest.raises(data.DataError):
        data.clean_ohlcv(pd.DataFrame({"close": [1.0]}, index=pd.to_datetime(["2024-01-02"])))


def test_every_bundled_sample_loads_and_is_usable():
    symbols = data.sample_symbols()
    assert len(symbols) >= 5, "the repo should ship several sample symbols"

    for symbol in symbols:
        item = data.load_sample(symbol, "1y")
        assert len(item.frame) > 50
        assert item.source == "sample"
        assert item.currency in {"INR", "USD"}
        assert item.frame["close"].notna().all()
        assert item.frame.index.is_monotonic_increasing
        assert item.last_close > 0


def test_sample_is_trimmed_by_period():
    full = data.load_sample("^NSEI", "max")
    short = data.load_sample("^NSEI", "1y")
    assert len(short) < len(full)
    assert (short.frame.index[0] - full.frame.index[0]).days > 300


def test_offline_mode_returns_sample(monkeypatch):
    monkeypatch.setenv("STOCKTREND_OFFLINE", "1")
    item = data.get_price_data("^NSEI", "1y")
    assert item.source == "sample"
    assert item.note


def test_live_failure_falls_back_to_the_sample(monkeypatch):
    monkeypatch.delenv("STOCKTREND_OFFLINE", raising=False)
    monkeypatch.setattr(data, "CACHE_DIR", data.Path("/tmp/stocktrend-empty-cache"))

    def boom(*args, **kwargs):
        raise data.DataError("simulated outage")

    monkeypatch.setattr(data, "fetch_live", boom)
    item = data.get_price_data("^NSEI", "1y")
    assert item.source == "sample"
    assert "simulated outage" in (item.note or "")


def test_unknown_symbol_without_sample_raises(monkeypatch):
    monkeypatch.delenv("STOCKTREND_OFFLINE", raising=False)
    monkeypatch.setattr(data, "CACHE_DIR", data.Path("/tmp/stocktrend-empty-cache"))
    monkeypatch.setattr(data, "fetch_live", lambda *a, **k: (_ for _ in ()).throw(data.DataError("404")))
    with pytest.raises(data.DataError):
        data.get_price_data("NOPE.XX", "1y")


def test_get_many_isolates_a_broken_symbol(monkeypatch):
    def fake(symbol, period="1y", interval="1d", **kwargs):
        if symbol == "BAD":
            raise data.DataError("no data")
        return data.load_sample("^NSEI", "1y")

    monkeypatch.setattr(data, "get_price_data", fake)
    result = data.get_many(["^NSEI", "BAD"])
    assert "^NSEI" in result
    assert "BAD" not in result


def test_parse_chart_payload_builds_a_frame():
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"currency": "INR", "exchangeTimezoneName": "Asia/Kolkata"},
                    "timestamp": [1704153600, 1704240000],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 101.0],
                                "high": [102.0, 103.0],
                                "low": [99.0, 100.0],
                                "close": [101.5, 102.5],
                                "volume": [1000, 2000],
                            }
                        ],
                        "adjclose": [{"adjclose": [101.0, 102.0]}],
                    },
                }
            ],
            "error": None,
        }
    }
    frame, currency = data._parse_chart_payload(payload, "TEST.NS")
    assert currency == "INR"
    assert len(frame) == 2
    assert frame["close"].iloc[-1] == pytest.approx(102.5)
    assert frame["adj_close"].iloc[-1] == pytest.approx(102.0)


def test_parse_chart_payload_raises_on_error():
    with pytest.raises(data.DataError):
        data._parse_chart_payload({"chart": {"result": None, "error": {"description": "Not found"}}}, "X")


def test_sample_filename_maps_symbols():
    assert data.sample_filename("^NSEI") == "NSEI.csv"
    assert data.sample_filename("RELIANCE.NS") == "RELIANCE_NS.csv"
    assert data.sample_filename("BTC-USD") == "BTC-USD.csv"


def test_describe_sources_is_honest_about_fallbacks():
    sample = data.load_sample("^NSEI", "1y")
    text = data.describe_sources({"^NSEI": sample})
    assert "bundled sample" in text
