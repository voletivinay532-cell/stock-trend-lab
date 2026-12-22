"""Price data: fetch from Yahoo Finance, cache to disk, and fall back to the bundled sample.

Design rules this module follows:

* Yahoo is unreliable. Every call has a timeout and a small retry, every result
  is cached on disk, and a failure returns the bundled sample with a note
  instead of raising into the dashboard.
* One bad symbol must never take the dashboard down, so `get_many` isolates
  failures per symbol.
* Everything returns the same shape: a `PriceData` with a lower-case OHLCV frame
  indexed by date, so downstream code never has to ask where the data came from.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import CACHE_DIR, PERIOD_DAYS, SAMPLE_DIR, SAMPLE_MANIFEST, asset_meta

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
OHLCV_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


class DataError(RuntimeError):
    """Raised when live data cannot be fetched or parsed."""


@dataclass(frozen=True)
class PriceData:
    """One symbol's price history plus where it came from."""

    symbol: str
    frame: pd.DataFrame
    currency: str
    source: str  # "live" | "cache" | "sample"
    note: str | None = None

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def is_live(self) -> bool:
        return self.source in {"live", "cache"}

    @property
    def last_close(self) -> float:
        return float(self.frame["close"].iloc[-1])

    @property
    def last_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[-1])

    @property
    def first_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[0])

    def close(self) -> pd.Series:
        return self.frame["close"]

    def total_return_series(self) -> pd.Series:
        """Adjusted close if present, else close: the series returns are measured on."""

        column = "adj_close" if "adj_close" in self.frame else "close"
        return self.frame[column]


def offline_mode() -> bool:
    """True when the caller wants no network at all (tests, CI, a demo box)."""

    import os

    return os.environ.get("STOCKTREND_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #


def clean_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw OHLCV frame into something the rest of the package can trust.

    Steps: keep only the known columns, coerce to numeric, drop rows with no
    close, drop duplicate dates (keeping the last), sort oldest-first, drop
    non-positive prices, and give the index a name.
    """

    if frame is None or len(frame) == 0:
        raise DataError("no rows returned")

    out = frame.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    if "adj_close" not in out.columns and "adjclose" in out.columns:
        out = out.rename(columns={"adjclose": "adj_close"})

    missing = [c for c in ("open", "high", "low", "close") if c not in out.columns]
    if missing:
        raise DataError(f"missing required columns: {', '.join(missing)}")

    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    if "volume" not in out.columns:
        out["volume"] = 0.0

    out = out[OHLCV_COLUMNS]
    for column in OHLCV_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()
    out = out.dropna(subset=["close", "open", "high", "low"])
    out = out[out["close"] > 0]
    out["volume"] = out["volume"].fillna(0.0)
    out["adj_close"] = out["adj_close"].fillna(out["close"])
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    out.index.name = "date"
    return out.astype("float64")


# --------------------------------------------------------------------------- #
# Live fetching
# --------------------------------------------------------------------------- #


def _parse_chart_payload(payload: dict, symbol: str) -> tuple[pd.DataFrame, str]:
    """Turn a Yahoo chart JSON response into (frame, currency)."""

    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise DataError(str(chart["error"].get("description") or chart["error"]))
    results = chart.get("result") or []
    if not results:
        raise DataError("empty result")
    result = results[0]
    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    if not timestamps:
        raise DataError("no timestamps")

    quotes = (result.get("indicators") or {}).get("quote") or [{}]
    quote = quotes[0]
    adjclose = ((result.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")

    tz_name = meta.get("exchangeTimezoneName") or "UTC"
    index = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert(tz_name)
        .tz_localize(None)
        .normalize()
    )
    frame = pd.DataFrame(
        {
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "adj_close": adjclose if adjclose else quote.get("close"),
            "volume": quote.get("volume"),
        },
        index=index,
    )
    currency = meta.get("currency") or asset_meta(symbol).currency
    return frame, str(currency)


def fetch_live(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    *,
    timeout: float = 15.0,
    retries: int = 2,
) -> tuple[pd.DataFrame, str]:
    """Fetch one symbol from Yahoo's public chart endpoint.

    Raises `DataError` if every attempt fails, so callers can decide what to do.
    """

    params = {"range": period, "interval": interval, "includeAdjustedClose": "true"}
    url = YAHOO_CHART_URL.format(symbol=urllib.parse.quote(symbol))
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            response = requests.get(
                url,
                params=params,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=timeout,
            )
            if response.status_code == 429:
                raise DataError("rate limited by Yahoo Finance (HTTP 429)")
            if response.status_code >= 400:
                raise DataError(f"HTTP {response.status_code}")
            frame, currency = _parse_chart_payload(response.json(), symbol)
            return clean_ohlcv(frame), currency
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last_error = exc
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    raise DataError(f"{symbol}: {last_error}")


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #


def _cache_path(symbol: str, period: str, interval: str) -> Path:
    safe = symbol.replace("/", "-").replace("^", "IDX-").replace(".", "_")
    return CACHE_DIR / f"{safe}_{period}_{interval}.csv"


def _read_cache(symbol: str, period: str, interval: str, ttl_seconds: int) -> PriceData | None:
    path = _cache_path(symbol, period, interval)
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl_seconds:
        return None
    try:
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frame = clean_ohlcv(frame)
        return PriceData(symbol, frame, asset_meta(symbol).currency, "cache")
    except Exception:  # noqa: BLE001 - a corrupt cache file is just a miss
        return None


def _write_cache(symbol: str, period: str, interval: str, frame: pd.DataFrame) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(_cache_path(symbol, period, interval))
    except Exception:  # noqa: BLE001 - caching is best effort
        pass


def clear_cache() -> int:
    """Delete every cached file. Returns how many were removed."""

    if not CACHE_DIR.exists():
        return 0
    removed = 0
    for path in CACHE_DIR.glob("*.csv"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


# --------------------------------------------------------------------------- #
# Bundled sample
# --------------------------------------------------------------------------- #


def sample_filename(symbol: str) -> str:
    """Map a Yahoo symbol to its bundled CSV name (^NSEI -> NSEI.csv)."""

    return symbol.replace("^", "").replace(".", "_") + ".csv"


def sample_symbols() -> list[str]:
    """Symbols that have bundled sample data, in watchlist order."""

    if not SAMPLE_MANIFEST.exists():
        return []
    try:
        manifest = json.loads(SAMPLE_MANIFEST.read_text())
    except Exception:  # noqa: BLE001
        return []
    return list(manifest.get("symbols", {}))


def load_sample(symbol: str, period: str = "max") -> PriceData:
    """Load a symbol's bundled CSV. Raises `DataError` if it is not bundled."""

    path = SAMPLE_DIR / sample_filename(symbol)
    if not path.exists():
        raise DataError(f"{symbol} has no bundled sample")
    frame = pd.read_csv(path, index_col="Date", parse_dates=True)
    frame.columns = [c.strip().lower().replace(" ", "_") for c in frame.columns]
    frame = clean_ohlcv(frame)

    days = PERIOD_DAYS.get(period, PERIOD_DAYS["max"])
    if days < PERIOD_DAYS["max"]:
        cutoff = frame.index[-1] - pd.Timedelta(days=days)
        frame = frame[frame.index >= cutoff]

    return PriceData(
        symbol,
        frame,
        asset_meta(symbol).currency,
        "sample",
        note=f"bundled sample data (last bar {frame.index[-1].date()})",
    )


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def get_price_data(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    *,
    prefer_live: bool = True,
    cache_ttl: int = 600,
) -> PriceData:
    """Best available history for one symbol. Never raises for a fetch problem.

    Order of preference: fresh disk cache -> live Yahoo -> stale cache -> sample.
    The returned `note` says what happened when it was not a clean live fetch.
    """

    if not prefer_live or offline_mode():
        try:
            return load_sample(symbol, period)
        except DataError as exc:
            raise DataError(f"{symbol}: offline and {exc}") from exc

    cached = _read_cache(symbol, period, interval, cache_ttl)
    if cached is not None:
        return cached

    try:
        frame, currency = fetch_live(symbol, period, interval)
        _write_cache(symbol, period, interval, frame)
        return PriceData(symbol, frame, currency, "live")
    except Exception as exc:  # noqa: BLE001 - fall back, keep the reason
        reason = str(exc)[:160]

    stale = _read_cache(symbol, period, interval, ttl_seconds=10**9)
    if stale is not None:
        return PriceData(symbol, stale.frame, stale.currency, "cache", note=f"live fetch failed ({reason}); using cached data")

    try:
        sample = load_sample(symbol, period)
    except DataError:
        raise DataError(f"{symbol}: live fetch failed ({reason}) and no sample data is bundled") from None
    return PriceData(symbol, sample.frame, sample.currency, "sample", note=f"live fetch failed ({reason}); showing bundled sample")


def get_many(
    symbols: list[str] | tuple[str, ...],
    period: str = "2y",
    interval: str = "1d",
    *,
    prefer_live: bool = True,
    max_workers: int = 6,
) -> dict[str, PriceData]:
    """Fetch several symbols in parallel, isolating failures.

    A symbol that fails completely is simply absent from the result; the caller
    reports which ones are missing instead of the whole dashboard breaking.
    """

    unique = list(dict.fromkeys(symbols))
    if not unique:
        return {}

    def _one(symbol: str) -> tuple[str, PriceData | None]:
        try:
            return symbol, get_price_data(symbol, period, interval, prefer_live=prefer_live)
        except Exception:  # noqa: BLE001
            return symbol, None

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(unique)))) as pool:
        results = dict(pool.map(_one, unique))
    return {symbol: data for symbol, data in results.items() if data is not None}


def describe_sources(data: dict[str, PriceData]) -> str:
    """A short sentence for the UI: which symbols are live and which fell back."""

    if not data:
        return "No data available."
    live = [s for s, d in data.items() if d.is_live]
    sample = [s for s, d in data.items() if not d.is_live]
    parts = []
    if live:
        parts.append(f"{len(live)} of {len(data)} symbols loaded from Yahoo Finance")
    if sample:
        parts.append(f"{len(sample)} using bundled sample data ({', '.join(sample[:3])}{'...' if len(sample) > 3 else ''})")
    return "; ".join(parts) + "."


def last_updated(data: dict[str, PriceData]) -> str:
    """Human-readable timestamp of the newest bar across a set of symbols."""

    if not data:
        return "n/a"
    newest = max(d.last_date for d in data.values())
    return newest.strftime("%d %b %Y")


def now_utc() -> datetime:
    """Current UTC time (wrapped so tests can monkeypatch one place)."""

    return datetime.now(timezone.utc)


def trim_days(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    """Keep only the last `days` calendar days of a frame."""

    if frame.empty or days >= PERIOD_DAYS["max"]:
        return frame
    cutoff = frame.index[-1] - pd.Timedelta(days=days)
    return frame[frame.index >= cutoff]


def business_day_range(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """The frame's own index, used when aligning series for the portfolio view."""

    return pd.DatetimeIndex(frame.index)


__all__ = [
    "DataError",
    "PriceData",
    "clean_ohlcv",
    "fetch_live",
    "get_price_data",
    "get_many",
    "load_sample",
    "sample_symbols",
    "sample_filename",
    "describe_sources",
    "last_updated",
    "clear_cache",
    "offline_mode",
]
