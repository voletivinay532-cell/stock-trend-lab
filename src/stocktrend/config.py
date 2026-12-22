"""Static configuration: the default watchlist, asset metadata and UI defaults.

Everything a user is likely to want to change lives here rather than being
scattered through the app, so the watchlist can be edited in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# src/stocktrend/config.py -> src/stocktrend -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = Path(os.environ.get("STOCKTREND_DATA_DIR", PROJECT_ROOT / "data" / "sample"))
CACHE_DIR = Path(os.environ.get("STOCKTREND_CACHE_DIR", PROJECT_ROOT / ".cache"))
SAMPLE_MANIFEST = SAMPLE_DIR / "manifest.json"


@dataclass(frozen=True)
class AssetMeta:
    """Display metadata for one tradeable symbol."""

    symbol: str
    name: str
    currency: str
    kind: str  # index | equity | crypto


# Default watchlist: Indian market first (indices, then large caps), then crypto
# and two US names. Every one of these has bundled sample data, so the app and
# the tests work with no network at all.
ASSETS: dict[str, AssetMeta] = {
    "^NSEI": AssetMeta("^NSEI", "NIFTY 50", "INR", "index"),
    "^BSESN": AssetMeta("^BSESN", "SENSEX", "INR", "index"),
    "RELIANCE.NS": AssetMeta("RELIANCE.NS", "Reliance Industries", "INR", "equity"),
    "TCS.NS": AssetMeta("TCS.NS", "Tata Consultancy Services", "INR", "equity"),
    "HDFCBANK.NS": AssetMeta("HDFCBANK.NS", "HDFC Bank", "INR", "equity"),
    "INFY.NS": AssetMeta("INFY.NS", "Infosys", "INR", "equity"),
    "BTC-USD": AssetMeta("BTC-USD", "Bitcoin", "USD", "crypto"),
    "AAPL": AssetMeta("AAPL", "Apple", "USD", "equity"),
    "MSFT": AssetMeta("MSFT", "Microsoft", "USD", "equity"),
}

DEFAULT_WATCHLIST: tuple[str, ...] = tuple(ASSETS)

# Free-text tickers added by a user get sensible neutral defaults.
_UNKNOWN_CURRENCY = "USD"

PERIODS: tuple[str, ...] = ("1y", "2y", "3y", "5y", "max")
DEFAULT_PERIOD = "5y"
INTERVALS: tuple[str, ...] = ("1d", "1wk")
DEFAULT_INTERVAL = "1d"

# Calendar days covered by each period option, used to trim the bundled sample.
PERIOD_DAYS: dict[str, int] = {"1y": 365, "2y": 730, "3y": 1095, "5y": 1825, "max": 100_000}

TRADING_DAYS_PER_YEAR = 252
DEFAULT_COST_BPS = 10.0  # 0.10% per side; a round trip costs about 0.20%

CURRENCY_SYMBOLS: dict[str, str] = {"INR": "\u20b9", "USD": "$", "EUR": "\u20ac", "GBP": "\u00a3", "JPY": "\u00a5"}


def asset_meta(symbol: str) -> AssetMeta:
    """Metadata for a symbol, with neutral defaults for anything unlisted."""

    known = ASSETS.get(symbol)
    if known is not None:
        return known
    return AssetMeta(symbol, symbol, _UNKNOWN_CURRENCY, "equity")


def currency_symbol(currency: str) -> str:
    """A printable symbol for a currency code, or the code itself when unknown."""

    return CURRENCY_SYMBOLS.get(currency.upper(), f"{currency.upper()} ")


def format_money(value: float, currency: str, decimals: int = 2) -> str:
    """Format a price with its own currency, never assuming rupees."""

    if value is None or value != value:  # NaN
        return "n/a"
    return f"{currency_symbol(currency)}{value:,.{decimals}f}"
