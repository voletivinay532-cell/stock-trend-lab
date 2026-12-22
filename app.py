"""Stock Trend Lab: a stock market trend analysis dashboard with a backtest you can check.

Run locally:  streamlit run app.py
Offline:      STOCKTREND_OFFLINE=1 streamlit run app.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stocktrend import backtest, data, indicators, insights, portfolio, signals
from stocktrend.config import (
    ASSETS,
    DEFAULT_COST_BPS,
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    DEFAULT_WATCHLIST,
    INTERVALS,
    PERIODS,
    asset_meta,
    currency_symbol,
    format_money,
)
from stocktrend.report import build_markdown, watchlist_table

st.set_page_config(
    page_title="Stock Trend Lab",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #

ACCENT = "#22d3ee"
ACCENT_SOFT = "rgba(34, 211, 238, 0.16)"
UP = "#34d399"
DOWN = "#f87171"
MUTED = "#94a3b8"
GRID = "rgba(148, 163, 184, 0.12)"

st.markdown(
    f"""
    <style>
      .stApp {{ background: radial-gradient(1200px 600px at 20% -10%, #16233a 0%, #0b1220 45%, #070b14 100%); }}
      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
      h1, h2, h3 {{ letter-spacing: -0.02em; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 0.35rem; }}
      .stTabs [data-baseweb="tab"] {{
          background: rgba(148, 163, 184, 0.08); border-radius: 10px; padding: 0.45rem 1rem; font-weight: 600;
      }}
      .stTabs [aria-selected="true"] {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
      div[data-testid="stMetric"] {{
          background: linear-gradient(180deg, rgba(148,163,184,0.10) 0%, rgba(148,163,184,0.04) 100%);
          border: 1px solid rgba(148,163,184,0.16); border-radius: 14px; padding: 0.85rem 1rem;
      }}
      div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.72rem; letter-spacing: 0.03em; text-transform: uppercase; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.45rem; line-height: 1.2; }}
      div[data-testid="stMetricDelta"] {{ font-size: 0.74rem; }}
      div[data-testid="stMetricDelta"] > div {{ white-space: normal; }}
      [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none; }}
      section[data-testid="stSidebar"] {{ background: #0a1120; border-right: 1px solid rgba(148,163,184,0.12); }}
      .lab-note {{ color: {MUTED}; font-size: 0.82rem; }}
      .lab-pill {{
          display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.72rem;
          font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
          background: {ACCENT_SOFT}; color: {ACCENT}; margin-right: 0.4rem;
      }}
      .lab-card {{
          background: rgba(148,163,184,0.07); border: 1px solid rgba(148,163,184,0.14);
          border-radius: 14px; padding: 1rem 1.1rem; margin-bottom: 0.7rem;
      }}
      .lab-card h4 {{ margin: 0 0 0.35rem 0; font-size: 1rem; }}
      .lab-verdict {{ font-size: 1rem; line-height: 1.55; }}
      footer, #MainMenu {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached data work
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=600, show_spinner=False)
def load_prices(symbols: tuple[str, ...], period: str, interval: str, prefer_live: bool) -> dict[str, data.PriceData]:
    """Fetch every symbol once per cache window. Failures come back as sample data with a note."""

    return data.get_many(list(symbols), period=period, interval=interval, prefer_live=prefer_live)


@st.cache_data(ttl=600, show_spinner=False)
def backtest_watchlist(
    symbols: tuple[str, ...],
    period: str,
    interval: str,
    prefer_live: bool,
    strategy: str,
    params: dict[str, float],
    cost_bps: float,
) -> dict[str, dict]:
    """Backtest the same rule across the watchlist, returning plain picklable pieces."""

    prices = load_prices(symbols, period, interval, prefer_live)
    out: dict[str, dict] = {}
    for symbol, price_data in prices.items():
        try:
            positions = signals.positions_for(strategy, price_data.close(), **params)
            result = backtest.run_backtest(
                price_data.total_return_series(),
                positions,
                symbol=symbol,
                strategy_key=strategy,
                params=params,
                cost_bps=cost_bps,
            )
        except Exception:  # noqa: BLE001 - thin history: skip this symbol only
            continue
        out[symbol] = {
            "equity": result.equity,
            "benchmark": result.benchmark,
            "positions": result.positions,
            "metrics": result.strategy_metrics,
            "bench_metrics": result.benchmark_metrics,
            "trades": result.trades,
            "verdict": result.verdict(),
            "first_date": price_data.first_date,
            "last_date": price_data.last_date,
            "currency": price_data.currency,
        }
    return out


# --------------------------------------------------------------------------- #
# Chart helpers
# --------------------------------------------------------------------------- #


def _rangebreaks(index: pd.DatetimeIndex) -> list[dict]:
    """Hide weekends for assets that do not trade on them (crypto keeps all days)."""

    if len(index) < 10:
        return []
    weekend = index[index.dayofweek >= 5]
    return [] if len(weekend) > len(index) * 0.1 else [dict(bounds=["sat", "mon"])]


def _base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=8, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#cbd5e1"),
    )
    fig.update_xaxes(showgrid=False, rangeslider_visible=False, showspikes=True, spikethickness=1, spikecolor=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def price_figure(
    frame: pd.DataFrame,
    symbol: str,
    currency: str,
    *,
    sma_windows: list[int],
    show_bollinger: bool,
    show_volume: bool,
    show_rsi: bool,
    show_macd: bool,
) -> go.Figure:
    """Candlestick with overlays, plus volume / RSI / MACD panels underneath."""

    enriched = indicators.add_indicators(frame, sma_windows=tuple(sma_windows) or (50, 200))
    rows = 1 + int(show_volume) + int(show_rsi) + int(show_macd)
    heights = {1: [1.0], 2: [0.78, 0.22], 3: [0.66, 0.16, 0.18], 4: [0.56, 0.14, 0.15, 0.15]}[rows]

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=heights)
    prefix = currency_symbol(currency)

    fig.add_trace(
        go.Candlestick(
            x=enriched.index,
            open=enriched["open"],
            high=enriched["high"],
            low=enriched["low"],
            close=enriched["close"],
            name="Price",
            increasing_line_color=UP,
            decreasing_line_color=DOWN,
            increasing_fillcolor=UP,
            decreasing_fillcolor=DOWN,
            line=dict(width=1),
        ),
        row=1,
        col=1,
    )

    palette = ["#38bdf8", "#f59e0b", "#a78bfa", "#f472b6"]
    for color, window in zip(palette, sma_windows):
        column = f"sma_{window}"
        if column in enriched:
            fig.add_trace(
                go.Scatter(
                    x=enriched.index,
                    y=enriched[column],
                    name=f"SMA {window}",
                    line=dict(color=color, width=1.4),
                    hovertemplate=f"SMA {window}: %{{y:,.2f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    if show_bollinger:
        fig.add_trace(
            go.Scatter(x=enriched.index, y=enriched["bb_upper"], name="Bollinger upper",
                       line=dict(color="rgba(148,163,184,0.55)", width=1, dash="dot"),
                       hovertemplate="Upper: %{y:,.2f}<extra></extra>"),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=enriched.index, y=enriched["bb_lower"], name="Bollinger lower",
                       line=dict(color="rgba(148,163,184,0.55)", width=1, dash="dot"),
                       fill="tonexty", fillcolor="rgba(148,163,184,0.07)",
                       hovertemplate="Lower: %{y:,.2f}<extra></extra>"),
            row=1, col=1,
        )

    row = 2
    if show_volume:
        colors = np.where(enriched["close"] >= enriched["open"], UP, DOWN)
        fig.add_trace(
            go.Bar(x=enriched.index, y=enriched["volume"], name="Volume",
                   marker_color=colors, marker_line_width=0, opacity=0.65,
                   hovertemplate="Volume: %{y:,.0f}<extra></extra>"),
            row=row, col=1,
        )

        row += 1

    if show_rsi:
        fig.add_trace(
            go.Scatter(x=enriched.index, y=enriched["rsi"], name="RSI(14)",
                       line=dict(color="#c084fc", width=1.4), hovertemplate="RSI: %{y:.0f}<extra></extra>"),
            row=row, col=1,
        )
        for level, color in ((70, DOWN), (30, UP)):
            fig.add_hline(y=level, line=dict(color=color, width=1, dash="dot"), opacity=0.5, row=row, col=1)
        fig.update_yaxes(range=[0, 100], row=row, col=1)
        row += 1

    if show_macd:
        colors = np.where(enriched["macd_hist"] >= 0, UP, DOWN)
        fig.add_trace(
            go.Bar(x=enriched.index, y=enriched["macd_hist"], name="MACD hist",
                   marker_color=colors, marker_line_width=0, opacity=0.5,
                   hovertemplate="Hist: %{y:,.2f}<extra></extra>"),
            row=row, col=1,
        )
        fig.add_trace(
            go.Scatter(x=enriched.index, y=enriched["macd"], name="MACD",
                       line=dict(color="#38bdf8", width=1.3), hovertemplate="MACD: %{y:,.2f}<extra></extra>"),
            row=row, col=1,
        )
        fig.add_trace(
            go.Scatter(x=enriched.index, y=enriched["macd_signal"], name="Signal",
                       line=dict(color="#f59e0b", width=1.1, dash="dot"),
                       hovertemplate="Signal: %{y:,.2f}<extra></extra>"),
            row=row, col=1,
        )


    fig.update_layout(yaxis_title=f"Price ({prefix.strip()})")
    _base_layout(fig, height=560 if rows <= 2 else 660)
    fig.update_xaxes(rangebreaks=_rangebreaks(enriched.index))
    return fig


def equity_figure(results: dict[str, dict], symbol: str, label: str) -> go.Figure:
    """Strategy equity curve against buy-and-hold, both starting at 1."""

    item = results[symbol]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=item["benchmark"].index, y=item["benchmark"], name="Buy & hold",
                   line=dict(color=MUTED, width=1.6), hovertemplate="Buy & hold: %{y:.3f}x<extra></extra>")
    )
    fig.add_trace(
        go.Scatter(x=item["equity"].index, y=item["equity"], name=label,
                   line=dict(color=ACCENT, width=2.2), fill="tozeroy", fillcolor=ACCENT_SOFT,
                   hovertemplate=f"{label}: %{{y:.3f}}x<extra></extra>")
    )
    fig.add_hline(y=1.0, line=dict(color="rgba(148,163,184,0.4)", width=1, dash="dot"))
    _base_layout(fig, height=380)
    low = float(min(item["equity"].min(), item["benchmark"].min()))
    high = float(max(item["equity"].max(), item["benchmark"].max()))
    pad = max((high - low) * 0.08, 0.01)
    fig.update_yaxes(range=[low - pad, high + pad])
    fig.update_yaxes(title_text="Equity multiple")
    fig.update_xaxes(rangebreaks=_rangebreaks(item["equity"].index))
    return fig


def drawdown_figure(frame: pd.DataFrame, symbol: str) -> go.Figure:
    dd = indicators.drawdown(frame["close"]) * 100
    fig = go.Figure(
        go.Scatter(x=dd.index, y=dd, name="Drawdown", line=dict(color=DOWN, width=1.4),
                   fill="tozeroy", fillcolor="rgba(248,113,113,0.18)",
                   hovertemplate="Drawdown: %{y:.1f}%<extra></extra>")
    )
    _base_layout(fig, height=240)
    fig.update_yaxes(title_text="%")
    fig.update_xaxes(rangebreaks=_rangebreaks(frame.index))
    return fig


def correlation_figure(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(),
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr.to_numpy(), 2),
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(thickness=10, len=0.8),
        )
    )
    _base_layout(fig, height=420)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=False, tickangle=-30)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def portfolio_figure(equity: pd.Series, label: str) -> go.Figure:
    fig = go.Figure(
        go.Scatter(x=equity.index, y=equity, name=label, line=dict(color=UP, width=2.2),
                   fill="tozeroy", fillcolor="rgba(52,211,153,0.12)",
                   hovertemplate="Portfolio: %{y:.3f}x<extra></extra>")
    )
    fig.add_hline(y=1.0, line=dict(color="rgba(148,163,184,0.4)", width=1, dash="dot"))
    _base_layout(fig, height=360)
    pad = max((float(equity.max()) - float(equity.min())) * 0.1, 0.01)
    fig.update_yaxes(range=[float(equity.min()) - pad, float(equity.max()) + pad])
    fig.update_yaxes(title_text="Equity multiple")
    fig.update_xaxes(rangebreaks=_rangebreaks(equity.index))
    return fig


def chart(fig: go.Figure, *, key: str | None = None) -> None:
    """Render a plotly figure full width without the toolbar clutter."""

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("## Stock Trend Lab")
    st.markdown('<p class="lab-note">Trend, momentum and an honest backtest over Yahoo Finance data.</p>', unsafe_allow_html=True)

    st.markdown("#### Data")
    source_choice = st.radio(
        "Source",
        options=("Live (Yahoo Finance)", "Bundled sample (offline)"),
        index=0,
        help="Live data falls back to the bundled sample automatically if Yahoo is unreachable.",
        label_visibility="collapsed",
    )
    prefer_live = source_choice.startswith("Live")
    col_a, col_b = st.columns(2)
    period = col_a.selectbox("Period", PERIODS, index=PERIODS.index(DEFAULT_PERIOD))
    interval = col_b.selectbox("Interval", INTERVALS, index=INTERVALS.index(DEFAULT_INTERVAL))
    if st.button("Refresh data", width="stretch"):
        data.clear_cache()
        st.cache_data.clear()

    watchlist_pool = list(dict.fromkeys([*ASSETS, *data.sample_symbols()]))
    watchlist = st.multiselect(
        "Watchlist",
        options=watchlist_pool,
        default=[s for s in DEFAULT_WATCHLIST if s in watchlist_pool],
        help="Used for the backtest table, the portfolio and the insights page.",
    )
    if not watchlist:
        watchlist = ["^NSEI"]

    primary = st.selectbox("Chart symbol", options=watchlist, index=0)

    st.markdown("#### Indicators")
    sma_windows = st.multiselect("Moving averages", options=[20, 50, 100, 200], default=[50, 200])
    show_bollinger = st.toggle("Bollinger bands", value=True)
    show_volume = st.toggle("Volume panel", value=True)
    show_rsi = st.toggle("RSI panel", value=True)
    show_macd = st.toggle("MACD panel", value=True)

    st.markdown("#### Strategy")
    strategy_key = st.selectbox(
        "Rule",
        options=list(signals.STRATEGIES),
        format_func=lambda k: signals.STRATEGIES[k].label,
        index=list(signals.STRATEGIES).index(signals.DEFAULT_STRATEGY),
    )
    strategy = signals.STRATEGIES[strategy_key]
    params: dict[str, float] = {}
    for spec in strategy.params:
        params[spec.name] = st.slider(
            spec.label,
            min_value=type(spec.default)(spec.minimum),
            max_value=type(spec.default)(spec.maximum),
            value=type(spec.default)(spec.default),
            step=type(spec.default)(spec.step),
            help=spec.help,
        )
    cost_bps = st.slider("Cost per trade (bps)", 0, 50, int(DEFAULT_COST_BPS), 1,
                         help="Charged on every change of position. 10 bps = 0.10% of the traded value.")

    st.markdown("---")
    st.markdown('<p class="lab-note">Educational tool. Not investment advice.</p>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #

with st.spinner("Loading price history..."):
    prices = load_prices(tuple(watchlist), period, interval, prefer_live)

if not prices:
    st.error(
        "No price data could be loaded for the selected symbols. "
        "Try the bundled sample source, or refresh."
    )
    st.stop()

if primary not in prices:
    primary = next(iter(prices))

missing = [s for s in watchlist if s not in prices]
for symbol in missing:
    st.warning(f"`{symbol}` returned no usable data, so it is left out of every view below.", icon="⚠️")

primary_data = prices[primary]
primary_insight = insights.analyse(primary_data)
meta = asset_meta(primary)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

source_flags = [f"{'live' if d.is_live else 'sample'}" for d in prices.values()]
live_count = sum(1 for d in prices.values() if d.is_live)

st.markdown(
    f"""
    <h1 style="margin-bottom:0.2rem;">Stock Trend Lab</h1>
    <p class="lab-note" style="margin-top:0;">
      <span class="lab-pill">{meta.name}</span>
      <span class="lab-pill">{primary}</span>
      <span class="lab-pill">{period} · {interval}</span>
      Last bar {primary_data.last_date.strftime('%d %b %Y')} · {live_count}/{len(prices)} symbols live
    </p>
    """,
    unsafe_allow_html=True,
)

if not prefer_live:
    st.info(
        "You picked the bundled sample, so nothing here touches the network. "
        f"It is real daily history up to {data.last_updated(prices)}, shipped in `data/sample/` "
        "so the app, the tests and CI all work offline.",
        icon="📦",
    )
elif live_count < len(prices):
    fallback = [s for s, d in prices.items() if not d.is_live]
    st.info(
        f"Yahoo Finance did not answer for {', '.join(fallback[:4])}"
        f"{'...' if len(fallback) > 4 else ''}. Those symbols are showing the bundled sample "
        f"shipped with this repo, so every number below is still reproducible, just not live.",
        icon="ℹ️",
    )

# --------------------------------------------------------------------------- #
# Metric cards
# --------------------------------------------------------------------------- #

one_year = primary_data.frame.tail(252)
max_dd_1y = indicators.max_drawdown(one_year["close"])
vol_21 = indicators.rolling_volatility(primary_data.frame["close"], 21).dropna()
vol_now = float(vol_21.iloc[-1]) if len(vol_21) else float("nan")
trend_fast = indicators.sma(primary_data.frame["close"], 50).iloc[-1]
trend_slow = indicators.sma(primary_data.frame["close"], 200).iloc[-1] if len(primary_data.frame) >= 200 else float("nan")
spread = (trend_fast / trend_slow - 1) * 100 if np.isfinite(trend_slow) else float("nan")

cards = st.columns(6)
cards[0].metric(
    "Last close",
    format_money(primary_insight.last_close, primary_insight.currency),
    f"{primary_insight.change_1d * 100:+.2f}% today" if np.isfinite(primary_insight.change_1d) else None,
)
cards[1].metric(
    "Trend (50 vs 200)",
    primary_insight.trend.title(),
    f"{spread:+.1f}% spread" if np.isfinite(spread) else None,
)
cards[2].metric(
    "RSI (14)",
    f"{primary_insight.rsi:,.0f}",
    primary_insight.rsi_zone,
    delta_color="off",
)
cards[3].metric(
    "Max drawdown (1y)",
    f"{max_dd_1y * 100:,.1f}%" if np.isfinite(max_dd_1y) else "n/a",
    f"{primary_insight.drawdown_from_high * 100:,.1f}% from high",
)
cards[4].metric(
    "Volatility (21d)",
    f"{vol_now * 100:,.0f}%" if np.isfinite(vol_now) else "n/a",
    f"{primary_insight.volatility_percentile * 100:,.0f}th pct of 2y",
    delta_color="off",
)
cards[5].metric(
    "52-week position",
    f"{primary_insight.range_position * 100:,.0f}%",
    "of 52w range",
    delta_color="off",
    help=(
        f"Low {format_money(primary_insight.low_52w, primary_insight.currency)} to "
        f"high {format_money(primary_insight.high_52w, primary_insight.currency)} over the last year."
    ),
)

st.write("")

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

tab_chart, tab_backtest, tab_portfolio, tab_insights, tab_data = st.tabs(
    ["Chart", "Backtest", "Portfolio", "Insights", "Data & export"]
)

with tab_chart:
    st.markdown(f"#### {meta.name} · {primary}")
    chart(
        price_figure(
            primary_data.frame,
            primary,
            primary_data.currency,
            sma_windows=sma_windows,
            show_bollinger=show_bollinger,
            show_volume=show_volume,
            show_rsi=show_rsi,
            show_macd=show_macd,
        ),
        key="price",
    )
    left, right = st.columns([2, 1])
    with left:
        st.markdown("#### Drawdown from the running high")
        chart(drawdown_figure(primary_data.frame, primary), key="dd")
    with right:
        st.markdown('<div class="lab-card">', unsafe_allow_html=True)
        st.markdown(f"#### What the chart says about {primary}")
        for line in primary_insight.lines:
            st.markdown(f"- {line}")
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            f"Source: {'Yahoo Finance' if primary_data.is_live else 'bundled sample'} · "
            f"{len(primary_data)} bars · {primary_data.first_date:%d %b %Y} to {primary_data.last_date:%d %b %Y}"
        )

with tab_backtest:
    st.markdown(f"#### {strategy.label}")
    st.caption(strategy.summary)

    with st.spinner("Running the backtest across the watchlist..."):
        results = backtest_watchlist(
            tuple(prices), period, interval, prefer_live, strategy_key, params, float(cost_bps)
        )

    if primary not in results:
        st.warning("Not enough history to backtest the selected symbol.")
    else:
        current = results[primary]
        metrics = current["metrics"]
        bench = current["bench_metrics"]

        m = st.columns(6)
        m[0].metric("Strategy return", backtest.format_metric("total_return", metrics["total_return"]),
                    f"{backtest.format_metric('total_return', bench['total_return'])} buy & hold")
        m[1].metric("CAGR", backtest.format_metric("cagr", metrics["cagr"]),
                    f"{backtest.format_metric('cagr', bench['cagr'])} buy & hold")
        m[2].metric("Sharpe", backtest.format_metric("sharpe", metrics["sharpe"]),
                    f"{backtest.format_metric('sharpe', bench['sharpe'])} buy & hold")
        m[3].metric("Max drawdown", backtest.format_metric("max_drawdown", metrics["max_drawdown"]),
                    f"{backtest.format_metric('max_drawdown', bench['max_drawdown'])} buy & hold")
        m[4].metric("Trades", backtest.format_metric("trades", metrics["trades"]),
                    f"{backtest.format_metric('win_rate', metrics['win_rate'])} win rate")
        m[5].metric("Time in market", backtest.format_metric("exposure", metrics["exposure"]),
                    f"{backtest.format_metric('avg_hold_bars', metrics['avg_hold_bars'])} bars avg hold")

        st.markdown(
            f'<div class="lab-card lab-verdict"><strong>Verdict:</strong> {current["verdict"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Growth of 1 unit: the rule against buy-and-hold")
        chart(equity_figure(results, primary, strategy.label), key="equity")

        table = backtest.metrics_table_from_metrics(
            {symbol: (r["metrics"], r["bench_metrics"]) for symbol, r in results.items()}
        )
        display = table.copy()
        for column in ["Strategy return", "Buy & hold return", "Edge", "Strategy CAGR", "Buy & hold CAGR",
                       "Strategy max DD", "Buy & hold max DD", "Win rate", "Time in market"]:
            display[column] = (display[column] * 100).round(1)
        display["Strategy Sharpe"] = display["Strategy Sharpe"].round(2)
        display["Buy & hold Sharpe"] = display["Buy & hold Sharpe"].round(2)
        st.markdown("#### The same rule on every symbol")
        st.dataframe(
            display.style.format({
                "Strategy return": "{:.1f}%", "Buy & hold return": "{:.1f}%", "Edge": "{:+.1f}%",
                "Strategy CAGR": "{:.1f}%", "Buy & hold CAGR": "{:.1f}%",
                "Strategy Sharpe": "{:.2f}", "Buy & hold Sharpe": "{:.2f}",
                "Strategy max DD": "{:.1f}%", "Buy & hold max DD": "{:.1f}%",
                "Win rate": "{:.0f}%", "Time in market": "{:.0f}%", "Trades": "{:.0f}",
            }),
            width="stretch",
            hide_index=True,
        )

        edges = table["Edge"].dropna()
        if len(edges):
            wins = int((edges > 0).sum())
            st.caption(
                f"The rule beat buy-and-hold on {wins} of {len(edges)} symbols "
                f"(average edge {edges.mean() * 100:+.1f} points). "
                "Parameters are the defaults, not fitted to this data, and costs are charged on every switch."
            )

        with st.expander("Trade log for the selected symbol"):
            trades = current["trades"].copy()
            if trades.empty:
                st.caption("No completed trades in this window.")
            else:
                trades["return_pct"] = (trades["return_pct"] * 100).round(2)
                trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.date
                trades["exit_date"] = pd.to_datetime(trades["exit_date"]).dt.date
                st.dataframe(
                    trades.rename(columns={"return_pct": "Return %", "bars": "Bars", "open": "Still open"}),
                    width="stretch",
                    hide_index=True,
                )
                st.caption("Returns are net of the cost charged on entry and exit.")

with tab_portfolio:
    st.markdown("#### Build a portfolio")
    st.caption("Weights are normalised to 100% and rebalanced every bar. Returns are blended in percentage terms, so assets in different currencies can sit together.")

    available = [s for s in watchlist if s in prices]
    if len(available) < 2:
        st.info("Pick at least two symbols in the sidebar watchlist to build a portfolio.")
    else:
        weight_columns = st.columns(min(len(available), 5))
        weights: dict[str, float] = {}
        for index, symbol in enumerate(available):
            weights[symbol] = weight_columns[index % len(weight_columns)].number_input(
                f"{symbol} weight", min_value=0.0, max_value=100.0, value=round(100 / len(available), 1),
                step=5.0, key=f"weight_{symbol}",
            )

        total_weight = sum(weights.values())
        if total_weight <= 0:
            st.warning("Give at least one symbol a weight above zero.")
        else:
            result = portfolio.build_portfolio({s: prices[s] for s in available}, weights)
            normalised = ", ".join(f"{s} {w * 100:.0f}%" for s, w in result.weights.items())
            st.caption(f"Normalised weights: {normalised} (entered total {total_weight:.0f}).")

            cols = st.columns(4)
            cols[0].metric("Blended return", f"{result.total_return * 100:,.1f}%")
            blended_vol = result.returns.std(ddof=1) * np.sqrt(252)
            cols[1].metric("Annualised volatility", f"{blended_vol * 100:,.1f}%")
            cols[2].metric("Worst drawdown", f"{indicators.max_drawdown(result.equity) * 100:,.1f}%")
            score = portfolio.diversification_score(result.correlation)
            cols[3].metric(
                "Average correlation",
                f"{score:.2f}" if np.isfinite(score) else "n/a",
                help="Average pairwise correlation of daily returns. Lower means the holdings move independently, which is the point of a portfolio.",
            )

            st.markdown("#### Blended portfolio growth of 1 unit")
            chart(portfolio_figure(result.equity, "Blended portfolio"), key="portfolio")

            left, right = st.columns([3, 2])
            with left:
                st.markdown("#### Correlation of daily returns")
                chart(correlation_figure(result.correlation), key="corr")
            with right:
                st.markdown("#### Per-asset contribution")
                per_asset = result.per_asset.copy()
                per_asset["Weight"] = (per_asset["Weight"] * 100).round(0)
                per_asset["Total return"] = (per_asset["Total return"] * 100).round(1)
                per_asset["Annualised volatility"] = (per_asset["Annualised volatility"] * 100).round(1)
                st.dataframe(
                    per_asset.style.format({"Weight": "{:.0f}%", "Total return": "{:.1f}%", "Annualised volatility": "{:.1f}%"}),
                    width="stretch",
                )
                st.caption("Pairs near 1.0 move together, so holding both adds little diversification.")

with tab_insights:
    st.markdown("#### Plain-English read of the watchlist")
    all_insights = insights.analyse_many(prices)
    if not all_insights:
        st.warning("Not enough history to produce insights for the selected symbols.")
    else:
        overview = watchlist_table(all_insights)
        st.dataframe(
            overview.style.format({
                "1 day": "{:+.1%}", "1 week": "{:+.1%}", "1 month": "{:+.1%}",
                "RSI(14)": "{:.0f}", "vs 52w high": "{:.1%}",
            }),
            width="stretch",
            hide_index=True,
        )

        st.markdown(f"#### {primary_insight.name} in a sentence")
        st.markdown(
            f'<div class="lab-card lab-verdict">{primary_insight.headline()}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("The full read for the selected symbol"):
            for line in primary_insight.lines[1:]:
                st.markdown(f"- {line}")

        markdown = build_markdown(
            all_insights,
            {},
            generated_at=datetime.now(timezone.utc),
            strategy_label=signals.STRATEGIES[strategy_key].label,
            cost_bps=float(cost_bps),
            data_note=f"{live_count} of {len(prices)} symbols live from Yahoo Finance; the rest from the bundled sample.",
        )
        st.download_button(
            "Download these insights as markdown",
            data=markdown,
            file_name="INSIGHTS.md",
            mime="text/markdown",
            width="content",
        )
        st.caption("The same file is regenerated and committed by the scheduled GitHub Action.")

with tab_data:
    st.markdown("#### Price data")
    st.caption(
        "Adjusted close is used for every return calculation, so splits and dividends do not create fake moves."
    )
    frame_out = primary_data.frame.copy()
    frame_out.index = frame_out.index.strftime("%Y-%m-%d")
    frame_out.index.name = "Date"
    st.dataframe(frame_out.tail(250).iloc[::-1], width="stretch", height=420)
    csv_bytes = primary_data.frame.to_csv().encode("utf-8")
    st.download_button(
        f"Download {primary} price history (CSV)",
        data=csv_bytes,
        file_name=f"{data.sample_filename(primary).replace('.csv', '')}_{period}_{interval}.csv",
        mime="text/csv",
    )
    st.caption(data.describe_sources(prices))

st.markdown(
    '<p class="lab-note" style="margin-top:2rem;">Built by Vinay Voleti. '
    "Indicators and backtests are computed from public price history. "
    "This is not financial advice.</p>",
    unsafe_allow_html=True,
)
