# Stock Trend Lab

A stock market trend dashboard that shows the indicators, then makes the trading rule prove itself against buy-and-hold on the same data.

**Live demo:** [stock-trend-lab.streamlit.app](https://stock-trend-lab.streamlit.app/)

![tests](https://github.com/voletivinay532-cell/stock-trend-lab/actions/workflows/ci.yml/badge.svg)
![market insights](https://github.com/voletivinay532-cell/stock-trend-lab/actions/workflows/insights.yml/badge.svg)

![The dashboard: metric strip, candlesticks with moving averages and Bollinger bands, volume, RSI and MACD](assets/assets/assets/dashboard.png)

## Start with the honest part

Most indicator dashboards stop at the pretty chart. This one runs the signal as a mechanical
strategy and reports what it would actually have earned, with transaction costs and no look-ahead.
The result is a trade, not a win: less return, in exchange for a smaller worst fall.

SMA 50/200 crossover, long or cash, 10 bps per side, daily bars, 5 years to 22 Dec 2026, on the
data bundled in `data/sample/`. Buy-and-hold is the same asset over the same window.

| Asset | Strategy | Buy & hold | Edge | Sharpe | Buy & hold Sharpe | Max DD | Buy & hold DD | Trades | Win rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `^NSEI` | 20.6% | 49.2% | -28.5 | 0.47 | 0.66 | -17.1% | -16.5% | 3 | 67% |
| `^BSESN` | 16.2% | 44.4% | -28.2 | 0.38 | 0.61 | -18.9% | -16.6% | 3 | 67% |
| `RELIANCE.NS` | 7.3% | 15.3% | -8.0 | 0.17 | 0.24 | -20.0% | -27.2% | 4 | 50% |
| `TCS.NS` | 14.6% | -20.1% | **+34.7** | 0.28 | -0.08 | -14.4% | -53.4% | 2 | 50% |
| `HDFCBANK.NS` | 17.9% | 28.0% | -10.1 | 0.34 | 0.34 | -12.9% | -31.7% | 3 | 67% |
| `INFY.NS` | -35.0% | -29.9% | -5.0 | -0.54 | -0.14 | -42.7% | -48.2% | 4 | 0% |
| `BTC-USD` | 7.3% | -11.1% | **+18.4** | 0.18 | 0.17 | -63.8% | -68.9% | 5 | 60% |
| `AAPL` | 32.9% | 99.5% | -66.6 | 0.40 | 0.64 | -29.9% | -33.4% | 2 | 50% |
| `MSFT` | 13.4% | 43.5% | -30.1 | 0.23 | 0.40 | -39.4% | -37.0% | 4 | 25% |

Two halves of one result, and both are true:

- **On return, buy-and-hold won.** The rule averaged 10.6% against 24.3% for holding, and beat
  holding on 2 of the 9 assets. Over a mostly rising five years, sitting in cash through the good
  stretches costs more than it saves.
- **On drawdown, the rule won.** Its worst peak-to-trough fall was smaller on 6 of the 9 assets, and
  dramatically so where a trend really broke: TCS fell 53.4% if you held it against 14.4% for the
  rule, HDFC Bank 31.7% against 12.9%, Reliance 27.2% against 20.0%, Bitcoin 68.9% against 63.8%.
  It was worse on the three that never had a real trend to escape: NIFTY 50, SENSEX and Microsoft.

That is the trade, stated plainly: about fourteen points of average return given up, in exchange
for a smaller worst fall on six of the nine assets, by more than half on two of them (TCS and HDFC
Bank). Whether that is worth it depends on whether you would have sat through the fall.

All three rules, same data, same costs:

| Strategy | Assets it beat buy & hold | Average edge | Average Sharpe | Average max drawdown | Average trades |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMA crossover (trend following) | 2 of 9 | -13.7 pts | 0.21 | -28.8% | 3.3 |
| MACD with a trend filter | 3 of 9 | -14.3 pts | 0.12 | -18.8% | 33.9 |
| RSI mean reversion (buy the dip) | 5 of 9 | -0.8 pts | 0.34 | -25.1% | 7.2 |

The MACD rule trades ten times as often as the crossover, pays ten times the costs, and still ends
up behind. The dip-buyer comes closest to break-even, which is a warning about the sample rather
than a recommendation. Every number here is reproducible offline: run
`python scripts/generate_insights.py --offline --period 5y`.

## How the signals work

No jargon, three rules, each one line of maths:

- **SMA crossover.** Average the close over the last 50 bars and over the last 200. Hold the asset
  while the 50 is above the 200; sit in cash otherwise. It follows a trend instead of predicting one.
- **MACD with a trend filter.** MACD is the gap between a fast and a slow exponential average of
  price (12 and 26 bars), plus a 9-bar average of that gap. Hold while the gap is above its own
  average *and* price is above its 200-bar average. The second condition exists because MACD alone
  gives false starts in a flat market.
- **RSI mean reversion.** RSI compares recent gains to recent losses on a 0-100 scale (Wilder's
  14-bar version). Buy when it climbs back up through 30, sell once it reaches 65. This bets on
  the opposite of the crossover: that a stretched move snaps back.

Signals are computed from a bar's close and acted on at the *next* bar. Every change of position
pays the cost. Nothing is fitted: these are the textbook parameters, not ones chosen because they
looked good on this data.

## What is in the dashboard

- **Metric strip.** Last close in the asset's own currency, trend state from the 50/200 spread,
  RSI with its zone, one-year max drawdown, 21-day annualised volatility with its two-year
  percentile, and where price sits inside its 52-week range.
- **Chart tab.** Candlesticks with selectable SMAs, Bollinger bands, volume, RSI and MACD panels,
  and a drawdown chart underneath, all on one shared time axis.
- **Backtest tab.** Six metric cards against buy-and-hold, a plain verdict sentence, the equity
  curves, the same rule run across the whole watchlist in one table, and a trade log with dates and
  per-trade returns.
- **Portfolio tab.** Set weights, see the blended equity curve, the correlation heatmap and each
  asset's contribution. Weights rebalance every bar; returns are blended in percentage terms so
  rupee and dollar assets can sit together.
- **Insights tab.** A plain-English read of every asset plus a downloadable markdown file, the same
  one the scheduled Action commits.
- **Data tab.** The cleaned OHLCV table and a CSV download.

Currencies are never faked. An Indian index shows `₹`, a US stock shows `$`, and the portfolio view
works in percentage returns rather than pretending everything is in one currency.

## Running it locally

```bash
git clone https://github.com/voletivinay532-cell/stock-trend-lab.git
cd stock-trend-lab
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

No network? The repo ships six years of daily history for all nine default symbols:

```bash
STOCKTREND_OFFLINE=1 streamlit run app.py
```

The app tries Yahoo Finance first, caches responses for ten minutes in `.cache/`, and falls back to
the bundled sample with a visible note when the network or the API fails. One broken symbol never
takes the page down; it is dropped from the views with a warning.

## Docker

```bash
docker build -t stock-trend-lab .
docker run -p 8501:8501 stock-trend-lab
```

The image runs as a non-root user and has a health check on `/_stcore/health`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

64 tests, all offline, covering the parts that are easy to get quietly wrong:

- indicator maths against hand-calculated values (a known SMA, a known RSI of 85.71, ATR on a
  constant range, drawdown of -25%);
- signal causality: changing the last 30 bars must not change any earlier position;
- the backtest engine: always-long with zero costs must equal buy-and-hold exactly, costs must
  reduce the result, a signal that fires on a jump bar must earn nothing from that jump, and the
  trade log must match the position changes;
- data cleaning: unsorted, duplicated, string-typed and incomplete rows;
- fallback behaviour: a simulated Yahoo outage must land on the sample with a note;
- the Streamlit app itself, run headless through Streamlit's own test harness.

CI runs the suite on Python 3.11 and 3.12 on every push, and also rebuilds `INSIGHTS.md` offline to
prove the report script works with no network.

## Automation

`.github/workflows/insights.yml` regenerates `INSIGHTS.md` on weekdays at 03:30 UTC (09:00 IST),
and commits it only when the content changed. The commit message is written by
`scripts/generate_insights.py`, not typed into the workflow, so the file and the message always
agree. Run it by hand with the "market insights" workflow's *Run workflow* button.

## Project layout

```
app.py                      Streamlit dashboard
src/stocktrend/data.py      Yahoo Finance fetch, disk cache, cleaning, sample fallback
src/stocktrend/indicators.py  SMA, EMA, RSI, MACD, Bollinger, ATR, drawdown, volatility
src/stocktrend/signals.py   the three rules, as long/flat position series
src/stocktrend/backtest.py  costs, no look-ahead, metrics, trade log
src/stocktrend/portfolio.py weights, blended returns, correlation
src/stocktrend/insights.py  rule-based plain-English reads
src/stocktrend/report.py    INSIGHTS.md and its commit message
scripts/generate_insights.py  the scheduled job's entry point
tests/                      pytest, offline
data/sample/                six years of daily bars for the default watchlist
```

## Limits, stated plainly

- **Long-only, all-in, one asset.** No shorting, no leverage, no position sizing, no risk parity.
  A real strategy would size positions and would pay more than 10 bps in impact on Indian mid-caps.
- **Costs are a flat 10 bps per side.** No slippage model, no borrow costs, no taxes. Indian equity
  delivery trades also carry STT and stamp duty, which this ignores.
- **Daily closes only.** Signals act on the next close, not intraday. A real system would act on the
  open and would see the gap.
- **Adjusted closes.** Splits and dividends are handled, so returns are total-return-ish, but the
  adjustment itself comes from Yahoo and can be revised.
- **Three rules, textbook parameters, no optimisation.** That is deliberate: parameter search on
  nine assets would overfit and the numbers would stop meaning anything. It also means these
  results say nothing about the same rule with different settings.
- **Five years is one regime.** Mostly a bull market with two sharp corrections. A rule that looks
  bad here can look great across a decade that includes a long bear market, and vice versa.
- **The bundled sample ends 22 Dec 2026.** Re-run the script to refresh it; the live app fetches
  current data when Yahoo answers.
- **Indicators describe the past.** RSI, MACD and moving averages are arithmetic on old prices, not
  forecasts.

Not financial advice. This is a tool for looking at price history carefully, and the backtest is
there to show you what a rule costs as much as what it earns.
