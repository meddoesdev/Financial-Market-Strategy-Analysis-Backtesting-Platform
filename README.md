# Financial Market Strategy Analysis & Backtesting

An end-to-end Python research project analyzing historical S&P 500 data, developing and
backtesting two interpretable technical strategies, and evaluating them with risk-adjusted
performance metrics, out-of-sample validation, and market regime analysis.

**This is a student portfolio project demonstrating research and analytical process — not a
live trading system, and not a claim of investment skill or profitability.** All results are
historical simulations on a fixed, verified historical dataset.

---

## Objective

Built to demonstrate, with reproducible evidence rather than assertion, the ability to:
- work with real financial time-series data and handle its imperfections honestly
- explore market behavior and form testable hypotheses
- build and backtest simple, interpretable trading strategies without look-ahead bias
- evaluate strategies on both return and risk-adjusted terms
- test for overfitting via out-of-sample validation
- analyze strategy performance conditioned on market regime
- communicate all of the above clearly, including where the results are unflattering

This project was built as part of preparation for a Financial Market Intern application. It
does not claim trading experience, live results, or financial credentials — everything here
is backtesting/simulation on historical data.

---

## Why This Dataset (S&P 500, 1950–2018)

The original plan was NIFTY 50 with a fallback to S&P 500. In practice:

- **No reproducible, verifiable, long-history, index-level daily OHLC NIFTY 50 dataset**
  could be sourced from this project's build environment. Available options were either
  scraper *tools* with no bundled data, per-stock constituent datasets (not the index level),
  or datasets without clear, checkable provenance. Rather than use something that couldn't be
  defended, the project falls back to S&P 500, as the original brief allowed for.
- The S&P 500 dataset used here is sourced from
  [github.com/vijinho/sp500](https://github.com/vijinho/sp500), an openly available mirror of
  daily OHLCV data from Yahoo Finance, covering **1950-01-03 to 2018-12-21**. It was verified
  before use: zero duplicate dates, zero nulls, chronologically sorted, no non-positive
  prices, no gaps beyond weekends/holidays (max 7-day gap = a holiday cluster), and
  spot-checked against public record for the September 2008 Lehman Brothers collapse week
  (values match).
- **Known quirk, documented rather than hidden:** for 1950–1961, Open/High/Low are not
  genuinely distinct from Close in the source data (true intraday range wasn't tracked that
  far back) — Open=High=Low=Close for effectively every row in that window. From 1962 onward
  OHLC is genuine. Since both strategies here are Close-price based, this doesn't invalidate
  the signals, but it means High/Low-dependent analysis isn't meaningful before 1962.
- A more authoritative source (FRED's official `SP500` series, via the Federal Reserve Bank
  of St. Louis / S&P Dow Jones Indices) was also checked, but it only provides a rolling
  10-year window of **Close-only** data due to licensing, so it can't supply the long
  history or the OHLC this project needed.
- **The dataset ends 2018-12-21.** There is no COVID-19 crash, no 2022 rate-hike selloff, and
  nothing more recent reflected in this backtest. See Limitations below.

---

## Project Structure

```
financial-market-strategy-analysis/
├── data/
│   └── raw/sp500_daily_1950_2018.csv   # verified source data
├── src/
│   ├── data_loader.py        # load + validate raw data
│   ├── preprocessing.py      # returns, rolling stats, cumulative return, drawdown
│   ├── indicators.py         # z-score, Bollinger Bands
│   ├── strategies.py         # signal generation (MA crossover, mean reversion)
│   ├── backtester.py         # signal -> position -> equity curve, no-look-ahead guard
│   ├── metrics.py            # CAGR, Sharpe, Sortino, Calmar, drawdown, trade stats
│   ├── regime_analysis.py    # rule-based regime classification
│   ├── validation.py         # train/test out-of-sample split
│   └── visualization.py      # shared Plotly chart builders
├── dashboard/
│   └── app.py                 # Streamlit dashboard (6 sections)
├── notebooks/
│   └── research_analysis.ipynb  # full narrative research notebook, executed end-to-end
├── tests/
│   └── test_pipeline.py      # look-ahead-bias and data-quality tests (8 tests, all passing)
├── requirements.txt
└── README.md
```

---

## Methodology

### Strategies

**1. Moving Average Crossover (Trend-Following / Momentum)**
Long when the 20-day MA is above the 100-day MA, cash otherwise. Parameters (20/100) are a
standard, non-optimized starting point — not tuned against backtest results.

**2. Mean Reversion (Rolling Z-Score)**
Enter long when the 20-day rolling z-score of Close drops to -2.0 or below; exit back to cash
once it reverts to 0.0 or above. Same non-optimization principle applies.

Both are **long/cash only** — no shorting, no leverage, no partial position sizing.

### Backtesting Assumptions

- Initial capital: $100,000 notional (configurable in the dashboard)
- Transaction cost: 5 bps per position change (configurable), a conservative assumption for a
  liquid large-cap index product
- **Signal execution timing:** a signal computed from information available through day *t*'s
  close is only acted on starting day *t+1*. This is enforced by a live assertion in
  `backtester.py`, not just documentation — see `tests/test_pipeline.py` for explicit tests
  of this property.
- Daily bar data only, no intraday execution assumptions
- Benchmark: buy-and-hold over the same period, same one-time entry transaction cost

### Risk-Free Rate

Sharpe/Sortino ratios use a **fixed 3% annual rate** as a proxy for a long-run average
short-term T-bill yield, rather than a historical daily series. A clean, long-history, freely
reproducible daily risk-free rate series proved just as hard to source reliably in this
environment as the NIFTY 50 data did — this is a stated simplification, not an oversight.

### Out-of-Sample Validation

A single chronological 70/30 train/test split (not a full rolling walk-forward framework —
a deliberate scope decision to keep the methodology easy to explain and defend). Strategy
parameters were fixed using general judgment *before* this split was considered, not
optimized against the training period.

### Regime Classification

Four regimes assigned using transparent, rule-based thresholds — not a black-box model:
- **Bull Trend**: price above rising 252-day MA, volatility not elevated
- **Bear Trend**: price below falling 252-day MA, volatility not elevated
- **High Volatility**: 63-day realized vol above its own expanding-window 75th percentile
  (takes priority over trend labels)
- **Sideways / Noisy**: everything else

---

## Key Findings

*(All numbers below are real outputs from the pipeline as of the last full run — reproduce
via `notebooks/research_analysis.ipynb` or `python src/metrics.py`.)*

**Full-sample performance (1950–2018):**

| Metric | MA Crossover (20/100) | Mean Reversion (20, -2/0) | Buy & Hold |
|---|---|---|---|
| Total Return | 1,410% | 211% | 14,398% |
| CAGR | 4.0% | 1.7% | 7.5% |
| Annualized Volatility | 10.5% | 9.5% | 15.3% |
| Sharpe Ratio | 0.14 | -0.09 | 0.35 |
| Sortino Ratio | 0.18 | -0.13 | 0.46 |
| Max Drawdown | -40.9% | -53.2% | -56.8% |
| Number of Trades | 109 | 293 | — |

- **Both strategies substantially underperform buy-and-hold in absolute return** over this
  68-year, mostly-bullish window. This is expected and honest, not a flaw: any strategy that
  spends time in cash gives up some compounding during a multi-decade secular bull market.
- **Mean Reversion has a negative Sharpe and Sortino ratio** in this sample — a real,
  unflattering result. A naive z-score approach applied to a persistently trending index
  is a classic way to "catch falling knives," and the data bears that out.
- **MA Crossover has a meaningfully smaller max drawdown than buy-and-hold** (-41% vs -57%),
  which is exactly the kind of downside-softening behavior trend-following is expected to
  provide, even though it costs return in absolute terms.
- **Out-of-sample validation:** the MA Crossover strategy's Sharpe ratio drops substantially
  from the train period (1950–1998) to the test period (1998–2018), and both strategies show
  weaker risk-adjusted performance out-of-sample than in-sample — a concrete, data-backed
  illustration of why a single backtested Sharpe ratio shouldn't be read as a forecast.
- **Regime analysis: the data does not cleanly support the textbook hypotheses.** Momentum is
  positive in "Bull Trend" days as expected, but negative (not flat) in "Bear Trend" days.
  Mean reversion's hypothesized edge in "Sideways/Noisy" regimes **does not appear in the
  data** — its average daily return there is negative. Both findings are reported as-is
  rather than adjusted to fit the hypothesis.

Regime distribution across the full sample: Bull Trend 50.0%, High Volatility 35.9%, Sideways
/ Noisy 7.9%, Bear Trend 6.2%.

---

## Limitations

- **Data ends 2018-12-21** — no COVID-19 crash, 2022 selloff, or any post-2018 market
  behavior is reflected.
- **S&P 500, not NIFTY 50** — see "Why This Dataset" above.
- **1950–1961 OHLC is not genuine** (Open=High=Low=Close); only Close-based analysis is
  meaningful in that window.
- **Fixed 3% risk-free rate proxy**, not a historical daily series.
- **Simplified fixed-bps transaction costs** — real-world slippage, bid-ask spread dynamics,
  and market impact are not modeled.
- **No leverage, no shorting, no partial position sizing.**
- **Single train/test split**, not a full rolling walk-forward framework.
- **Regime classification is coarse and rule-based** (four labels from two underlying
  signals); a different regime model could show different patterns.
- **Past backtested performance does not guarantee future performance** — this applies to
  every result in this project.

---

## How to Run

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd financial-market-strategy-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run tests (verifies data quality + no-look-ahead-bias guarantees)
pytest tests/ -v

# 4. Explore the research notebook
jupyter notebook notebooks/research_analysis.ipynb

# 5. Launch the interactive dashboard
streamlit run dashboard/app.py
```

All modules in `src/` also run standalone for quick inspection, e.g. `python src/metrics.py`
prints the full performance comparison table directly to the console.

---

## Architecture Notes

The pipeline is deliberately modular: `data_loader` → `preprocessing`/`indicators` →
`strategies` (signal generation only) → `backtester` (position/execution/costs, with the
look-ahead-bias guard) → `metrics` / `regime_analysis` / `validation` (evaluation). The
dashboard and notebook both import from `src/` directly rather than duplicating logic, so
there is exactly one implementation of every calculation.

## Future Improvements

- Extend the data pipeline to incorporate post-2018 data via a properly licensed/reproducible
  source, to capture COVID-19 and post-2022 regimes.
- Revisit NIFTY 50 as the primary asset if a verifiable, long-history, index-level OHLC
  dataset becomes accessible.
- Extend out-of-sample validation to a full rolling walk-forward framework.
- Add a small financial-news sentiment experiment, contingent on finding a reliable, freely
  accessible historical headline source (not implemented here — no source cleared this
  project's reliability bar within scope).
- Explore position sizing beyond binary long/cash (e.g., volatility-scaled sizing) as a
  natural extension once the binary-position baseline is well understood.
