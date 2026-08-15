"""
dashboard/app.py

Streamlit dashboard for the Financial Market Strategy Analysis & Backtesting
project. Run with:  streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
import pandas as pd

from data_loader import load_raw_sp500, validate_data
from preprocessing import build_feature_pipeline
from indicators import add_zscore, add_bollinger_bands
from strategies import ma_crossover_signal, mean_reversion_signal
from backtester import run_backtest, DEFAULT_INITIAL_CAPITAL, DEFAULT_TRANSACTION_COST_BPS
from metrics import summarize_performance, build_comparison_table
from regime_analysis import classify_regime, regime_distribution, performance_by_regime
from validation import train_test_split_by_days
import visualization as viz

st.set_page_config(page_title="Financial Market Strategy Analysis", layout="wide")

# ---------------------------------------------------------------------------
# Data loading (cached so the dashboard doesn't reload/recompute on every
# widget interaction)
# ---------------------------------------------------------------------------

@st.cache_data
def get_processed_data():
    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)
    processed = add_zscore(processed, window=20)
    processed = add_bollinger_bands(processed, window=20, num_std=2.0)
    processed = classify_regime(processed)
    return processed


data_quality_report = validate_data(load_raw_sp500())
full_data = get_processed_data()

st.title("Financial Market Strategy Analysis & Backtesting")
st.caption(
    "S&P 500 · Daily OHLCV · 1950-01-03 to 2018-12-21 · "
    "Source: github.com/vijinho/sp500 (Yahoo Finance mirror) · "
    "Educational backtesting project, not investment advice."
)

with st.expander("About this project / data disclosures", expanded=False):
    st.markdown("""
    This is a **backtesting and research project**, not a live trading system.
    All results are historical simulations with documented assumptions.

    **Known data limitations:**
    - Data ends **2018-12-21** — no COVID-19 crash, 2022 selloff, or any
      post-2018 period is reflected here.
    - **1950–1961**: Open/High/Low are not genuinely distinct from Close in
      the source data (true intraday range wasn't tracked that far back).
      Strategies here are Close-price based, so this doesn't invalidate the
      signals, but High/Low-dependent analysis in this window isn't meaningful.
    - Asset is the **S&P 500**, not NIFTY 50 — see README for why.
    - Risk-free rate for Sharpe/Sortino is a **fixed 3% annual proxy**, not a
      historical daily series (a clean long-history daily risk-free series
      wasn't reproducibly sourceable in this environment).
    """)

section = st.sidebar.radio(
    "Section",
    [
        "1. Market Overview",
        "2. Market Analysis",
        "3. Strategy Backtest",
        "4. Performance",
        "5. Regime Analysis",
        "6. Robustness / Out-of-Sample",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Date Range")
min_date = full_data.index.min().date()
max_date = full_data.index.max().date()
date_range = st.sidebar.slider(
    "Select period",
    min_value=min_date,
    max_value=max_date,
    value=(pd.Timestamp("1990-01-01").date(), max_date),
    format="YYYY-MM-DD",
)
df = full_data.loc[str(date_range[0]):str(date_range[1])]

# ---------------------------------------------------------------------------
# 1. MARKET OVERVIEW
# ---------------------------------------------------------------------------
if section.startswith("1"):
    st.header("Market Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Asset", "S&P 500")
    col2.metric("Period", f"{date_range[0]} to {date_range[1]}")
    col3.metric("Latest Close", f"${df['Close'].iloc[-1]:,.2f}")
    col4.metric("Cumulative Return", f"{(df['cumulative_return'].iloc[-1] - 1) * 100:,.1f}%")

    col5, col6 = st.columns(2)
    col5.metric("Ann. Volatility (63d, latest)", f"{df['roll_vol_63'].iloc[-1] * 100:.1f}%")
    col6.metric("Current Drawdown", f"{df['drawdown'].iloc[-1] * 100:.1f}%")

    st.plotly_chart(viz.price_with_moving_averages(df), use_container_width=True)
    st.plotly_chart(viz.cumulative_return_chart(df), use_container_width=True)

    with st.expander("Raw data quality report"):
        st.json({k: str(v) for k, v in data_quality_report.items()})

# ---------------------------------------------------------------------------
# 2. MARKET ANALYSIS
# ---------------------------------------------------------------------------
elif section.startswith("2"):
    st.header("Market Analysis")

    st.plotly_chart(viz.price_with_moving_averages(df), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz.rolling_volatility_chart(df), use_container_width=True)
    with col2:
        st.plotly_chart(viz.drawdown_chart(df), use_container_width=True)

    st.subheader("Automated Observations")
    vol_median = df["roll_vol_63"].median()
    elevated_vol_days = (df["roll_vol_63"] > vol_median * 1.5).sum()
    worst_dd = df["drawdown"].min()
    worst_dd_date = df["drawdown"].idxmin()

    st.markdown(f"""
    - Median 63-day annualized volatility over this period: **{vol_median*100:.1f}%**
    - Days with volatility > 1.5x the period median: **{elevated_vol_days}** ({elevated_vol_days/len(df)*100:.1f}% of days)
    - Deepest drawdown in this period: **{worst_dd*100:.1f}%**, trough on **{worst_dd_date.date()}**
    - *(Observations are descriptive, based on rule-based thresholds — not causal claims.)*
    """)

# ---------------------------------------------------------------------------
# 3. STRATEGY BACKTEST
# ---------------------------------------------------------------------------
elif section.startswith("3"):
    st.header("Strategy Backtest")

    strategy_choice = st.selectbox("Strategy", ["Moving Average Crossover", "Mean Reversion (Z-Score)"])

    col1, col2, col3 = st.columns(3)
    initial_capital = col1.number_input("Initial Capital ($)", value=DEFAULT_INITIAL_CAPITAL, step=10000.0)
    tx_cost = col2.number_input("Transaction Cost (bps)", value=DEFAULT_TRANSACTION_COST_BPS, step=1.0)

    if strategy_choice == "Moving Average Crossover":
        short_w = col3.number_input("Short MA window", value=20, min_value=2, max_value=100)
        long_w = st.number_input("Long MA window", value=100, min_value=10, max_value=300)
        signal = ma_crossover_signal(df, short_window=int(short_w), long_window=int(long_w))
    else:
        window = col3.number_input("Rolling window", value=20, min_value=5, max_value=100)
        entry_z = st.number_input("Entry Z-score", value=-2.0, step=0.1)
        exit_z = st.number_input("Exit Z-score", value=0.0, step=0.1)
        signal = mean_reversion_signal(df, window=int(window), entry_z=entry_z, exit_z=exit_z)

    result = run_backtest(df, signal, initial_capital=initial_capital, transaction_cost_bps=tx_cost)

    st.plotly_chart(viz.equity_curve_comparison(result), use_container_width=True)
    st.plotly_chart(viz.signal_overlay_chart(df, result), use_container_width=True)

    st.caption(
        "Shaded green regions indicate periods where the strategy holds a long position "
        "(entered the day AFTER the signal triggered, per the no-look-ahead execution rule)."
    )

# ---------------------------------------------------------------------------
# 4. PERFORMANCE
# ---------------------------------------------------------------------------
elif section.startswith("4"):
    st.header("Performance Comparison")

    ma_signal = ma_crossover_signal(df, 20, 100)
    mr_signal = mean_reversion_signal(df, 20, -2.0, 0.0)

    ma_bt = run_backtest(df, ma_signal)
    mr_bt = run_backtest(df, mr_signal)

    ma_metrics = summarize_performance(ma_bt)
    mr_metrics = summarize_performance(mr_bt)
    bench_metrics = summarize_performance(
        ma_bt, returns_col="asset_return", equity_col="benchmark_equity", is_benchmark=True
    )

    table = build_comparison_table({
        "MA Crossover (20/100)": ma_metrics,
        "Mean Reversion (20, -2/0)": mr_metrics,
        "Buy & Hold Benchmark": bench_metrics,
    })

    pct_cols = ["Total Return", "CAGR", "Annualized Volatility", "Max Drawdown", "Win Rate (daily)", "trade_win_rate", "avg_trade_return"]
    display_table = table.copy()
    for c in pct_cols:
        if c in display_table.columns:
            display_table[c] = (display_table[c] * 100).round(2).astype(str) + "%"
    for c in ["Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "profit_factor"]:
        if c in display_table.columns:
            display_table[c] = display_table[c].round(3)

    st.dataframe(display_table.T, use_container_width=True)

    st.info(
        "Note: higher total return does not automatically mean a better strategy — "
        "compare Sharpe/Sortino (risk-adjusted) and Max Drawdown alongside raw return."
    )

# ---------------------------------------------------------------------------
# 5. REGIME ANALYSIS
# ---------------------------------------------------------------------------
elif section.startswith("5"):
    st.header("Market Regime Analysis")

    dist = regime_distribution(df)
    st.plotly_chart(viz.regime_distribution_chart(dist), use_container_width=True)

    ma_signal = ma_crossover_signal(df, 20, 100)
    mr_signal = mean_reversion_signal(df, 20, -2.0, 0.0)
    ma_bt = run_backtest(df, ma_signal)
    mr_bt = run_backtest(df, mr_signal)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("MA Crossover by Regime")
        st.dataframe(performance_by_regime(ma_bt, df["regime"]).round(4))
    with col2:
        st.subheader("Mean Reversion by Regime")
        st.dataframe(performance_by_regime(mr_bt, df["regime"]).round(4))

    st.caption(
        "Regimes are classified using transparent, rule-based thresholds on 252-day trend "
        "and 63-day realized volatility (see src/regime_analysis.py) — not a black-box model."
    )

# ---------------------------------------------------------------------------
# 6. ROBUSTNESS / OUT-OF-SAMPLE
# ---------------------------------------------------------------------------
elif section.startswith("6"):
    st.header("Robustness: In-Sample vs Out-of-Sample")

    st.warning(
        "**Overfitting caution:** strategy parameters (MA windows, z-score thresholds) were "
        "chosen using general judgment, not by optimizing against the training period. This "
        "split tests whether performance persists into a later, unseen era — not whether "
        "parameters were literally fit and re-tested."
    )

    train_df, test_df = train_test_split_by_days(df, 0.7)
    st.write(f"**Train (in-sample):** {train_df.index.min().date()} to {train_df.index.max().date()} ({len(train_df)} days)")
    st.write(f"**Test (out-of-sample):** {test_df.index.min().date()} to {test_df.index.max().date()} ({len(test_df)} days)")

    results = {}
    for label, subset in [("Train", train_df), ("Test", test_df)]:
        ma_sig = ma_crossover_signal(subset, 20, 100)
        ma_bt = run_backtest(subset, ma_sig)
        results[f"MA Crossover - {label}"] = summarize_performance(ma_bt)

        mr_sig = mean_reversion_signal(subset, 20, -2.0, 0.0)
        mr_bt = run_backtest(subset, mr_sig)
        results[f"Mean Reversion - {label}"] = summarize_performance(mr_bt)

    table = build_comparison_table(results)
    st.dataframe(table[["Total Return", "CAGR", "Sharpe Ratio", "Max Drawdown", "n_trades"]].round(4), use_container_width=True)
