"""
validation.py

Simple train/test (in-sample / out-of-sample) split for demonstrating
awareness of overfitting, per the project brief. A full walk-forward
framework was considered but a clean single split was chosen deliberately
to keep the methodology easy to explain and defend -- this tradeoff is
documented in the README.

METHODOLOGY
-----------
- Split the full date range at a fixed point (default: 70% train / 30% test
  by number of trading days, not calendar time, so both sets have a
  comparable number of observations).
- Strategy parameters (MA windows, z-score window/thresholds) are chosen
  ONCE using judgment and general knowledge -- NOT by grid-searching the
  training period for the best in-sample result. The same fixed parameters
  are then evaluated on both the train and test periods.
- This means "in-sample" here refers to the period the parameters were
  reasoned about with, not a period they were fitted/optimized against.
  This distinction is stated explicitly in the README/notebook: the
  project deliberately avoids in-sample parameter optimization, so the
  in-sample vs out-of-sample comparison here is really about answering
  "does this strategy's edge (if any) persist into a later, unseen period,
  or was the earlier-period result a product of that specific era?"
"""

import pandas as pd


def train_test_split_by_days(df: pd.DataFrame, train_fraction: float = 0.7) -> tuple:
    """Split a chronologically-sorted DataFrame into (train_df, test_df) by
    row count, preserving time order (no shuffling -- this is a time
    series)."""
    n = len(df)
    split_idx = int(n * train_fraction)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline
    from strategies import ma_crossover_signal, mean_reversion_signal
    from backtester import run_backtest
    from metrics import summarize_performance, build_comparison_table

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)

    train_df, test_df = train_test_split_by_days(processed, 0.7)
    print(f"Train period: {train_df.index.min().date()} to {train_df.index.max().date()} ({len(train_df)} days)")
    print(f"Test period:  {test_df.index.min().date()} to {test_df.index.max().date()} ({len(test_df)} days)")

    results = {}
    for label, subset in [("Train (in-sample)", train_df), ("Test (out-of-sample)", test_df)]:
        ma_signal = ma_crossover_signal(subset, 20, 100)
        ma_bt = run_backtest(subset, ma_signal)
        results[f"MA Crossover - {label}"] = summarize_performance(ma_bt)

        mr_signal = mean_reversion_signal(subset, 20, -2.0, 0.0)
        mr_bt = run_backtest(subset, mr_signal)
        results[f"Mean Reversion - {label}"] = summarize_performance(mr_bt)

    table = build_comparison_table(results)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    pd.set_option("display.width", 200)
    print("\n" + table[["Total Return", "CAGR", "Sharpe Ratio", "Max Drawdown", "n_trades"]].to_string())
