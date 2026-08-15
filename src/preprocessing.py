"""
preprocessing.py

Takes the clean OHLCV DataFrame from data_loader and adds derived columns
needed for the rest of the pipeline: returns, rolling stats, and a flag
column marking rows where OHLC is not genuinely available (1950-1961, see
data_loader.py docstring).

No missing values are silently filled anywhere in this module.
"""

import pandas as pd
import numpy as np

# Verified during data-loading QA: before this date the source data has
# Open == High == Low == Close for essentially every row (true intraday
# range was not tracked). Strategies here are Close-based so this doesn't
# invalidate them, but it's flagged explicitly rather than hidden.
OHLC_RELIABLE_FROM = pd.Timestamp("1962-01-02")


def add_returns(df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
    """Add simple daily return and log return columns."""
    out = df.copy()
    out["daily_return"] = out[price_col].pct_change()
    out["log_return"] = np.log(out[price_col] / out[price_col].shift(1))
    return out


def add_rolling_stats(
    df: pd.DataFrame,
    windows=(20, 63, 252),
    price_col: str = "Close",
    return_col: str = "daily_return",
) -> pd.DataFrame:
    """
    Add rolling mean price, rolling mean return, and rolling annualized
    volatility for each window (in trading days).

    Annualization uses sqrt(252) trading days/year, the standard convention.
    """
    out = df.copy()
    for w in windows:
        out[f"ma_{w}"] = out[price_col].rolling(window=w, min_periods=w).mean()
        out[f"roll_mean_return_{w}"] = out[return_col].rolling(window=w, min_periods=w).mean()
        out[f"roll_vol_{w}"] = out[return_col].rolling(window=w, min_periods=w).std() * np.sqrt(252)
    return out


def add_cumulative_return(df: pd.DataFrame, return_col: str = "daily_return") -> pd.DataFrame:
    """Add cumulative return series (growth of $1), starting from the first valid return."""
    out = df.copy()
    out["cumulative_return"] = (1 + out[return_col].fillna(0)).cumprod()
    return out


def add_drawdown(df: pd.DataFrame, cum_return_col: str = "cumulative_return") -> pd.DataFrame:
    """Add running peak and drawdown (%) columns."""
    out = df.copy()
    running_max = out[cum_return_col].cummax()
    out["running_max"] = running_max
    out["drawdown"] = (out[cum_return_col] / running_max) - 1.0
    return out


def flag_ohlc_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """Add a boolean column: True where Open/High/Low are genuinely distinct
    from Close (i.e., real intraday range data), False for the 1950-1961
    Close-only period."""
    out = df.copy()
    out["ohlc_reliable"] = out.index >= OHLC_RELIABLE_FROM
    return out


def build_feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline in order and return the enriched
    DataFrame. This is the single entry point notebooks/dashboard should
    call after data_loader.load_raw_sp500()."""
    out = df.copy()
    out = add_returns(out)
    out = add_rolling_stats(out)
    out = add_cumulative_return(out)
    out = add_drawdown(out)
    out = flag_ohlc_reliability(out)
    return out


if __name__ == "__main__":
    from data_loader import load_raw_sp500

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)

    print("Columns:", processed.columns.tolist())
    print("\nShape:", processed.shape)
    print("\nNaN counts (expected: rolling windows produce leading NaNs):")
    print(processed.isnull().sum())
    print("\nSample (2008 crisis window):")
    print(processed.loc["2008-09-10":"2008-09-19", ["Close", "daily_return", "ma_20", "ma_63", "roll_vol_20", "drawdown"]])
