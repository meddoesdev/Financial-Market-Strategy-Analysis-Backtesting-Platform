"""
indicators.py

Technical indicators used by the mean-reversion strategy. Moving averages
are already produced in preprocessing.py (ma_20, ma_63, ma_252) and are
reused directly by the momentum strategy.
"""

import pandas as pd


def add_zscore(
    df: pd.DataFrame,
    price_col: str = "Close",
    window: int = 20,
) -> pd.DataFrame:
    """
    Add a rolling z-score of price relative to its own rolling mean/std:

        z_t = (price_t - rolling_mean_t) / rolling_std_t

    This is the core signal for the mean-reversion strategy: large negative
    z-scores flag price trading well below its recent average.
    """
    out = df.copy()
    roll_mean = out[price_col].rolling(window=window, min_periods=window).mean()
    roll_std = out[price_col].rolling(window=window, min_periods=window).std()
    out[f"zscore_{window}"] = (out[price_col] - roll_mean) / roll_std
    return out


def add_bollinger_bands(
    df: pd.DataFrame,
    price_col: str = "Close",
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Add rolling Bollinger Bands (mean +/- num_std * rolling std)."""
    out = df.copy()
    roll_mean = out[price_col].rolling(window=window, min_periods=window).mean()
    roll_std = out[price_col].rolling(window=window, min_periods=window).std()
    out[f"bb_mid_{window}"] = roll_mean
    out[f"bb_upper_{window}"] = roll_mean + num_std * roll_std
    out[f"bb_lower_{window}"] = roll_mean - num_std * roll_std
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)
    processed = add_zscore(processed, window=20)
    processed = add_bollinger_bands(processed, window=20, num_std=2.0)

    print(processed[["Close", "zscore_20", "bb_mid_20", "bb_upper_20", "bb_lower_20"]].dropna().tail(10))
    print("\nz-score distribution:")
    print(processed["zscore_20"].describe())
