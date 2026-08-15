"""
strategies.py

Generates trading SIGNALS (not positions -- that conversion, including the
critical t -> t+1 execution lag, happens in backtester.py). Keeping signal
generation and position/execution logic in separate modules makes the
look-ahead-bias boundary explicit and easy to audit.

Both strategies are long/cash only: signal is 1 (want to be long) or 0
(want to be in cash). No shorting, no leverage.

SIGNAL TIMING CONTRACT
-----------------------
A signal value at row t is computed using ONLY data available up to and
including t's Close (moving averages, z-scores, etc. are all trailing/
rolling window calculations as of that day's close). backtester.py is
responsible for shifting this signal forward one day before applying it
to next-day returns, so that a decision "made" at today's close is
executed at tomorrow's price, never today's.
"""

import pandas as pd


def ma_crossover_signal(
    df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 100,
    price_col: str = "Close",
) -> pd.Series:
    """
    Moving Average Trend-Following / Momentum strategy.

    Signal = 1 (long) when short MA > long MA, else 0 (cash).

    Parameters are configurable; 20/100 is a common, non-optimized
    starting point (not tuned for best backtest performance).
    """
    short_ma = df[price_col].rolling(window=short_window, min_periods=short_window).mean()
    long_ma = df[price_col].rolling(window=long_window, min_periods=long_window).mean()

    signal = (short_ma > long_ma).astype(int)
    # Where either MA is not yet defined (insufficient history), no signal
    signal[short_ma.isna() | long_ma.isna()] = pd.NA
    signal.name = f"signal_ma_{short_window}_{long_window}"
    return signal


def mean_reversion_signal(
    df: pd.DataFrame,
    window: int = 20,
    entry_z: float = -2.0,
    exit_z: float = 0.0,
    price_col: str = "Close",
) -> pd.Series:
    """
    Mean-Reversion strategy using a rolling z-score of price.

    Enter long when z-score drops to/below entry_z (price is significantly
    below its rolling mean). Exit (go to cash) once z-score reverts back up
    to/above exit_z. Holds the long position in between (state-dependent,
    not just a single-day trigger) -- implemented as a forward-filled state
    machine below.

    Parameters are configurable; 20-day window, entry at -2.0, exit at 0.0
    is a standard textbook starting point (not tuned for best performance).
    """
    roll_mean = df[price_col].rolling(window=window, min_periods=window).mean()
    roll_std = df[price_col].rolling(window=window, min_periods=window).std()
    zscore = (df[price_col] - roll_mean) / roll_std

    signal = pd.Series(index=df.index, dtype="float")
    in_position = False

    for i, z in enumerate(zscore):
        if pd.isna(z):
            signal.iloc[i] = pd.NA
            continue
        if not in_position and z <= entry_z:
            in_position = True
        elif in_position and z >= exit_z:
            in_position = False
        signal.iloc[i] = 1 if in_position else 0

    signal.name = f"signal_meanrev_{window}_{entry_z}_{exit_z}"
    return signal


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)

    ma_sig = ma_crossover_signal(processed, short_window=20, long_window=100)
    mr_sig = mean_reversion_signal(processed, window=20, entry_z=-2.0, exit_z=0.0)

    print("MA crossover signal value counts:")
    print(ma_sig.value_counts(dropna=False))
    print("\nMean reversion signal value counts:")
    print(mr_sig.value_counts(dropna=False))

    print("\nMA signal around 2008 crash (should flip to 0/cash as trend breaks):")
    print(ma_sig.loc["2008-09-01":"2008-10-15"])
