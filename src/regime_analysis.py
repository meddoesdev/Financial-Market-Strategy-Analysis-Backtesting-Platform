"""
regime_analysis.py

Rule-based (not ML) market regime classification, using only measurable,
explainable thresholds on data already computed in preprocessing.py:
    - ma_252 (long trend direction)
    - roll_vol_63 (medium-term realized volatility)

REGIME DEFINITIONS
-------------------
For each day, using trailing information only (no look-ahead):

1. Trend direction: price above/below its 252-day MA, and whether the
   252-day MA itself is rising or falling (slope over the last 21 days).
2. Volatility level: 63-day annualized realized vol compared against its
   own expanding-window median up to that point (so the threshold adapts
   over the 68-year sample rather than using one fixed number across
   vastly different volatility eras).

Combined into four labels:
    - "Bull Trend"       : price > MA_252, MA_252 rising, vol not elevated
    - "Bear Trend"        : price < MA_252, MA_252 falling, vol not elevated
    - "High Volatility"   : vol elevated (regardless of trend direction) -- this
                             takes priority over the trend labels since regime
                             shifts are often defined by vol spikes first
    - "Sideways / Noisy"  : everything else (price near flat MA, no clear trend)

This is intentionally simple and fully explainable -- no black-box model.
"""

import pandas as pd
import numpy as np


def classify_regime(
    df: pd.DataFrame,
    price_col: str = "Close",
    trend_ma_col: str = "ma_252",
    vol_col: str = "roll_vol_63",
    ma_slope_window: int = 21,
    vol_percentile_threshold: float = 0.75,
) -> pd.DataFrame:
    """
    Add a 'regime' column to df using only trailing/rolling data already
    present (no look-ahead: every input at row t uses only data through t).
    """
    out = df.copy()

    ma_slope = out[trend_ma_col].diff(ma_slope_window)

    # Expanding quantile of volatility up to (and including) each day --
    # this uses only data available through that day, not the full-sample
    # quantile, to avoid look-ahead in the regime threshold itself.
    vol_expanding_threshold = out[vol_col].expanding(min_periods=252).quantile(vol_percentile_threshold)

    is_high_vol = out[vol_col] > vol_expanding_threshold
    is_uptrend = (out[price_col] > out[trend_ma_col]) & (ma_slope > 0)
    is_downtrend = (out[price_col] < out[trend_ma_col]) & (ma_slope < 0)

    regime = pd.Series(index=out.index, dtype="object")
    regime[:] = "Sideways / Noisy"
    regime[is_uptrend & ~is_high_vol] = "Bull Trend"
    regime[is_downtrend & ~is_high_vol] = "Bear Trend"
    regime[is_high_vol] = "High Volatility"

    # Undefined where inputs aren't yet available
    undefined_mask = out[trend_ma_col].isna() | out[vol_col].isna() | vol_expanding_threshold.isna()
    regime[undefined_mask] = pd.NA

    out["regime"] = regime
    return out


def regime_distribution(df: pd.DataFrame, regime_col: str = "regime") -> pd.Series:
    """Fraction of (defined) trading days spent in each regime."""
    counts = df[regime_col].value_counts(dropna=True)
    return counts / counts.sum()


def performance_by_regime(
    backtest_result: pd.DataFrame,
    regime_series: pd.Series,
    returns_col: str = "net_strategy_return",
) -> pd.DataFrame:
    """
    Given a backtest result and an aligned regime label series, compute
    mean daily return, annualized return (approx), and volatility of the
    strategy conditioned on each regime.
    """
    merged = backtest_result[[returns_col]].copy()
    merged["regime"] = regime_series.reindex(merged.index)
    merged = merged.dropna(subset=["regime"])

    grouped = merged.groupby("regime")[returns_col]
    summary = pd.DataFrame({
        "mean_daily_return": grouped.mean(),
        "annualized_return_approx": grouped.mean() * 252,
        "annualized_vol": grouped.std() * np.sqrt(252),
        "n_days": grouped.count(),
    })
    return summary


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline
    from strategies import ma_crossover_signal, mean_reversion_signal
    from backtester import run_backtest

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)
    processed = classify_regime(processed)

    print("Regime distribution (% of days):")
    print((regime_distribution(processed) * 100).round(1))

    ma_signal = ma_crossover_signal(processed, 20, 100)
    mr_signal = mean_reversion_signal(processed, 20, -2.0, 0.0)
    ma_bt = run_backtest(processed, ma_signal)
    mr_bt = run_backtest(processed, mr_signal)

    print("\nMA Crossover performance by regime:")
    print(performance_by_regime(ma_bt, processed["regime"]).round(4))

    print("\nMean Reversion performance by regime:")
    print(performance_by_regime(mr_bt, processed["regime"]).round(4))
