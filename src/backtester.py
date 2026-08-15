"""
backtester.py

Converts a signal series into a backtested equity curve, with an explicit,
heavily-commented look-ahead-bias guard.

ASSUMPTIONS (all stated up front, matching the project brief)
-----------------------------------------------------------------
- Initial capital: configurable, default $100,000 notional.
- Position sizing: fully in or fully out (100% notional or 0%). No partial
  sizing, no leverage.
- No short selling: signal in {0, 1} only.
- Transaction cost: a fixed bps charge applied to notional whenever the
  position CHANGES (entry or exit), not on every bar.
- Signal execution timing: a signal computed using information available
  through day t's close is executed at day t+1's return, i.e. position(t)
  = signal(t-1). This is the single most important correctness property
  of this engine -- see the assertion in `run_backtest`.
- Daily bar data only.
"""

import pandas as pd
import numpy as np


DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_TRANSACTION_COST_BPS = 5.0  # 0.05% per position change, a conservative/realistic assumption for a liquid large-cap index product


def signal_to_position(signal: pd.Series) -> pd.Series:
    """
    Convert a same-day signal into the position actually held on that day.

    position(t) = signal(t-1)

    This is the look-ahead-bias guard: whatever the model decided using
    information through day t-1's close is only ACTED ON starting day t.
    Day t's return is therefore never used to generate day t's own trade.
    """
    position = signal.shift(1)
    return position


def run_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    price_col: str = "Close",
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
) -> pd.DataFrame:
    """
    Run a long/cash backtest given a signal series aligned to df's index.

    Returns a DataFrame with columns:
        - position: 0/1, the position actually held that day (lagged signal)
        - asset_return: the day's simple return of the underlying price
        - gross_strategy_return: position(t) * asset_return(t)
        - trade: 1 on days the position changes (entry or exit), else 0
        - transaction_cost: bps cost applied on trade days only
        - net_strategy_return: gross return minus transaction cost
        - strategy_equity: cumulative equity curve, starting at initial_capital
        - benchmark_equity: buy-and-hold equity curve for comparison, same
          initial_capital and a ONE-TIME entry transaction cost only
    """
    out = pd.DataFrame(index=df.index)
    out["asset_return"] = df[price_col].pct_change()

    position = signal_to_position(signal)
    out["position"] = position

    # --- Look-ahead-bias guard (explicit, testable) ---
    # position(t) must equal signal(t-1) everywhere both are defined.
    # This assertion is intentionally left in as a live correctness check,
    # not just a comment -- if a future edit breaks the lag, this will
    # raise loudly rather than silently corrupt results.
    check = position.dropna() == signal.shift(1).dropna()
    assert check.all(), "Look-ahead-bias guard failed: position is not correctly lagged from signal."

    # Fill NaN positions (warm-up period where indicators aren't defined yet) as 0 (flat/cash)
    position_filled = out["position"].fillna(0)

    out["gross_strategy_return"] = position_filled * out["asset_return"]

    # A trade happens whenever position changes from the prior day
    position_prev = position_filled.shift(1).fillna(0)
    out["trade"] = (position_filled != position_prev).astype(int)

    cost_fraction = transaction_cost_bps / 10_000.0
    out["transaction_cost"] = out["trade"] * cost_fraction

    out["net_strategy_return"] = out["gross_strategy_return"] - out["transaction_cost"]

    # Equity curves
    out["strategy_equity"] = initial_capital * (1 + out["net_strategy_return"].fillna(0)).cumprod()

    # Benchmark: buy-and-hold, single entry cost only (assume bought at the
    # first available price and held throughout)
    benchmark_returns = out["asset_return"].fillna(0).copy()
    first_valid_idx = out["asset_return"].first_valid_index()
    if first_valid_idx is not None:
        benchmark_returns.loc[first_valid_idx] -= cost_fraction  # one-time entry cost
    out["benchmark_equity"] = initial_capital * (1 + benchmark_returns).cumprod()

    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline
    from strategies import ma_crossover_signal

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)
    signal = ma_crossover_signal(processed, short_window=20, long_window=100)

    result = run_backtest(processed, signal)

    print("Backtest columns:", result.columns.tolist())
    print("\nTotal trades:", result["trade"].sum())
    print("\nFinal strategy equity: ${:,.2f}".format(result["strategy_equity"].iloc[-1]))
    print("Final benchmark equity: ${:,.2f}".format(result["benchmark_equity"].iloc[-1]))
    print("\nLook-ahead-bias guard passed (no assertion error above).")

    # Sanity check: manually verify one specific day's lag by hand
    test_date_idx = 5000
    d = result.index[test_date_idx]
    d_prev = result.index[test_date_idx - 1]
    print(f"\nManual lag check for {d.date()}:")
    print(f"  signal on {d_prev.date()} (t-1): {signal.loc[d_prev]}")
    print(f"  position on {d.date()} (t):      {result['position'].loc[d]}")
    print(f"  -> match: {signal.loc[d_prev] == result['position'].loc[d]}")
