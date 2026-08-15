"""
tests/test_pipeline.py

Focused tests on the parts of this project where a bug would be most
damaging to credibility: look-ahead bias in the backtester, and basic
data-quality invariants. Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import numpy as np
import pytest

from data_loader import load_raw_sp500, validate_data
from preprocessing import build_feature_pipeline
from strategies import ma_crossover_signal, mean_reversion_signal
from backtester import run_backtest, signal_to_position
from metrics import sharpe_ratio, max_drawdown, summarize_performance


@pytest.fixture(scope="module")
def processed_data():
    raw = load_raw_sp500()
    return build_feature_pipeline(raw)


def test_raw_data_quality():
    raw = load_raw_sp500()
    report = validate_data(raw)
    assert report["duplicate_dates"] == 0
    assert report["is_sorted_ascending"] is True
    assert report["non_positive_prices"] == 0
    assert report["high_lt_low_rows"] == 0
    assert all(v == 0 for v in report["null_counts"].values())


def test_signal_to_position_is_lagged():
    """The single most important correctness property: position(t) must
    equal signal(t-1), never signal(t)."""
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    signal = pd.Series([0, 1, 1, 0, 1, 1, 1, 0, 0, 1], index=idx, dtype=float)
    position = signal_to_position(signal)

    assert pd.isna(position.iloc[0])  # no prior-day signal for the first row
    for t in range(1, len(idx)):
        assert position.iloc[t] == signal.iloc[t - 1]


def test_backtest_no_lookahead_assertion_holds(processed_data):
    """run_backtest has an internal assertion guarding against look-ahead
    bias; this test just confirms it runs clean on real data for both
    strategies (would raise AssertionError if the guard were ever broken)."""
    ma_signal = ma_crossover_signal(processed_data, 20, 100)
    result = run_backtest(processed_data, ma_signal)
    assert "position" in result.columns

    mr_signal = mean_reversion_signal(processed_data, 20, -2.0, 0.0)
    result2 = run_backtest(processed_data, mr_signal)
    assert "position" in result2.columns


def test_backtest_todays_return_not_used_for_todays_trade(processed_data):
    """Construct a signal that is only 1 on a single specific day and
    confirm that day's OWN return is NOT captured by the strategy (since
    the position should only turn on the following day)."""
    signal = pd.Series(0, index=processed_data.index, dtype=float)
    trigger_date = processed_data.index[5000]
    signal.loc[trigger_date] = 1

    result = run_backtest(processed_data, signal)
    # Position should be 0 on trigger_date itself...
    assert result.loc[trigger_date, "position"] == 0
    # ...and 1 on the NEXT trading day
    next_date = processed_data.index[5001]
    assert result.loc[next_date, "position"] == 1


def test_position_only_long_or_cash(processed_data):
    """No shorting: position must only ever be 0, 1, or NaN (warm-up)."""
    ma_signal = ma_crossover_signal(processed_data, 20, 100)
    result = run_backtest(processed_data, ma_signal)
    valid_positions = result["position"].dropna().unique()
    assert set(valid_positions).issubset({0.0, 1.0})


def test_transaction_costs_reduce_returns_relative_to_gross(processed_data):
    ma_signal = ma_crossover_signal(processed_data, 20, 100)
    result = run_backtest(processed_data, ma_signal, transaction_cost_bps=5.0)
    total_gross = (1 + result["gross_strategy_return"].fillna(0)).prod()
    total_net = (1 + result["net_strategy_return"].fillna(0)).prod()
    assert total_net <= total_gross


def test_metrics_sane_ranges(processed_data):
    ma_signal = ma_crossover_signal(processed_data, 20, 100)
    result = run_backtest(processed_data, ma_signal)
    metrics = summarize_performance(result)

    assert -1.0 <= metrics["Max Drawdown"] <= 0.0
    assert metrics["Annualized Volatility"] > 0
    assert not pd.isna(metrics["CAGR"])
    assert metrics["n_trades"] > 0


def test_mean_reversion_signal_bounded():
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    np.random.seed(0)
    prices = 100 + np.cumsum(np.random.randn(100))
    df = pd.DataFrame({"Close": prices}, index=idx)

    sig = mean_reversion_signal(df, window=20, entry_z=-2.0, exit_z=0.0)
    valid = sig.dropna().unique()
    assert set(valid).issubset({0.0, 1.0})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
