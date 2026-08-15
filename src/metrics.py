"""
metrics.py

Performance and risk metrics computed from a backtest result DataFrame
(the output of backtester.run_backtest).

RISK-FREE RATE
---------------
Sharpe/Sortino need a risk-free rate. We use a fixed annualized rate
representing a long-run average short-term US T-bill yield rather than a
day-by-day series (a genuinely clean, long-history daily risk-free series
proved as hard to source reproducibly in this environment as the NIFTY 50
data did -- see README limitations). This is a simplification, documented
here and in the README, not hidden.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# Long-run average 3-month US T-bill yield, used as a fixed annual
# risk-free rate proxy. Documented assumption, not a fitted/tuned value.
DEFAULT_RISK_FREE_RATE = 0.03


def _annualized_return(returns: pd.Series) -> float:
    total_return = (1 + returns.fillna(0)).prod() - 1
    n_years = len(returns) / TRADING_DAYS_PER_YEAR
    if n_years <= 0:
        return np.nan
    return (1 + total_return) ** (1 / n_years) - 1


def _annualized_vol(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE) -> float:
    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess = returns.fillna(0) - daily_rf
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)


def sortino_ratio(returns: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE) -> float:
    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess = returns.fillna(0) - daily_rf
    downside = excess[excess < 0]
    downside_std = downside.std()
    if downside_std == 0 or pd.isna(downside_std):
        return np.nan
    return (excess.mean() / downside_std) * np.sqrt(TRADING_DAYS_PER_YEAR)


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    return drawdown.min()


def calmar_ratio(returns: pd.Series, equity: pd.Series) -> float:
    cagr = _annualized_return(returns)
    mdd = max_drawdown(equity)
    if mdd == 0:
        return np.nan
    return cagr / abs(mdd)


def win_rate(returns: pd.Series) -> float:
    """Fraction of active (nonzero) trading days with a positive return."""
    active = returns[returns != 0]
    if len(active) == 0:
        return np.nan
    return (active > 0).mean()


def compute_trade_stats(backtest_result: pd.DataFrame) -> dict:
    """
    Derive number of trades and average trade return from a backtest
    result. A 'trade' here is defined as a full round trip: an entry
    (position 0->1) followed by the corresponding exit (1->0). We compute
    the return earned over each such holding period.
    """
    position = backtest_result["position"].fillna(0)
    returns = backtest_result["net_strategy_return"].fillna(0)

    entries = backtest_result.index[(position == 1) & (position.shift(1).fillna(0) == 0)]
    trade_returns = []

    pos_list = position.tolist()
    ret_list = returns.tolist()
    idx_list = backtest_result.index.tolist()

    in_trade = False
    trade_start = None
    for i in range(len(pos_list)):
        if pos_list[i] == 1 and not in_trade:
            in_trade = True
            trade_start = i
        elif pos_list[i] == 0 and in_trade:
            in_trade = False
            segment = ret_list[trade_start:i]
            trade_return = np.prod([1 + r for r in segment]) - 1
            trade_returns.append(trade_return)

    # If still in a trade at the end of the data, count it as an
    # (unrealized) trade using data through the last available day
    if in_trade:
        segment = ret_list[trade_start:]
        trade_return = np.prod([1 + r for r in segment]) - 1
        trade_returns.append(trade_return)

    n_trades = len(trade_returns)
    avg_trade_return = float(np.mean(trade_returns)) if n_trades > 0 else np.nan

    wins = [r for r in trade_returns if r > 0]
    losses = [r for r in trade_returns if r < 0]
    profit_factor = (
        sum(wins) / abs(sum(losses)) if len(losses) > 0 and sum(losses) != 0 else np.nan
    )

    return {
        "n_trades": n_trades,
        "avg_trade_return": avg_trade_return,
        "trade_win_rate": (len(wins) / n_trades) if n_trades > 0 else np.nan,
        "profit_factor": profit_factor,
    }


def summarize_performance(
    backtest_result: pd.DataFrame,
    returns_col: str = "net_strategy_return",
    equity_col: str = "strategy_equity",
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    is_benchmark: bool = False,
) -> dict:
    """
    Compute the full metrics table row for either a strategy or the
    benchmark. For the benchmark, pass returns_col='asset_return' (or
    reconstruct from benchmark_equity) and equity_col='benchmark_equity'.
    """
    returns = backtest_result[returns_col]
    equity = backtest_result[equity_col]

    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1
    cagr = _annualized_return(returns)
    ann_vol = _annualized_vol(returns)
    sharpe = sharpe_ratio(returns, risk_free_rate)
    sortino = sortino_ratio(returns, risk_free_rate)
    mdd = max_drawdown(equity)
    calmar = calmar_ratio(returns, equity)
    wr = win_rate(returns)

    result = {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Max Drawdown": mdd,
        "Win Rate (daily)": wr,
    }

    if not is_benchmark:
        result.update(compute_trade_stats(backtest_result))

    return result


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    results: dict mapping strategy name -> metrics dict (from
    summarize_performance). Returns a tidy comparison DataFrame.
    """
    return pd.DataFrame(results).T


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_loader import load_raw_sp500
    from preprocessing import build_feature_pipeline
    from strategies import ma_crossover_signal, mean_reversion_signal
    from backtester import run_backtest

    raw = load_raw_sp500()
    processed = build_feature_pipeline(raw)

    ma_signal = ma_crossover_signal(processed, 20, 100)
    mr_signal = mean_reversion_signal(processed, 20, -2.0, 0.0)

    ma_bt = run_backtest(processed, ma_signal)
    mr_bt = run_backtest(processed, mr_signal)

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

    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print(table.T)
