"""
visualization.py

Reusable Plotly chart builders shared by the research notebook and the
Streamlit dashboard, so both present identical visuals from the same code
path (no duplicated/inconsistent charting logic).
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def price_with_moving_averages(df, price_col="Close", ma_cols=("ma_20", "ma_63", "ma_252"), title="Price with Moving Averages"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df[price_col], name=price_col, line=dict(width=1.2)))
    for ma_col in ma_cols:
        if ma_col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[ma_col], name=ma_col, line=dict(width=1)))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price", height=450)
    return fig


def cumulative_return_chart(df, col="cumulative_return", title="Cumulative Return"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df[col], name="Cumulative Return"))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Growth of $1", height=400)
    return fig


def drawdown_chart(df, col="drawdown", title="Drawdown"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df[col] * 100, name="Drawdown (%)",
        fill="tozeroy", line=dict(color="firebrick", width=1),
    ))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Drawdown (%)", height=350)
    return fig


def rolling_volatility_chart(df, col="roll_vol_63", title="Rolling Annualized Volatility (63d)"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df[col] * 100, name="Ann. Volatility (%)", line=dict(color="darkorange")))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Volatility (%)", height=350)
    return fig


def equity_curve_comparison(backtest_result, strategy_col="strategy_equity", benchmark_col="benchmark_equity", title="Strategy vs Buy & Hold"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=backtest_result.index, y=backtest_result[strategy_col], name="Strategy"))
    fig.add_trace(go.Scatter(x=backtest_result.index, y=backtest_result[benchmark_col], name="Buy & Hold Benchmark", line=dict(dash="dash")))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Equity ($)", height=450, yaxis_type="log")
    return fig


def signal_overlay_chart(df, backtest_result, price_col="Close", title="Price with Position Overlay"):
    """Shade the periods where the strategy is long."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df[price_col], name=price_col, line=dict(color="black", width=1)))

    position = backtest_result["position"].fillna(0)
    in_pos = position == 1
    # Build shaded regions for contiguous long periods
    shapes = []
    start = None
    for i in range(len(position)):
        if in_pos.iloc[i] and start is None:
            start = position.index[i]
        elif not in_pos.iloc[i] and start is not None:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=start, x1=position.index[i], y0=0, y1=1,
                                fillcolor="lightgreen", opacity=0.25, line_width=0))
            start = None
    if start is not None:
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=start, x1=position.index[-1], y0=0, y1=1,
                            fillcolor="lightgreen", opacity=0.25, line_width=0))

    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price", height=450, shapes=shapes)
    return fig


def regime_distribution_chart(regime_pct, title="Regime Distribution"):
    fig = go.Figure(data=[go.Bar(x=regime_pct.index, y=regime_pct.values * 100)])
    fig.update_layout(title=title, xaxis_title="Regime", yaxis_title="% of Trading Days", height=350)
    return fig
