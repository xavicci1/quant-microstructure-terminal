"""Plotly figures for each terminal page."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qmsdt.dashboard.theme import CLAY, GOLD, GOLD_DIM, MIST, SAGE, STEEL, finish
from qmsdt.microstructure.flow import order_flow_imbalance
from qmsdt.study import Study
from qmsdt.viewmodel import ClientView


def price_and_drawdown(study: Study) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.04,
    )
    fig.add_trace(
        go.Scatter(x=study.dates, y=study.close, name="Close", line={"color": GOLD, "width": 1.6}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=study.dates,
            y=study.drawdown * 100.0,
            name="Drawdown",
            fill="tozeroy",
            line={"color": CLAY, "width": 1.0},
            fillcolor="rgba(208,138,132,0.18)",
        ),
        row=2,
        col=1,
    )
    for start, end in _runs(study.dates, study.states_on_dates, target=1):
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor="rgba(208,138,132,0.14)",
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="DD %", row=2, col=1)
    return finish(fig, height=420)


def garch_vol(study: Study) -> go.Figure:
    annualized = study.garch.conditional_vol * np.sqrt(252.0) * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=study.garch_dates,
            y=annualized,
            name="GARCH vol",
            line={"color": STEEL, "width": 1.4},
        )
    )
    fig.update_yaxes(title_text="Ann. vol %")
    return finish(fig, height=300)


def vpin_path(study: Study) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=study.vpin_values,
            name="VPIN",
            line={"color": GOLD, "width": 1.4},
        )
    )
    fig.add_hline(y=float(np.quantile(study.vpin_values, 0.80)), line_dash="dot", line_color=CLAY, annotation_text="80th pct")
    fig.update_xaxes(title_text="Volume bucket")
    fig.update_yaxes(title_text="VPIN", range=[0, 1])
    return finish(fig, height=300)


def spreads(study: Study) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=study.dates,
            y=study.roll_rolling_bps,
            name="Roll, 21 sessions",
            line={"color": STEEL, "width": 1.3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=study.cs_smooth_dates,
            y=np.asarray(study.cs_smooth, dtype=float) * 1e4,
            name="Corwin-Schultz, 21-session mean",
            line={"color": GOLD, "width": 1.3},
        )
    )
    fig.update_yaxes(title_text="Spread, bp")
    return finish(fig)


def kyle_scatter(study: Study) -> go.Figure:
    change = np.diff(study.book.mid)
    flow = study.book.signed_volume[1:]
    sample = np.linspace(0, change.size - 1, num=min(700, change.size), dtype=int)
    xs = np.linspace(np.quantile(flow, 0.05), np.quantile(flow, 0.95), 40)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=flow[sample],
            y=change[sample],
            mode="markers",
            name="Event",
            marker={"size": 5, "color": STEEL, "opacity": 0.28},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=study.kyle.intercept + study.kyle.lam * xs,
            mode="lines",
            name="Estimated",
            line={"color": GOLD, "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=study.kyle.intercept + study.planted_book_lambda * xs,
            mode="lines",
            name="Planted slope",
            line={"color": CLAY, "width": 1.5, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="Signed shares")
    fig.update_yaxes(title_text="Mid change")
    return finish(fig)


def depth_profile(study: Study) -> go.Figure:
    book = study.book
    levels = book.depth_bid.shape[1]
    bid_px = book.bid[-1] - np.arange(levels) * book.tick
    ask_px = book.ask[-1] + np.arange(levels) * book.tick
    fig = go.Figure()
    fig.add_trace(
        go.Bar(y=bid_px, x=-book.depth_bid[-1], orientation="h", name="Bid", marker_color=SAGE)
    )
    fig.add_trace(
        go.Bar(y=ask_px, x=book.depth_ask[-1], orientation="h", name="Ask", marker_color=CLAY)
    )
    fig.update_layout(barmode="relative")
    fig.update_xaxes(title_text="Shares (bid shown to the left)")
    fig.update_yaxes(title_text="Price")
    return finish(fig)


def quote_path(study: Study) -> go.Figure:
    book = study.book
    start = max(book.mid.size - 500, 0)
    sl = slice(start, None)
    size = book.bid_size[sl] + book.ask_size[sl]
    micro = (book.ask_size[sl] * book.bid[sl] + book.bid_size[sl] * book.ask[sl]) / np.maximum(size, 1e-9)
    x = np.arange(book.mid.size)[sl]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=book.ask[sl], name="Ask", line={"color": CLAY, "width": 1}))
    fig.add_trace(go.Scatter(x=x, y=book.bid[sl], name="Bid", line={"color": SAGE, "width": 1}))
    fig.add_trace(go.Scatter(x=x, y=book.mid[sl], name="Mid", line={"color": MIST, "width": 1.2}))
    fig.add_trace(go.Scatter(x=x, y=micro, name="Microprice", line={"color": GOLD, "width": 1.2}))
    fig.update_xaxes(title_text="Event")
    fig.update_yaxes(title_text="Price")
    return finish(fig)


def depth_heatmap(study: Study) -> go.Figure:
    book = study.book
    step = max(book.mid.size // 180, 1)
    bid = book.depth_bid[::step]
    ask = book.depth_ask[::step]
    grid = np.concatenate([bid[:, ::-1], ask], axis=1).T
    levels = bid.shape[1]
    labels = [f"B{level}" for level in range(levels, 0, -1)] + [f"A{level}" for level in range(1, levels + 1)]
    fig = go.Figure(
        go.Heatmap(
            z=grid,
            y=labels,
            colorscale=[[0.0, "#10151c"], [0.45, "#3d4e63"], [1.0, GOLD]],
            showscale=False,
            hovertemplate="Level %{y}<br>Shares %{z:.0f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Event, subsampled")
    return finish(fig, height=280)


def seasonality(study: Study) -> go.Figure:
    minute = study.seasonality.minute_of_day
    labels = [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in minute]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=study.seasonality.volume_factor, name="Volume", line={"color": GOLD}))
    fig.add_trace(
        go.Scatter(x=labels, y=study.seasonality.abs_return_factor, name="|return|", line={"color": STEEL})
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#5c6b7c")
    fig.update_yaxes(title_text="Factor vs session mean")
    fig.update_xaxes(nticks=8)
    return finish(fig)


def vol_bars(study: Study) -> go.Figure:
    vol = study.volatility
    labels = ["Close-to-close", "Intraday RV", "Bipower", "Two-scale", "Kernel"]
    values = [
        vol.close_to_close,
        vol.rv_intraday,
        vol.bipower_intraday,
        vol.two_scale,
        vol.kernel,
    ]
    fig = go.Figure(go.Bar(x=labels, y=np.array(values) * 100.0, marker_color=[MIST, STEEL, SAGE, GOLD, CLAY]))
    fig.update_yaxes(title_text="Annualized vol %")
    return finish(fig)


def amihud(study: Study) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=study.amihud_dates,
            y=study.amihud_rolling * 1e6,
            name="Amihud × 10^6",
            line={"color": STEEL, "width": 1.3},
        )
    )
    fig.update_yaxes(title_text="Amihud × 10^6")
    return finish(fig)


def ofi_and_mid(study: Study) -> go.Figure:
    book = study.book
    imbalance = np.cumsum(order_flow_imbalance(book.bid, book.ask, book.bid_size, book.ask_size))
    start = max(imbalance.size - 700, 0)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(y=book.mid[1:][start:], name="Mid", line={"color": GOLD, "width": 1.3}),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(y=imbalance[start:], name="Cumulative OFI", line={"color": STEEL, "width": 1.2}),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Mid", secondary_y=False)
    fig.update_yaxes(title_text="OFI", secondary_y=True)
    return finish(fig)


def fan_chart(fan, title_y: str, transform=None, color: str = GOLD) -> go.Figure:
    def y(values):
        array = np.asarray(values, dtype=float)
        return transform(array) if transform is not None else array

    x = np.arange(fan.p50.size)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y(fan.p95), line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y(fan.p05),
            fill="tonexty",
            fillcolor=GOLD_DIM,
            line={"width": 0},
            name="5–95%",
            hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=x, y=y(fan.p75), line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y(fan.p25),
            fill="tonexty",
            fillcolor="rgba(198,161,91,0.28)",
            line={"width": 0},
            name="25–75%",
            hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=x, y=y(fan.p50), name="Median", line={"color": color, "width": 1.8}))
    fig.update_xaxes(title_text="Sessions ahead")
    fig.update_yaxes(title_text=title_y)
    return finish(fig)


def hmm_posterior(study: Study) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=study.garch_dates,
            y=study.hmm.posterior[:, -1],
            name="P(stressed)",
            fill="tozeroy",
            line={"color": CLAY, "width": 1.2},
            fillcolor="rgba(208,138,132,0.20)",
        )
    )
    fig.update_yaxes(title_text="Posterior", range=[0, 1])
    return finish(fig)


def terminal_distributions(study: Study) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=study.gbm_terminal * 100.0,
            name="GBM",
            histnorm="probability density",
            opacity=0.65,
            marker_color=STEEL,
            nbinsx=40,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=study.merton_terminal * 100.0,
            name="Merton",
            histnorm="probability density",
            opacity=0.55,
            marker_color=GOLD,
            nbinsx=40,
        )
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="One-year simple return %")
    fig.update_yaxes(title_text="Density")
    return finish(fig)


def return_histogram(view: ClientView) -> go.Figure:
    returns = view.study.simple_returns * 100.0
    fig = go.Figure(go.Histogram(x=returns, nbinsx=40, marker_color=STEEL, name="Daily return"))
    var = -view.risk.var_1d * 100.0
    cvar = -view.risk.cvar_1d * 100.0
    fig.add_vline(x=var, line_color=GOLD, annotation_text="VaR")
    fig.add_vline(x=cvar, line_color=CLAY, annotation_text="CVaR")
    fig.update_xaxes(title_text="Daily simple return %")
    fig.update_yaxes(title_text="Sessions")
    return finish(fig)


def dollar_risk(view: ClientView) -> go.Figure:
    notion = view.notional
    risk = view.risk
    labels = ["1d VaR", "1d CVaR", "1d LVaR", "10d VaR", "10d CVaR"]
    values = [
        risk.var_1d * notion,
        risk.cvar_1d * notion,
        risk.liquidity.lvar_half_spread * notion,
        risk.var_10d * notion,
        risk.cvar_10d * notion,
    ]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=[STEEL, CLAY, GOLD, STEEL, CLAY]))
    fig.update_yaxes(title_text="Dollars")
    return finish(fig)


def liquidity_waterfall(view: ClientView) -> go.Figure:
    notion = view.notional
    liq = view.risk.liquidity
    fig = go.Figure(
        go.Waterfall(
            x=["Historical VaR", "Half-spread", "Spread volatility", "Liquidity-adjusted VaR"],
            y=[liq.var * notion, liq.half_spread * notion, liq.spread_vol_addon * notion, liq.lvar_bangia * notion],
            measure=["absolute", "relative", "relative", "total"],
            increasing={"marker": {"color": CLAY}},
            totals={"marker": {"color": GOLD}},
            connector={"line": {"color": "#5c6b7c"}},
        )
    )
    fig.update_yaxes(title_text="Dollars")
    return finish(fig)


def drawdown_distribution(view: ClientView) -> go.Figure:
    sample = view.study.max_drawdowns * 100.0
    historical = view.study.drawdown.min() * 100.0
    fig = go.Figure(go.Histogram(x=sample, nbinsx=40, marker_color=STEEL, name="Bootstrap max DD"))
    fig.add_vline(x=historical, line_color=GOLD, annotation_text="Sample")
    fig.update_xaxes(title_text="One-year maximum drawdown %")
    fig.update_yaxes(title_text="Paths")
    return finish(fig)


def execution_paths(view: ClientView) -> go.Figure:
    execution = view.execution
    fig = go.Figure()
    colors = [SAGE, GOLD, CLAY]
    for row, label, color in zip(execution.comparison_remaining, execution.comparison_labels, colors, strict=True):
        fig.add_trace(
            go.Scatter(
                x=execution.times,
                y=row / execution.shares * 100.0,
                name=label,
                line={"color": color, "width": 1.8},
            )
        )
    fig.update_xaxes(title_text="Session")
    fig.update_yaxes(title_text="Shares remaining %")
    return finish(fig)


def execution_frontier(view: ClientView) -> go.Figure:
    execution = view.execution
    notion = execution.notional
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=execution.frontier_std / notion * 1e4,
            y=execution.frontier_cost / notion * 1e4,
            mode="lines+markers",
            name="Frontier",
            line={"color": STEEL},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[np.sqrt(execution.cost_variance) / notion * 1e4],
            y=[execution.cost_bps],
            mode="markers",
            name="Selected",
            marker={"size": 12, "color": GOLD, "symbol": "diamond"},
        )
    )
    fig.update_xaxes(title_text="Shortfall std, bp")
    fig.update_yaxes(title_text="Expected shortfall, bp")
    return finish(fig)


def _runs(dates, states, target: int):
    start = None
    for index, state in enumerate(states):
        if state == target and start is None:
            start = dates[index]
        elif state != target and start is not None:
            yield start, dates[index]
            start = None
    if start is not None:
        yield start, dates[-1]
