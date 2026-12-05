"""Page composition. Figures stay in figures.py; this file only arranges them."""

from __future__ import annotations

import numpy as np
from dash import dcc, html

from qmsdt.dashboard.figures import (
    amihud,
    depth_heatmap,
    depth_profile,
    dollar_risk,
    drawdown_distribution,
    execution_frontier,
    execution_paths,
    fan_chart,
    garch_vol,
    hmm_posterior,
    kyle_scatter,
    liquidity_waterfall,
    ofi_and_mid,
    price_and_drawdown,
    quote_path,
    return_histogram,
    seasonality,
    spreads,
    terminal_distributions,
    vol_bars,
    vpin_path,
)
from qmsdt.dashboard.theme import GRAPH_CONFIG
from qmsdt.format import bps, days, number, pct
from qmsdt.viewmodel import ClientView


def render_page(view: ClientView, page: str) -> html.Div:
    if page == "microstructure":
        children = _microstructure(view)
    elif page == "stochastic":
        children = _stochastic(view)
    elif page == "risk":
        children = _risk(view)
    else:
        children = _overview(view)
    return html.Div(className="grid", children=children)


def _overview(view: ClientView) -> list:
    study = view.study
    return [
        _card("Reading", None, _brief([view.lede]), span=True),
        _card(
            "Close and drawdown",
            "Shaded bands are the stressed state of the two-state Gaussian HMM.",
            price_and_drawdown(study),
            span=True,
        ),
        _card(
            "Conditional volatility",
            f"GARCH(1,1) persistence {number(study.garch.persistence, 3)}, half-life {days(study.garch.half_life_days)}.",
            garch_vol(study),
        ),
        _card(
            "VPIN",
            f"Latest {number(study.vpin_last, 2)}, sample percentile {pct(study.vpin_percentile, 0)}.",
            vpin_path(study),
        ),
    ]


def _microstructure(view: ClientView) -> list:
    study = view.study
    return [
        _card(
            "Effective spread",
            f"Roll on log prints {bps(study.roll_tape.spread)}. Corwin-Schultz average {bps(study.corwin.spread)}.",
            spreads(study),
        ),
        _card(
            "Kyle regression",
            "Permanent impact in the simulated book. The dashed line is the planted slope.",
            kyle_scatter(study),
        ),
        _card(
            "Variance estimators",
            f"Jump share of close-to-close quadratic variation: {pct(study.volatility.jump_share)}.",
            vol_bars(study),
        ),
        _card(
            "Intraday seasonality",
            "Volume and absolute return by time of day, divided by the session mean.",
            seasonality(study),
        ),
        _card("Depth at the close of the simulation", "Five price levels on each side of the touch.", depth_profile(study)),
        _card("Quotes and microprice", "Last 500 events of the simulated session.", quote_path(study)),
        _card("Simulated depth through the session", None, depth_heatmap(study), span=True),
        _card("Amihud illiquidity", "Trailing 21-session mean of |return| / dollar volume, times 10^6.", amihud(study)),
        _card("Order-flow imbalance", "Cont, Kukanov and Stoikov imbalance, accumulated, against the mid.", ofi_and_mid(study)),
    ]


def _stochastic(view: ClientView) -> list:
    study = view.study
    return [
        _card("Fitted dynamics", study.variance_proxy_name.capitalize() + " feeds the OU and Heston moment match.", _params(study), span=True),
        _card("GBM, one-year fan", f"μ {pct(study.gbm.mu)} · σ {pct(study.gbm.sigma)}", fan_chart(study.fan_gbm, "Price")),
        _card(
            "Heston price fan",
            f"κ {number(study.heston.kappa, 2)} · θ {number(study.heston.theta, 3)} · ξ {number(study.heston.xi, 2)} · ρ {number(study.heston.rho, 2)}",
            fan_chart(study.fan_heston, "Price"),
        ),
        _card(
            "Heston variance fan",
            "Bands are the simulated variance, drawn as annualized volatility.",
            fan_chart(
                study.fan_variance,
                "Ann. vol %",
                transform=lambda values: np.sqrt(np.maximum(values, 0.0)) * 100.0,
                color="#8eb4c8",
            ),
        ),
        _card("Filtered regime probability", f"Latest state: {study.hmm.state_name()} ({pct(study.hmm.current_posterior, 0)}).", hmm_posterior(study)),
        _card(
            "One-year terminal return",
            f"Merton intensity {number(study.merton.lam, 1)} jumps/year. Excess kurtosis of daily log returns {number(study.excess_kurtosis, 2)}.",
            terminal_distributions(study),
        ),
        _card(
            "Conditional volatility",
            f"Half-life of a GARCH shock: {days(study.garch.half_life_days)}.",
            garch_vol(study),
            span=True,
        ),
    ]


def _risk(view: ClientView) -> list:
    return [
        _card("What this means for a book of this size", None, _brief(view.paragraphs[1:]), span=True),
        _card(
            "Daily return distribution",
            f"Lines mark the {pct(view.alpha, 0)} historical VaR and CVaR.",
            return_histogram(view),
        ),
        _card("Losses on the stated notional", "LVaR here adds half the smoothed Corwin-Schultz spread to historical VaR.", dollar_risk(view)),
        _card("Liquidity-adjusted VaR", "Bangia, Diebold, Schuermann and Stroughair decomposition.", liquidity_waterfall(view)),
        _card(
            "Bootstrap distribution of the one-year maximum drawdown",
            "Paths resample the loaded daily returns. The line is the sample's own maximum drawdown.",
            drawdown_distribution(view),
        ),
        _card(
            "Almgren-Chriss inventory",
            f"Selected urgency κT = {number(view.urgency, 2)}. Permanent impact does not change the shape.",
            execution_paths(view),
        ),
        _card(
            "Execution frontier",
            f"Expected shortfall {number(view.execution.cost_bps, 1)} bp at the selected point.",
            execution_frontier(view),
        ),
    ]


def _card(title: str, subtitle: str | None, body, span: bool = False) -> html.Div:
    if hasattr(body, "update_layout"):
        height = int(getattr(body.layout, "height", None) or 320)
        content = dcc.Graph(
            figure=body,
            config=GRAPH_CONFIG,
            className="chart",
            style={"height": f"{height}px", "width": "100%"},
        )
    else:
        content = body
    return html.Div(
        className="card span-2" if span else "card",
        children=[
            html.Div(
                className="card-head",
                children=[
                    html.H3(title),
                    html.P(subtitle) if subtitle else None,
                ],
            ),
            content,
        ],
    )


def _brief(paragraphs: list[str]) -> html.Div:
    return html.Div(className="brief", children=[html.P(text) for text in paragraphs])


def _params(study) -> html.Table:
    ou = (
        f"κ {number(study.ou.kappa, 2)} / year · half-life {days(study.ou.half_life_days)} · R² {number(study.ou.r_squared, 2)}"
        if study.ou.valid
        else "no positive finite half-life in this sample"
    )
    rows = [
        ("GBM", f"μ {pct(study.gbm.mu)} · σ {pct(study.gbm.sigma)}"),
        ("Ornstein-Uhlenbeck", ou),
        (
            "Heston moment match",
            f"κ {number(study.heston.kappa, 2)} · θ {number(study.heston.theta, 4)} · ξ {number(study.heston.xi, 2)} · ρ {number(study.heston.rho, 2)}",
        ),
        (
            "Merton threshold",
            f"λ {number(study.merton.lam, 2)} / year · μ_J {pct(study.merton.mu_j)} · diffusion σ {pct(study.merton.sigma)} · σ_J {pct(study.merton.sigma_j)} · {study.merton.n_jumps} exceedances",
        ),
        (
            "GARCH(1,1)",
            f"ω {number(study.garch.omega, 4)} · α {number(study.garch.alpha, 3)} · β {number(study.garch.beta, 3)} · persistence {number(study.garch.persistence, 3)}",
        ),
        (
            "Gaussian HMM",
            f"P(stay calm) {pct(study.hmm.transition[0, 0], 1)} · P(stay stressed) {pct(study.hmm.transition[1, 1], 1)} · "
            f"state vol {pct(float(np_sqrt(study.hmm.variances[0]) * np_sqrt_year()))} / {pct(float(np_sqrt(study.hmm.variances[1]) * np_sqrt_year()))}",
        ),
    ]
    return html.Table(
        className="params",
        children=[
            html.Tbody(
                [html.Tr([html.Td(name, className="param-name"), html.Td(value)]) for name, value in rows]
            )
        ],
    )


def np_sqrt(value: float) -> float:
    import math

    return math.sqrt(value)


def np_sqrt_year() -> float:
    import math

    return math.sqrt(252.0)
