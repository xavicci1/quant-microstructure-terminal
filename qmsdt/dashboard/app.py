"""Local terminal. One process, one study cache, four pages."""

from __future__ import annotations

import re
from pathlib import Path

from urllib.parse import parse_qs

from dash import Dash, Input, Output, dcc, html
from dash.exceptions import PreventUpdate

from qmsdt.dashboard.pages import render_page
from qmsdt.study import get_study
from qmsdt.viewmodel import ClientView, client_view

ASSETS = str(Path(__file__).resolve().parent / "assets")
VIEWS = ("overview", "microstructure", "stochastic", "risk")
_SYMBOL = re.compile(r"[A-Za-z0-9.\-^=]{1,12}")

INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
    {%metas%}
    <title>QMSD Terminal</title>
    {%favicon%}
    {%css%}
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
</head>
<body>
    {%app_entry%}
    <footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>
"""


def create_app() -> Dash:
    app = Dash(__name__, assets_folder=ASSETS, title="QMSD Terminal", update_title=None)
    app.index_string = INDEX
    app.layout = _layout
    _register(app)
    return app


def _layout():
    args = _request_args()
    symbol = _symbol(args.get("symbol"))
    source = args.get("source") or "auto"
    if source not in {"auto", "yahoo", "synthetic"}:
        source = "auto"
    page = args.get("view") or "overview"
    if page not in VIEWS:
        page = "overview"
    seed = _int(args.get("seed"), 7)
    notional = _float(args.get("notional"), 1_000_000.0)
    alpha = 0.99 if args.get("alpha") in {"0.99", "99"} else 0.95
    horizon = _int(args.get("horizon"), 5)
    urgency = _float(args.get("urgency"), 1.5)
    temporary = _float(args.get("temp_bps"), 8.0)
    permanent = _float(args.get("perm_bps"), 4.0)
    view = _build(symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency, verbose=True)
    return _shell(view, page, symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency)


def _register(app: Dash) -> None:
    @app.callback(
        Output("view", "value"),
        Output("symbol", "value"),
        Output("source", "value"),
        Input("url", "search"),
    )
    def apply_query(search: str | None):
        # The layout request does not see the page query string. The location
        # component does, and that is what selects the page for a direct link.
        if not search:
            raise PreventUpdate
        params = parse_qs(search[1:] if search.startswith("?") else search)

        def pick(name: str, default: str) -> str:
            values = params.get(name)
            return values[0] if values else default

        page = pick("view", "overview")
        if page not in VIEWS:
            page = "overview"
        source = pick("source", "auto")
        if source not in {"auto", "yahoo", "synthetic"}:
            source = "auto"
        return page, _symbol(pick("symbol", "SPY")), source

    @app.callback(
        Output("metrics", "children"),
        Output("badge", "children"),
        Output("note", "children"),
        Output("page", "children"),
        Input("view", "value"),
        Input("symbol", "value"),
        Input("source", "value"),
        Input("seed", "value"),
        Input("notional", "value"),
        Input("alpha", "value"),
        Input("horizon", "value"),
        Input("urgency", "value"),
        Input("temp-bps", "value"),
        Input("perm-bps", "value"),
        prevent_initial_call=True,
    )
    def refresh(page, symbol, source, seed, notional, alpha, horizon, urgency, temporary, permanent):
        if page not in VIEWS:
            page = "overview"
        view = _build(
            _symbol(symbol),
            source if source in {"auto", "yahoo", "synthetic"} else "auto",
            _int(seed, 7),
            _float(notional, 1_000_000.0),
            float(alpha) if str(alpha) in {"0.95", "0.99"} else 0.95,
            _int(horizon, 5),
            _float(temporary, 8.0),
            _float(permanent, 4.0),
            _float(urgency, 1.5),
            verbose=False,
        )
        return _metrics(view), _badge(view), view.study.market.note, render_page(view, page)


def _build(symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency, verbose: bool) -> ClientView:
    try:
        study = get_study(symbol, source=source, seed=seed, verbose=verbose)
        return client_view(
            study,
            notional=notional,
            alpha=alpha,
            horizon_days=horizon,
            temporary_bps=temporary,
            permanent_bps=permanent,
            urgency=urgency,
        )
    except Exception as exc:  # surface a failed study instead of a blank page
        raise RuntimeError(str(exc)) from exc


def _shell(view, page, symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency) -> html.Div:
    return html.Div(
        className="app",
        children=[
            dcc.Location(id="url", refresh=False),
            html.Header(
                className="topbar",
                children=[
                    html.Div(
                        className="brand",
                        children=[
                            html.Span(className="mark"),
                            html.Div(
                                children=[
                                    html.Div("QMSD TERMINAL", className="kicker"),
                                    html.Div(
                                        "Quantitative microstructure and stochastic dynamics",
                                        className="product",
                                    ),
                                ]
                            ),
                        ],
                    ),
                    html.Div(
                        className="who",
                        children=[
                            html.Div("Xavier Cabré", className="author"),
                            html.Div(id="badge", className="badge", children=_badge(view)),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="body",
                children=[
                    html.Aside(className="sidebar", children=_controls(
                        symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency, page
                    )),
                    html.Main(
                        className="main",
                        children=[
                            html.Div(id="metrics", className="metrics", children=_metrics(view)),
                            html.P(id="note", className="note", children=view.study.market.note),
                            dcc.Tabs(
                                id="view",
                                value=page,
                                className="tabs",
                                parent_className="tabs-parent",
                                content_className="tabs-hidden",
                                children=[
                                    dcc.Tab(label="Overview", value="overview", className="tab", selected_className="tab tab-on"),
                                    dcc.Tab(label="Microstructure", value="microstructure", className="tab", selected_className="tab tab-on"),
                                    dcc.Tab(label="Stochastic dynamics", value="stochastic", className="tab", selected_className="tab tab-on"),
                                    dcc.Tab(label="Portfolio risk", value="risk", className="tab", selected_className="tab tab-on"),
                                ],
                            ),
                            html.Div(id="page", children=render_page(view, page)),
                            html.Footer(
                                className="footer",
                                children=(
                                    "Research terminal. Not investment advice. "
                                    "Daily bars from Yahoo Finance when the feed answers; otherwise a seeded synthetic tape. "
                                    "The limit-order book is simulated. Formulas and sources are in the README."
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


def _controls(symbol, source, seed, notional, alpha, horizon, temporary, permanent, urgency, page) -> list:
    del page
    return [
        html.Div("Market", className="group"),
        _field("Symbol", dcc.Input(id="symbol", value=symbol, type="text", debounce=True, className="field")),
        _field(
            "Source",
            dcc.RadioItems(
                id="source",
                options=[
                    {"label": "Auto", "value": "auto"},
                    {"label": "Yahoo", "value": "yahoo"},
                    {"label": "Synthetic", "value": "synthetic"},
                ],
                value=source,
                className="radios",
                inputClassName="radio-input",
                labelClassName="radio-label",
            ),
        ),
        _field("Seed", dcc.Input(id="seed", value=seed, type="number", min=0, step=1, debounce=True, className="field")),
        html.Div("Portfolio", className="group"),
        _field("Notional", dcc.Input(id="notional", value=notional, type="number", min=1000, step=1000, debounce=True, className="field")),
        _field(
            "Confidence",
            dcc.RadioItems(
                id="alpha",
                options=[{"label": "95%", "value": 0.95}, {"label": "99%", "value": 0.99}],
                value=alpha,
                className="radios",
                inputClassName="radio-input",
                labelClassName="radio-label",
            ),
        ),
        html.Div("Execution", className="group"),
        _field("Horizon, sessions", dcc.Slider(id="horizon", min=1, max=10, step=1, value=horizon, marks={1: "1", 5: "5", 10: "10"})),
        _field("Urgency, κT", dcc.Slider(id="urgency", min=0.3, max=6, step=0.1, value=urgency, marks={0.3: "0.3", 1.5: "1.5", 4: "4", 6: "6"})),
        _field("Temporary impact, bp", dcc.Input(id="temp-bps", value=temporary, type="number", min=0, step=1, debounce=True, className="field")),
        _field("Permanent impact, bp", dcc.Input(id="perm-bps", value=permanent, type="number", min=0, step=1, debounce=True, className="field")),
        html.P(
            "Temporary impact is the cost, in basis points of notional, of finishing the whole order in one session at a constant rate. Permanent impact is the cost of the whole order, paid by every schedule.",
            className="help",
        ),
    ]


def _field(label: str, control) -> html.Div:
    return html.Div(className="field-block", children=[html.Label(label), control])


def _metrics(view: ClientView) -> list:
    return [
        html.Div(className="metric", children=[html.Div(label, className="metric-label"), html.Div(value, className="metric-value")])
        for label, value in view.metrics
    ]


def _badge(view: ClientView) -> str:
    daily = view.study.market.daily_source
    intra = view.study.market.intraday_source
    if daily == "yahoo" and intra == "yahoo":
        return "Yahoo Finance"
    if daily == "yahoo":
        return "Yahoo daily · synthetic intraday"
    return "Synthetic tape"


def _request_args():
    from flask import has_request_context, request

    if has_request_context():
        return request.args
    return {}


def _symbol(raw: str | None) -> str:
    text = (raw or "SPY").strip().upper()
    return text if _SYMBOL.fullmatch(text) else "SPY"


def _float(raw, default: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value == value else default


def _int(raw, default: int) -> int:
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default
