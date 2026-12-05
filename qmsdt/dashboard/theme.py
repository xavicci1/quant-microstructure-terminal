"""Colors and Plotly defaults for the terminal."""

from __future__ import annotations

import plotly.graph_objects as go

GOLD = "#c6a15b"
GOLD_DIM = "rgba(198,161,91,0.18)"
STEEL = "#8eb4c8"
CLAY = "#d08a84"
SAGE = "#8fbfa3"
MIST = "#c5ced9"
MUTED = "#8b97a8"
GRID = "#243040"
INK = "#10151c"

GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}


def finish(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, Segoe UI, sans-serif", "color": MIST, "size": 12},
        margin={"l": 52, "r": 18, "t": 28, "b": 36},
        height=height,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": MUTED},
        },
        hoverlabel={"bgcolor": "#18202b", "bordercolor": "#2c3a4c", "font": {"color": MIST, "size": 12}},
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont={"size": 11})
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont={"size": 11})
    return fig
