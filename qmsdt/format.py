"""Display formatters for the terminal and the text report."""

from __future__ import annotations

import math


def finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def pct(value: float, digits: int = 2) -> str:
    if not finite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def bps(value: float, digits: int = 1) -> str:
    """Format a proportional quantity (0.0004 = 4 bp)."""
    if not finite(value):
        return "n/a"
    return f"{value * 1e4:.{digits}f} bp"


def dollars(value: float) -> str:
    if not finite(value):
        return "n/a"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def number(value: float, digits: int = 2) -> str:
    if not finite(value):
        return "n/a"
    magnitude = abs(value)
    if magnitude != 0 and (magnitude < 1e-3 or magnitude >= 1e6):
        return f"{value:.3g}"
    return f"{value:,.{digits}f}"


def days(value: float, digits: int = 1) -> str:
    if not finite(value):
        return "n/a"
    return f"{value:.{digits}f} sessions"
