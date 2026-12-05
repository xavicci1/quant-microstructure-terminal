"""Bid-ask spread estimators that do not need a quote feed.

Roll (1984) recovers an effective spread from the negative serial covariance of
price changes. Corwin and Schultz (2012) recover a proportional spread from
daily high and low prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RollEstimate:
    """Spread in the same units as the input series."""

    spread: float
    covariance: float
    n_obs: int


@dataclass(frozen=True)
class CorwinSchultzEstimate:
    """Proportional spread (0.0004 means 4 basis points)."""

    spread: float
    pair_spreads: np.ndarray
    n_obs: int


def roll_spread(prices: np.ndarray) -> RollEstimate:
    """Roll (1984) spread, 2 * sqrt(max(-Cov(dp_t, dp_{t-1}), 0)).

    On log prices the result is a proportional spread. On raw prices it is a
    dollar spread. A non-negative serial covariance, which is common when the
    true spread is small relative to the efficient-price variance, returns a
    spread of zero.
    """
    series = np.asarray(prices, dtype=float)
    series = series[np.isfinite(series)]
    changes = np.diff(series)
    if changes.size < 3:
        raise ValueError("Roll spread needs at least four finite prices")
    lagged = changes[:-1]
    current = changes[1:]
    lagged = lagged - lagged.mean()
    current = current - current.mean()
    covariance = float(np.dot(lagged, current) / (lagged.size - 1))
    scale = float(np.dot(changes, changes))
    # Ignore a negative covariance that is numerical dust relative to the series.
    if covariance < 0.0 and -covariance > 1e-12 * max(scale, 1.0):
        spread = 2.0 * math_sqrt(-covariance)
    else:
        spread = 0.0
    return RollEstimate(spread=spread, covariance=covariance, n_obs=int(changes.size))


def math_sqrt(value: float) -> float:
    return float(np.sqrt(value))


def corwin_schultz(high: np.ndarray, low: np.ndarray) -> CorwinSchultzEstimate:
    """Corwin-Schultz (2012) proportional spread from high and low prices.

    For each adjacent pair of sessions,

        beta  = ln(H_t/L_t)^2 + ln(H_{t+1}/L_{t+1})^2
        gamma = ln(H_{t,t+1}/L_{t,t+1})^2
        alpha = (sqrt(2) + 1) * (sqrt(beta) - sqrt(gamma))
        S     = 2 (e^alpha - 1) / (1 + e^alpha)

    Negative alphas are set to zero before averaging, which is the usual
    practitioner adjustment and biases the average slightly upward.
    """
    high_arr = np.asarray(high, dtype=float)
    low_arr = np.asarray(low, dtype=float)
    if high_arr.shape != low_arr.shape:
        raise ValueError("high and low must have the same shape")
    valid = (
        np.isfinite(high_arr)
        & np.isfinite(low_arr)
        & (high_arr > 0.0)
        & (low_arr > 0.0)
        & (high_arr >= low_arr)
    )
    high_arr = high_arr[valid]
    low_arr = low_arr[valid]
    if high_arr.size < 3:
        raise ValueError("Corwin-Schultz needs at least three valid sessions")

    beta_day = np.log(high_arr / low_arr) ** 2
    beta = beta_day[:-1] + beta_day[1:]
    two_day_high = np.maximum(high_arr[:-1], high_arr[1:])
    two_day_low = np.minimum(low_arr[:-1], low_arr[1:])
    gamma = np.log(two_day_high / two_day_low) ** 2
    alpha = (np.sqrt(2.0) + 1.0) * (np.sqrt(beta) - np.sqrt(gamma))
    alpha = np.where(np.isfinite(alpha), alpha, 0.0)
    alpha = np.maximum(alpha, 0.0)
    pair = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return CorwinSchultzEstimate(
        spread=float(np.mean(pair)),
        pair_spreads=pair,
        n_obs=int(pair.size),
    )


def rolling_roll_spread(prices: np.ndarray, window: int = 21) -> np.ndarray:
    """Trailing Roll spread. The first ``window`` entries are NaN."""
    series = np.asarray(prices, dtype=float)
    out = np.full(series.shape, np.nan)
    if window < 4:
        raise ValueError("window must be at least 4")
    for end in range(window, series.size + 1):
        sample = series[end - window : end]
        if np.isfinite(sample).sum() < 4:
            continue
        out[end - 1] = roll_spread(sample).spread
    return out
