"""Geometric Brownian motion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GBMParams:
    mu: float
    sigma: float
    dt: float

    @property
    def annualized_vol(self) -> float:
        return float(self.sigma)


def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    n_paths: int = 1,
    dt: float = 1.0 / 252.0,
    seed: int = 7,
) -> np.ndarray:
    """Exact GBM. Returned shape is (n_steps + 1, n_paths)."""
    if s0 <= 0.0 or sigma < 0.0 or dt <= 0.0:
        raise ValueError("GBM requires a positive price and time step, and sigma >= 0")
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(n_steps, n_paths))
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    log_paths = np.log(s0) + np.cumsum(increments, axis=0)
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = s0
    paths[1:] = np.exp(log_paths)
    return paths


def calibrate_gbm(prices: np.ndarray, dt: float = 1.0 / 252.0) -> GBMParams:
    """Annualized drift and volatility from a price series, assuming step ``dt`` in years."""
    series = np.asarray(prices, dtype=float)
    series = series[np.isfinite(series) & (series > 0.0)]
    if series.size < 5:
        raise ValueError("GBM calibration needs at least five prices")
    log_returns = np.diff(np.log(series))
    sigma = float(np.std(log_returns, ddof=1) / np.sqrt(dt))
    mu = float(np.mean(log_returns) / dt + 0.5 * sigma**2)
    return GBMParams(mu=mu, sigma=sigma, dt=dt)


def percentile_fan(paths: np.ndarray) -> dict[str, np.ndarray]:
    """Percentile bands along axis 1. ``paths`` has shape (steps, n_paths)."""
    quantiles = (5, 25, 50, 75, 95)
    values = np.percentile(paths, quantiles, axis=1)
    return {
        "p05": values[0],
        "p25": values[1],
        "p50": values[2],
        "p75": values[3],
        "p95": values[4],
    }
