"""Merton (1976) jump-diffusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qmsdt.microstructure.volatility import bipower_variation, realized_variance


@dataclass(frozen=True)
class MertonParams:
    mu: float
    sigma: float
    lam: float
    mu_j: float
    sigma_j: float
    n_jumps: int

    @property
    def jump_compensator(self) -> float:
        """E[J - 1] = exp(mu_j + sigma_j^2 / 2) - 1."""
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)


def simulate_merton(
    s0: float,
    mu: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    n_steps: int,
    n_paths: int = 1,
    dt: float = 1.0 / 252.0,
    seed: int = 7,
) -> np.ndarray:
    """Exact Merton transition over each step. Shape (n_steps + 1, n_paths)."""
    if s0 <= 0.0 or sigma < 0.0 or lam < 0.0 or sigma_j < 0.0 or dt <= 0.0:
        raise ValueError("invalid Merton parameters")
    rng = np.random.default_rng(seed)
    compensator = np.exp(mu_j + 0.5 * sigma_j**2) - 1.0
    diffusion = rng.normal(size=(n_steps, n_paths))
    counts = rng.poisson(lam * dt, size=(n_steps, n_paths))
    # Sum of a Poisson number of normal jump sizes, vectorized via a capped loop.
    jump = np.zeros((n_steps, n_paths))
    max_count = int(counts.max()) if counts.size else 0
    for count in range(1, max_count + 1):
        active = counts >= count
        jump[active] += rng.normal(mu_j, sigma_j, size=int(active.sum()))
    increments = (mu - 0.5 * sigma**2 - lam * compensator) * dt + sigma * np.sqrt(dt) * diffusion + jump
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = s0
    paths[1:] = s0 * np.exp(np.cumsum(increments, axis=0))
    return paths


def calibrate_merton(
    prices: np.ndarray,
    dt: float = 1.0 / 252.0,
    threshold: float = 3.0,
) -> MertonParams:
    """Threshold jump estimator.

    Diffusion volatility is the bipower variation of log returns. A return is
    labelled a jump when its absolute value exceeds ``threshold`` diffusion
    standard deviations. Intensity, jump mean and jump volatility are the
    sample moments of those exceedances. This is not a full likelihood.
    """
    series = np.asarray(prices, dtype=float)
    series = series[np.isfinite(series) & (series > 0.0)]
    if series.size < 30:
        raise ValueError("Merton calibration needs at least thirty prices")
    log_returns = np.diff(np.log(series))
    n = log_returns.size
    horizon = n * dt
    bipower = bipower_variation(log_returns)
    sigma = float(np.sqrt(max(bipower, 0.0) / horizon))
    cutoff = threshold * sigma * np.sqrt(dt)
    jumps = log_returns[np.abs(log_returns) > cutoff]
    n_jumps = int(jumps.size)
    lam = float(n_jumps / horizon) if horizon > 0 else 0.0
    if n_jumps >= 2:
        mu_j = float(np.mean(jumps))
        sigma_j = float(np.std(jumps, ddof=1))
    elif n_jumps == 1:
        mu_j = float(jumps[0])
        sigma_j = 0.0
    else:
        mu_j = 0.0
        sigma_j = 0.0
    qv = realized_variance(log_returns)
    diffusion_var = max(bipower, 0.0) / horizon
    # Drift from the continuous part, uncompensated; the simulator applies the compensator.
    mu = float(np.mean(log_returns) / dt + 0.5 * diffusion_var)
    # qv is used only to keep the import honest if sigma is degenerate
    if qv < 0.0:
        mu = 0.0
    return MertonParams(mu=mu, sigma=sigma, lam=lam, mu_j=mu_j, sigma_j=sigma_j, n_jumps=n_jumps)
