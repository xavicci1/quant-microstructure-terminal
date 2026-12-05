"""Heston stochastic volatility, full-truncation Euler, and a CIR moment match."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qmsdt.stochastic.ou import calibrate_ou


@dataclass(frozen=True)
class HestonParams:
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float
    mu: float


def simulate_heston(
    s0: float,
    v0: float,
    mu: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    n_steps: int,
    n_paths: int = 1,
    dt: float = 1.0 / 252.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-truncation Euler scheme. Returns prices and variance, each (steps + 1, paths).

    Lord, Koekkoek and van Dijk (2010) show full truncation of the variance
    (the negative part is replaced by zero inside the drift, diffusion and
    price equation) has a useful bias profile among Euler fixes.
    """
    if s0 <= 0.0 or v0 < 0.0 or kappa <= 0.0 or theta <= 0.0 or xi < 0.0 or dt <= 0.0:
        raise ValueError("invalid Heston parameters")
    if not -0.999 <= rho <= 0.999:
        raise ValueError("rho must lie in (-1, 1)")
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=(n_steps, n_paths))
    z2 = rng.normal(size=(n_steps, n_paths))
    shock_v = z1
    shock_s = rho * z1 + np.sqrt(1.0 - rho**2) * z2
    prices = np.empty((n_steps + 1, n_paths))
    variance = np.empty((n_steps + 1, n_paths))
    prices[0] = s0
    variance[0] = v0
    sqrt_dt = np.sqrt(dt)
    for step in range(n_steps):
        variance_pos = np.maximum(variance[step], 0.0)
        sqrt_var = np.sqrt(variance_pos)
        prices[step + 1] = prices[step] * np.exp(
            (mu - 0.5 * variance_pos) * dt + sqrt_var * sqrt_dt * shock_s[step]
        )
        variance[step + 1] = (
            variance[step] + kappa * (theta - variance_pos) * dt + xi * sqrt_var * sqrt_dt * shock_v[step]
        )
    variance = np.maximum(variance, 0.0)
    return prices, variance


def calibrate_cir(
    variance: np.ndarray,
    dt: float = 1.0 / 252.0,
    returns: np.ndarray | None = None,
    mu: float = 0.0,
) -> HestonParams:
    """Moment match of a CIR variance from an observed variance proxy.

    Kappa and theta come from the exact OU/CIR conditional mean. The vol-of-vol
    uses Var(epsilon) ≈ xi^2 * v * dt on the Euler residual, with the lag
    variance floored so a near-zero proxy does not explode the estimate.
    Rho is the correlation of the return with the change in the proxy.
    """
    series = np.asarray(variance, dtype=float)
    series = series[np.isfinite(series)]
    series = np.maximum(series, 0.0)
    ou = calibrate_ou(series, dt=dt)
    if not ou.valid:
        theta = float(np.mean(series))
        return HestonParams(
            kappa=float("nan"),
            theta=theta,
            xi=float("nan"),
            rho=0.0,
            v0=float(series[-1]),
            mu=mu,
        )
    lag = series[:-1]
    lead = series[1:]
    decay = np.exp(-ou.kappa * dt)
    conditional = ou.theta * (1.0 - decay) + decay * lag
    residual = lead - conditional
    floor = max(float(np.quantile(lag, 0.10)), 1e-8)
    xi = float(np.sqrt(np.mean(residual**2 / (np.maximum(lag, floor) * dt))))
    xi = float(np.clip(xi, 0.0, 2.5))
    rho = 0.0
    if returns is not None:
        ret = np.asarray(returns, dtype=float)
        paired = min(ret.size, residual.size)
        if paired > 10:
            sample = np.corrcoef(ret[-paired:], residual[-paired:])[0, 1]
            if np.isfinite(sample):
                rho = float(np.clip(sample, -0.95, 0.95))
    return HestonParams(
        kappa=ou.kappa,
        theta=ou.theta,
        xi=xi,
        rho=rho,
        v0=float(series[-1]),
        mu=mu,
    )
