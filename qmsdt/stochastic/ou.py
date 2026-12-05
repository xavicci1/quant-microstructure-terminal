"""Ornstein-Uhlenbeck mean reversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OUParams:
    kappa: float
    theta: float
    sigma: float
    half_life: float
    r_squared: float
    valid: bool

    @property
    def half_life_days(self) -> float:
        """Half-life expressed in sessions when kappa is annualized and a year has 252 sessions."""
        if not self.valid or self.kappa <= 0.0:
            return float("nan")
        return float(self.half_life * 252.0)


def simulate_ou(
    x0: float,
    kappa: float,
    theta: float,
    sigma: float,
    n_steps: int,
    n_paths: int = 1,
    dt: float = 1.0 / 252.0,
    seed: int = 7,
) -> np.ndarray:
    """Exact OU transition. Shape (n_steps + 1, n_paths)."""
    if kappa <= 0.0 or sigma < 0.0 or dt <= 0.0:
        raise ValueError("OU requires kappa > 0, sigma >= 0 and dt > 0")
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(n_steps, n_paths))
    decay = np.exp(-kappa * dt)
    variance = sigma**2 * (1.0 - np.exp(-2.0 * kappa * dt)) / (2.0 * kappa)
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = x0
    for step in range(n_steps):
        paths[step + 1] = paths[step] * decay + theta * (1.0 - decay) + np.sqrt(variance) * shocks[step]
    return paths


def calibrate_ou(series: np.ndarray, dt: float = 1.0 / 252.0) -> OUParams:
    """AR(1) calibration of dX = kappa (theta - X) dt + sigma dW.

    The regression is X_{t+1} = a + b X_t + e. Then kappa = -ln(b) / dt,
    theta = a / (1 - b), and sigma matches the exact transition variance.
    The fit is marked invalid when b is outside (0, 1), which is the region
    where a positive finite half-life exists.
    """
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 10:
        raise ValueError("OU calibration needs at least ten observations")
    lag = values[:-1]
    lead = values[1:]
    design = np.column_stack([np.ones(lag.size), lag])
    beta, _, _, _ = np.linalg.lstsq(design, lead, rcond=None)
    intercept = float(beta[0])
    slope = float(beta[1])
    residual = lead - design @ beta
    total = float(np.sum((lead - lead.mean()) ** 2))
    r_squared = 1.0 - float(np.dot(residual, residual)) / total if total > 0.0 else 0.0
    valid = 0.0 < slope < 1.0
    if not valid:
        return OUParams(
            kappa=float("nan"),
            theta=float("nan"),
            sigma=float("nan"),
            half_life=float("nan"),
            r_squared=float(r_squared),
            valid=False,
        )
    kappa = float(-np.log(slope) / dt)
    theta = float(intercept / (1.0 - slope))
    residual_var = float(np.dot(residual, residual) / max(residual.size - 2, 1))
    sigma = float(np.sqrt(max(residual_var * 2.0 * kappa / (1.0 - slope**2), 0.0)))
    half_life = float(np.log(2.0) / kappa)
    return OUParams(
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        half_life=half_life,
        r_squared=float(r_squared),
        valid=True,
    )
