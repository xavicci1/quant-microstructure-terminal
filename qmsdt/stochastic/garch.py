"""Gaussian GARCH(1,1), filter and quasi-maximum likelihood."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class GARCHResult:
    mu: float
    omega: float
    alpha: float
    beta: float
    persistence: float
    half_life_days: float
    unconditional_vol: float
    conditional_vol: np.ndarray
    converged: bool
    loglik: float


def garch_variance(residuals: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """Conditional variance recursion. ``residuals`` are demeaned returns."""
    series = np.asarray(residuals, dtype=float)
    variance = np.empty(series.size)
    persistence = alpha + beta
    if persistence < 1.0 and omega > 0.0:
        variance[0] = omega / (1.0 - persistence)
    else:
        variance[0] = float(np.dot(series, series) / series.size)
    for t in range(1, series.size):
        variance[t] = omega + alpha * series[t - 1] ** 2 + beta * variance[t - 1]
    return variance


def simulate_garch(
    n: int,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a Gaussian GARCH(1,1). Returns returns and conditional variance."""
    if min(omega, alpha, beta) < 0.0 or alpha + beta >= 1.0:
        raise ValueError("GARCH simulation requires positive parameters and alpha + beta < 1")
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=n)
    returns = np.empty(n)
    variance = np.empty(n)
    variance[0] = omega / (1.0 - alpha - beta)
    returns[0] = mu + np.sqrt(variance[0]) * shocks[0]
    for t in range(1, n):
        variance[t] = omega + alpha * (returns[t - 1] - mu) ** 2 + beta * variance[t - 1]
        returns[t] = mu + np.sqrt(variance[t]) * shocks[t]
    return returns, variance


def _negative_loglik(theta: np.ndarray, residuals: np.ndarray) -> float:
    omega, alpha, beta = (float(theta[0]), float(theta[1]), float(theta[2]))
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.999:
        return 1e12
    variance = garch_variance(residuals, omega, alpha, beta)
    if np.any(variance <= 1e-18) or not np.all(np.isfinite(variance)):
        return 1e12
    return float(0.5 * np.sum(np.log(2.0 * np.pi) + np.log(variance) + residuals**2 / variance))


def fit_garch(returns: np.ndarray) -> GARCHResult:
    """Gaussian quasi-maximum likelihood for a daily GARCH(1,1)."""
    series = np.asarray(returns, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 30:
        raise ValueError("GARCH needs at least thirty returns")
    mu = float(np.mean(series))
    residuals = series - mu
    unconditional = float(np.dot(residuals, residuals) / residuals.size)
    alpha0, beta0 = 0.05, 0.90
    omega0 = max(unconditional * (1.0 - alpha0 - beta0), 1e-12)
    bounds = [(1e-12, None), (0.0, 0.5), (0.0, 0.999)]
    result = minimize(
        _negative_loglik,
        np.array([omega0, alpha0, beta0]),
        args=(residuals,),
        method="L-BFGS-B",
        bounds=bounds,
    )
    omega, alpha, beta = (float(result.x[0]), float(result.x[1]), float(result.x[2]))
    if alpha + beta >= 0.999 or omega <= 0.0:
        omega, alpha, beta = omega0, alpha0, beta0
        converged = False
    else:
        converged = bool(result.success)
    persistence = alpha + beta
    half_life = float(np.log(2.0) / -np.log(persistence)) if persistence < 1.0 else float("inf")
    unconditional_var = omega / (1.0 - persistence)
    conditional = np.sqrt(np.maximum(garch_variance(residuals, omega, alpha, beta), 0.0))
    return GARCHResult(
        mu=mu,
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=persistence,
        half_life_days=half_life,
        unconditional_vol=float(np.sqrt(unconditional_var * 252.0)),
        conditional_vol=conditional,
        converged=converged,
        loglik=float(-_negative_loglik(np.array([omega, alpha, beta]), residuals)),
    )
