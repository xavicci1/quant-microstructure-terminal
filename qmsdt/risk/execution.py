"""Almgren-Chriss (2000) optimal execution with linear impact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecutionResult:
    shares: float
    price: float
    notional: float
    horizon_days: float
    sigma_daily: float
    eta: float
    gamma: float
    kappa: float
    risk_aversion: float
    times: np.ndarray
    remaining: np.ndarray
    permanent_cost: float
    temporary_cost: float
    expected_cost: float
    cost_variance: float
    cost_bps: float
    frontier_kappa: np.ndarray
    frontier_cost: np.ndarray
    frontier_std: np.ndarray
    comparison_remaining: np.ndarray
    comparison_labels: tuple[str, ...]


def almgren_chriss(
    shares: float,
    price: float,
    sigma_daily: float,
    horizon_days: float,
    temporary_bps: float,
    permanent_bps: float,
    urgency: float,
    n_grid: int = 240,
) -> ExecutionResult:
    """Optimal liquidation trajectory and its implementation shortfall.

    ``shares`` is the order to sell. ``sigma_daily`` is the dollar volatility of
    one share over one session. ``temporary_bps`` is the temporary-impact cost,
    in basis points of notional, of completing the whole order in one session
    at a constant rate. ``permanent_bps`` is the permanent impact of the whole
    order, also in basis points of notional. ``urgency`` is kappa * T: near 0
    the schedule is TWAP, and larger values front-load the trade.

    For linear permanent impact the permanent cost of any schedule that
    finishes the order is (1/2) gamma X^2. Only temporary impact and risk
    aversion shape the trajectory.

        x(t) = X * sinh(kappa (T - t)) / sinh(kappa T)
        kappa = urgency / T
        E[cost] = (1/2) gamma X^2 + eta * integral v(t)^2 dt
        Var(cost) = sigma^2 * integral x(t)^2 dt
    """
    if shares <= 0.0 or price <= 0.0 or horizon_days <= 0.0 or sigma_daily < 0.0:
        raise ValueError("execution inputs must be positive (sigma may be zero)")
    if temporary_bps < 0.0 or permanent_bps < 0.0:
        raise ValueError("impact cannot be negative")
    if urgency < 0.0:
        raise ValueError("urgency cannot be negative")

    notional = shares * price
    # Constant-rate one-day completion: integral v^2 dt = X^2 / T with T = 1.
    one_day_temporary = notional * temporary_bps * 1e-4
    eta = one_day_temporary / shares**2
    permanent_dollar = notional * permanent_bps * 1e-4
    gamma = (2.0 * permanent_dollar / shares**2) if shares > 0 else 0.0

    kappa = float(urgency / horizon_days) if horizon_days > 0 else 0.0
    times, remaining, rate = _trajectory(shares, horizon_days, kappa, n_grid)
    temporary = eta * _integral_rate_squared(shares, horizon_days, kappa)
    variance = sigma_daily**2 * _integral_inventory_squared(shares, horizon_days, kappa)
    permanent = 0.5 * gamma * shares**2
    expected = permanent + temporary

    frontier_urgency = np.array([0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0])
    frontier_kappa = frontier_urgency / horizon_days
    frontier_cost = np.empty(frontier_urgency.size)
    frontier_std = np.empty(frontier_urgency.size)
    for index, kappa_i in enumerate(frontier_kappa):
        frontier_cost[index] = 0.5 * gamma * shares**2 + eta * _integral_rate_squared(
            shares, horizon_days, float(kappa_i)
        )
        frontier_std[index] = sigma_daily * np.sqrt(
            _integral_inventory_squared(shares, horizon_days, float(kappa_i))
        )

    comparison_kappas = (0.3 / horizon_days, kappa, 4.0 / horizon_days)
    comparison = np.vstack(
        [_trajectory(shares, horizon_days, float(k), n_grid)[1] for k in comparison_kappas]
    )
    risk_aversion = (kappa**2 * eta / sigma_daily**2) if sigma_daily > 0.0 and eta > 0.0 else 0.0
    return ExecutionResult(
        shares=float(shares),
        price=float(price),
        notional=float(notional),
        horizon_days=float(horizon_days),
        sigma_daily=float(sigma_daily),
        eta=float(eta),
        gamma=float(gamma),
        kappa=float(kappa),
        risk_aversion=float(risk_aversion),
        times=times,
        remaining=remaining,
        permanent_cost=float(permanent),
        temporary_cost=float(temporary),
        expected_cost=float(expected),
        cost_variance=float(variance),
        cost_bps=float(expected / notional * 1e4) if notional else float("nan"),
        frontier_kappa=frontier_kappa,
        frontier_cost=frontier_cost,
        frontier_std=frontier_std,
        comparison_remaining=comparison,
        comparison_labels=("Patient  κT = 0.3", "Selected", "Urgent  κT = 4"),
    )


def _trajectory(
    shares: float,
    horizon: float,
    kappa: float,
    n_grid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.linspace(0.0, horizon, n_grid)
    if kappa * horizon < 1e-6:
        remaining = shares * (1.0 - times / horizon)
        rate = np.full_like(times, shares / horizon)
        return times, remaining, rate
    remaining = shares * _sinh_ratio(kappa, horizon, times)
    rate = shares * _cosh_ratio(kappa, horizon, times)
    remaining[-1] = 0.0
    return times, remaining, rate


def _sinh_ratio(kappa: float, horizon: float, times: np.ndarray) -> np.ndarray:
    """sinh(kappa (T-t)) / sinh(kappa T), stable for large kappa T."""
    gap = kappa * (horizon - times)
    return np.exp(-kappa * times) * (1.0 - np.exp(-2.0 * gap)) / (1.0 - np.exp(-2.0 * kappa * horizon))


def _cosh_ratio(kappa: float, horizon: float, times: np.ndarray) -> np.ndarray:
    """kappa * cosh(kappa (T-t)) / sinh(kappa T)."""
    gap = kappa * (horizon - times)
    return (
        kappa
        * np.exp(-kappa * times)
        * (1.0 + np.exp(-2.0 * gap))
        / (1.0 - np.exp(-2.0 * kappa * horizon))
    )


def _integral_rate_squared(shares: float, horizon: float, kappa: float) -> float:
    if kappa * horizon < 1e-4:
        return shares**2 / horizon
    s = np.sinh(kappa * horizon)
    c = np.cosh(kappa * horizon)
    return float(shares**2 * kappa * (s * c + kappa * horizon) / (2.0 * s**2))


def _integral_inventory_squared(shares: float, horizon: float, kappa: float) -> float:
    if kappa * horizon < 1e-4:
        return shares**2 * horizon / 3.0
    s = np.sinh(kappa * horizon)
    c = np.cosh(kappa * horizon)
    return float(shares**2 * (s * c - kappa * horizon) / (2.0 * kappa * s**2))
