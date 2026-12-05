"""Price-impact and illiquidity regressions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KyleLambda:
    """Slope of price changes on signed order flow. Kyle (1985)."""

    lam: float
    intercept: float
    r_squared: float
    t_stat: float
    n_obs: int


def kyle_lambda(price_changes: np.ndarray, signed_volume: np.ndarray) -> KyleLambda:
    """OLS of Δp_t on signed volume. ``lam`` is in price units per share."""
    changes = np.asarray(price_changes, dtype=float)
    flow = np.asarray(signed_volume, dtype=float)
    if changes.shape != flow.shape:
        raise ValueError("price changes and signed volume must align")
    valid = np.isfinite(changes) & np.isfinite(flow)
    changes = changes[valid]
    flow = flow[valid]
    if changes.size < 5:
        raise ValueError("Kyle regression needs at least five observations")
    if float(np.std(flow)) == 0.0:
        raise ValueError("signed volume has no variation")
    design = np.column_stack([np.ones(changes.size), flow])
    beta, _, _, _ = np.linalg.lstsq(design, changes, rcond=None)
    fitted = design @ beta
    residual = changes - fitted
    dof = changes.size - 2
    variance = float(np.dot(residual, residual) / dof)
    gram = design.T @ design
    standard_error = np.sqrt(np.maximum(variance, 0.0) * np.diag(np.linalg.inv(gram)))
    se_lambda = float(standard_error[1])
    t_stat = float(beta[1] / se_lambda) if se_lambda > 0.0 else float("nan")
    centered = changes - changes.mean()
    total = float(np.dot(centered, centered))
    r_squared = 1.0 - float(np.dot(residual, residual)) / total if total > 0.0 else 0.0
    return KyleLambda(
        lam=float(beta[1]),
        intercept=float(beta[0]),
        r_squared=float(r_squared),
        t_stat=t_stat,
        n_obs=int(changes.size),
    )


def amihud_illiquidity(returns: np.ndarray, dollar_volume: np.ndarray) -> float:
    """Amihud (2002) mean of |return| / dollar volume.

    Multiply by 1e6 for the scaling common in empirical tables.
    """
    absolute_returns = np.abs(np.asarray(returns, dtype=float))
    volume = np.asarray(dollar_volume, dtype=float)
    if absolute_returns.shape != volume.shape:
        raise ValueError("returns and dollar volume must align")
    valid = np.isfinite(absolute_returns) & np.isfinite(volume) & (volume > 0.0)
    if valid.sum() < 5:
        raise ValueError("Amihud illiquidity needs at least five positive-volume days")
    return float(np.mean(absolute_returns[valid] / volume[valid]))


def rolling_amihud(
    returns: np.ndarray,
    dollar_volume: np.ndarray,
    window: int = 21,
) -> np.ndarray:
    """Trailing Amihud illiquidity, aligned to the input (NaN during warmup)."""
    absolute_returns = np.abs(np.asarray(returns, dtype=float))
    volume = np.asarray(dollar_volume, dtype=float)
    out = np.full(absolute_returns.shape, np.nan)
    for end in range(window, absolute_returns.size + 1):
        sample_r = absolute_returns[end - window : end]
        sample_v = volume[end - window : end]
        valid = np.isfinite(sample_r) & np.isfinite(sample_v) & (sample_v > 0.0)
        if valid.sum() < max(5, window // 2):
            continue
        out[end - 1] = float(np.mean(sample_r[valid] / sample_v[valid]))
    return out
