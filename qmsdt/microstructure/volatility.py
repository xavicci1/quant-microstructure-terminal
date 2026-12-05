"""Realized variance and microstructure-noise-robust estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def realized_variance(returns: np.ndarray) -> float:
    """Sum of squared returns. Andersen and Bollerslev."""
    series = np.asarray(returns, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 2:
        raise ValueError("realized variance needs at least two returns")
    return float(np.dot(series, series))


def bipower_variation(returns: np.ndarray) -> float:
    """Bipower variation, (pi/2) * sum |r_t| |r_{t-1}|.

    Consistent for integrated variance in the presence of finite-activity jumps
    (Barndorff-Nielsen and Shephard).
    """
    series = np.abs(np.asarray(returns, dtype=float))
    series = series[np.isfinite(series)]
    if series.size < 3:
        raise ValueError("bipower variation needs at least three returns")
    return float((np.pi / 2.0) * np.sum(series[1:] * series[:-1]))


def _parzen(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    weight = np.zeros_like(ax)
    inner = ax <= 0.5
    outer = (ax > 0.5) & (ax <= 1.0)
    weight[inner] = 1.0 - 6.0 * ax[inner] ** 2 + 6.0 * ax[inner] ** 3
    weight[outer] = 2.0 * (1.0 - ax[outer]) ** 3
    return weight


def realized_kernel(returns: np.ndarray, bandwidth: int | None = None) -> float:
    """Parzen realized kernel. Barndorff-Nielsen, Hansen, Lunde, Shephard (2008).

    Bandwidth defaults to ceil(n^{2/3}), a rule of thumb rather than the
    full mean-square-optimal bandwidth.
    """
    series = np.asarray(returns, dtype=float)
    series = series[np.isfinite(series)]
    n = int(series.size)
    if n < 5:
        raise ValueError("realized kernel needs at least five returns")
    if bandwidth is None:
        bandwidth = max(1, int(np.ceil(n ** (2.0 / 3.0))))
    bandwidth = int(min(bandwidth, n - 1))
    estimate = float(np.dot(series, series))
    lags = np.arange(1, bandwidth + 1)
    weights = _parzen(lags / float(bandwidth))
    for lag, weight in zip(lags, weights, strict=True):
        if weight == 0.0:
            continue
        gamma = float(np.dot(series[lag:], series[:-lag]))
        estimate += 2.0 * float(weight) * gamma
    return max(estimate, 0.0)


def two_scale_variance(prices: np.ndarray, scale: int = 5) -> float:
    """Two-scales realized variance. Zhang, Mykland and Aït-Sahalia (2005).

    The fast scale estimates the noise; the slow scale estimates integrated
    variance. The result is in the square of the price units that are passed
    in (pass log prices to obtain a variance).
    """
    series = np.asarray(prices, dtype=float)
    series = series[np.isfinite(series)]
    n_prices = int(series.size)
    if scale < 2:
        raise ValueError("two-scale variance needs scale >= 2")
    if n_prices < scale + 2:
        raise ValueError("series is too short for the requested scale")
    finest = np.diff(series)
    rv_all = float(np.dot(finest, finest))
    n = finest.size
    subsampled: list[float] = []
    counts: list[int] = []
    for offset in range(scale):
        grid = series[offset::scale]
        if grid.size < 2:
            continue
        diff = np.diff(grid)
        subsampled.append(float(np.dot(diff, diff)))
        counts.append(int(diff.size))
    average = float(np.mean(subsampled))
    n_bar = float(np.mean(counts))
    shrink = n_bar / n
    correction = 1.0 - shrink
    if correction <= 1e-8:
        return max(average, 0.0)
    return max((average - shrink * rv_all) / correction, 0.0)


@dataclass(frozen=True)
class VolEstimators:
    """Annualized volatilities, plus the close-to-close jump share."""

    rv_intraday: float
    bipower_intraday: float
    two_scale: float
    kernel: float
    close_to_close: float
    bipower_close: float
    jump_share: float
    n_days: int


def _annualize(daily_variance: np.ndarray) -> float:
    if daily_variance.size == 0:
        return float("nan")
    return float(np.sqrt(max(np.mean(daily_variance), 0.0) * 252.0))


def intraday_vol_estimators(
    prices_by_day: list[np.ndarray],
    close_to_close_returns: np.ndarray,
    scale: int = 5,
) -> VolEstimators:
    """Average per-day integrated variance and annualize with a 252-day year.

    Each day must be a price path that does not include the previous close, so
    the overnight move stays out of the intraday estimators. Close-to-close
    bipower is computed on the daily log-return series.
    """
    rv_days: list[float] = []
    bv_days: list[float] = []
    ts_days: list[float] = []
    rk_days: list[float] = []
    for prices in prices_by_day:
        path = np.asarray(prices, dtype=float)
        path = path[np.isfinite(path) & (path > 0.0)]
        if path.size < 25:
            continue
        log_path = np.log(path)
        returns = np.diff(log_path)
        rv_days.append(realized_variance(returns))
        bv_days.append(bipower_variation(returns))
        ts_days.append(two_scale_variance(log_path, scale=scale))
        rk_days.append(realized_kernel(returns))

    daily = np.asarray(close_to_close_returns, dtype=float)
    daily = daily[np.isfinite(daily)]
    qv = realized_variance(daily) if daily.size >= 2 else float("nan")
    bv = bipower_variation(daily) if daily.size >= 3 else float("nan")
    if np.isfinite(qv) and qv > 0.0 and np.isfinite(bv):
        jump_share = float(np.clip((qv - bv) / qv, 0.0, 1.0))
        close_vol = float(np.sqrt(qv / daily.size * 252.0))
        bipower_vol = float(np.sqrt(max(bv, 0.0) / daily.size * 252.0))
    else:
        jump_share = float("nan")
        close_vol = float("nan")
        bipower_vol = float("nan")

    return VolEstimators(
        rv_intraday=_annualize(np.asarray(rv_days)),
        bipower_intraday=_annualize(np.asarray(bv_days)),
        two_scale=_annualize(np.asarray(ts_days)),
        kernel=_annualize(np.asarray(rk_days)),
        close_to_close=close_vol,
        bipower_close=bipower_vol,
        jump_share=jump_share,
        n_days=len(rv_days),
    )
