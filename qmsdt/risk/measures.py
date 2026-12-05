"""Loss measures on simple returns. A positive number is a loss."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def historical_var(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical quantile of losses. ``alpha=0.95`` is the 5% left tail of returns."""
    series = _clean(returns)
    _check_alpha(alpha)
    return float(-np.quantile(series, 1.0 - alpha))


def historical_cvar(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Mean loss on the returns at or below the historical VaR threshold."""
    series = _clean(returns)
    _check_alpha(alpha)
    threshold = np.quantile(series, 1.0 - alpha)
    tail = series[series <= threshold]
    if tail.size == 0:
        return float(-threshold)
    return float(-np.mean(tail))


def parametric_var(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Gaussian VaR from the sample mean and standard deviation."""
    series = _clean(returns)
    _check_alpha(alpha)
    mu = float(np.mean(series))
    sigma = float(np.std(series, ddof=1))
    return float(-(mu + sigma * norm.ppf(1.0 - alpha)))


def parametric_cvar(mu: float, sigma: float, alpha: float = 0.95) -> float:
    """Closed-form Gaussian CVaR of a return N(mu, sigma^2), reported as a loss."""
    _check_alpha(alpha)
    z = float(norm.ppf(alpha))
    return float(-mu + sigma * norm.pdf(z) / (1.0 - alpha))


def compounded_returns(simple_returns: np.ndarray, horizon: int) -> np.ndarray:
    """Overlapping horizon returns from a series of simple returns."""
    series = np.maximum(_finite(simple_returns), -0.999999)
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if horizon == 1:
        return series
    if series.size < horizon:
        raise ValueError("series is shorter than the horizon")
    log_returns = np.log1p(series)
    cumulative = np.cumsum(log_returns)
    base = np.concatenate([np.array([0.0]), cumulative[:-horizon]])
    return np.expm1(cumulative[horizon - 1 :] - base)


def drawdown_path(prices: np.ndarray) -> np.ndarray:
    """Peak-to-trough drawdown at each date. Zero at a high-water mark."""
    series = np.asarray(prices, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 2 or np.any(series <= 0.0):
        raise ValueError("drawdown needs at least two positive prices")
    peak = np.maximum.accumulate(series)
    return series / peak - 1.0


def max_drawdown(prices: np.ndarray) -> float:
    """Most negative drawdown. The result is negative or zero."""
    return float(np.min(drawdown_path(prices)))


def bootstrap_max_drawdowns(
    simple_returns: np.ndarray,
    horizon: int = 252,
    n_paths: int = 2000,
    seed: int = 7,
) -> np.ndarray:
    """Max drawdown of bootstrap paths that resample the historical daily returns.

    Each entry is a negative number (or zero). Resampling keeps the sample's
    skewness and kurtosis, which a Gaussian fan chart does not.
    """
    series = np.maximum(_clean(simple_returns), -0.999999)
    if horizon < 2:
        raise ValueError("drawdown horizon must be at least 2")
    rng = np.random.default_rng(seed)
    draws = rng.choice(series, size=(horizon, n_paths), replace=True)
    log_wealth = np.cumsum(np.log1p(draws), axis=0)
    peak = np.maximum.accumulate(log_wealth, axis=0)
    drawdown = np.expm1(log_wealth - peak)
    return drawdown.min(axis=0)


@dataclass(frozen=True)
class LiquidityVaR:
    """Bangia, Diebold, Schuermann and Stroughair style liquidity add-on.

    Historical VaR is in return space. The half-spread is added in full, and a
    further term z_alpha * sigma(spread) / 2 covers uncertainty in the spread
    itself. All figures are positive losses in return units.
    """

    var: float
    mean_spread: float
    spread_vol: float
    half_spread: float
    spread_vol_addon: float
    lvar_half_spread: float
    lvar_bangia: float


def liquidity_adjusted_var(
    returns: np.ndarray,
    spreads: np.ndarray,
    alpha: float = 0.95,
) -> LiquidityVaR:
    """Liquidity-adjusted VaR from a return series and a proportional-spread series."""
    series = _clean(returns)
    quote = np.asarray(spreads, dtype=float)
    quote = quote[np.isfinite(quote) & (quote >= 0.0)]
    if quote.size < 5:
        raise ValueError("liquidity adjustment needs at least five spread observations")
    _check_alpha(alpha)
    var = historical_var(series, alpha)
    mean_spread = float(np.mean(quote))
    spread_vol = float(np.std(quote, ddof=1))
    half = 0.5 * mean_spread
    z = float(norm.ppf(alpha))
    addon = 0.5 * z * spread_vol
    return LiquidityVaR(
        var=var,
        mean_spread=mean_spread,
        spread_vol=spread_vol,
        half_spread=half,
        spread_vol_addon=addon,
        lvar_half_spread=var + half,
        lvar_bangia=var + half + addon,
    )


@dataclass(frozen=True)
class DrawdownResult:
    historical: float
    bootstrap: np.ndarray

    @property
    def median(self) -> float:
        return float(np.median(self.bootstrap))

    @property
    def percentile_95(self) -> float:
        return float(np.quantile(self.bootstrap, 0.05))


@dataclass(frozen=True)
class RiskSummary:
    alpha: float
    var_1d: float
    cvar_1d: float
    var_parametric: float
    cvar_parametric: float
    var_10d: float
    cvar_10d: float
    var_horizon: float
    cvar_horizon: float
    horizon: int
    liquidity: LiquidityVaR
    drawdown: DrawdownResult


def _finite(returns: np.ndarray) -> np.ndarray:
    series = np.asarray(returns, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 1:
        raise ValueError("returns are empty")
    return series


def _clean(returns: np.ndarray) -> np.ndarray:
    series = _finite(returns)
    if series.size < 20:
        raise ValueError("risk measures need at least twenty returns")
    return series


def _check_alpha(alpha: float) -> None:
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0.5 and 1")
