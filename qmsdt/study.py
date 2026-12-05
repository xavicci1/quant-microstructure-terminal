"""Assemble one named market into the objects the terminal draws."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qmsdt.data.load import MarketData, load_market
from qmsdt.microstructure.flow import vpin
from qmsdt.microstructure.impact import KyleLambda, amihud_illiquidity, kyle_lambda, rolling_amihud
from qmsdt.microstructure.orderbook import BookSimulation, simulate_order_book
from qmsdt.microstructure.seasonality import Seasonality, intraday_seasonality
from qmsdt.microstructure.spreads import (
    CorwinSchultzEstimate,
    RollEstimate,
    corwin_schultz,
    roll_spread,
    rolling_roll_spread,
)
from qmsdt.microstructure.volatility import VolEstimators, intraday_vol_estimators
from qmsdt.risk.measures import bootstrap_max_drawdowns, drawdown_path
from qmsdt.stochastic.garch import GARCHResult, fit_garch
from qmsdt.stochastic.gbm import GBMParams, calibrate_gbm, simulate_gbm
from qmsdt.stochastic.heston import HestonParams, calibrate_cir, simulate_heston
from qmsdt.stochastic.hmm import HMMResult, fit_gaussian_hmm
from qmsdt.stochastic.merton import MertonParams, calibrate_merton, simulate_merton
from qmsdt.stochastic.ou import OUParams, calibrate_ou

DT = 1.0 / 252.0
_LOCK = threading.Lock()
_CACHE: dict[tuple, Study] = {}


@dataclass(frozen=True)
class Fan:
    p05: np.ndarray
    p25: np.ndarray
    p50: np.ndarray
    p75: np.ndarray
    p95: np.ndarray


@dataclass(frozen=True)
class Study:
    symbol: str
    seed: int
    market: MarketData
    dates: pd.DatetimeIndex
    close: np.ndarray
    simple_returns: np.ndarray
    log_returns: np.ndarray
    drawdown: np.ndarray
    roll_tape: RollEstimate
    roll_rolling_bps: np.ndarray
    corwin: CorwinSchultzEstimate
    cs_smooth: np.ndarray
    cs_smooth_dates: pd.DatetimeIndex
    spread_for_lvar: np.ndarray
    amihud: float
    amihud_dates: pd.DatetimeIndex
    amihud_rolling: np.ndarray
    vpin_values: np.ndarray
    vpin_last: float
    vpin_percentile: float
    seasonality: Seasonality
    volatility: VolEstimators
    variance_proxy: np.ndarray
    variance_proxy_name: str
    book: BookSimulation
    kyle: KyleLambda
    gbm: GBMParams
    ou: OUParams
    heston: HestonParams
    merton: MertonParams
    garch: GARCHResult
    hmm: HMMResult
    states_on_dates: np.ndarray
    garch_dates: pd.DatetimeIndex
    fan_gbm: Fan
    fan_heston: Fan
    fan_variance: Fan
    merton_terminal: np.ndarray
    gbm_terminal: np.ndarray
    max_drawdowns: np.ndarray
    excess_kurtosis: float
    ann_vol: float
    planted_book_lambda: float
    planted_book_spread_bps: float


def get_study(symbol: str, source: str = "auto", seed: int = 7, verbose: bool = False) -> Study:
    key = (symbol.upper(), source.lower(), int(seed))
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached
    started = time.perf_counter()
    study = build_study(symbol, source=source, seed=seed)
    with _LOCK:
        _CACHE[key] = study
    if verbose:
        elapsed = time.perf_counter() - started
        print(
            f"QMSD  {study.symbol}  daily={study.market.daily_source}  "
            f"intraday={study.market.intraday_source}  {elapsed:.2f}s",
            flush=True,
        )
    return study


def build_study(symbol: str, source: str = "auto", seed: int = 7) -> Study:
    market = load_market(symbol, source=source, seed=seed)
    daily = market.daily.sort_index()
    close = daily["close"].to_numpy(dtype=float)
    volume = daily["volume"].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(daily.index)
    simple = close[1:] / close[:-1] - 1.0
    log_returns = np.diff(np.log(close))
    gbm = calibrate_gbm(close, dt=DT)
    ann_vol = gbm.sigma

    roll_tape = roll_spread(np.log(market.intraday["trade"].to_numpy(dtype=float)))
    roll_rolling_bps = rolling_roll_spread(np.log(close), window=21) * 1e4
    corwin = corwin_schultz(daily["high"].to_numpy(dtype=float), daily["low"].to_numpy(dtype=float))
    cs_index = dates[1 : 1 + corwin.pair_spreads.size]
    cs_series = pd.Series(corwin.pair_spreads, index=cs_index[: corwin.pair_spreads.size])
    # If a row was dropped inside the estimator the lengths can differ; trust the array length.
    if cs_series.shape[0] != corwin.pair_spreads.size:
        cs_series = pd.Series(corwin.pair_spreads)
    cs_smooth_series = cs_series.rolling(21, min_periods=8).mean()
    spread_for_lvar = cs_smooth_series.to_numpy(dtype=float)
    spread_for_lvar = spread_for_lvar[np.isfinite(spread_for_lvar)]
    if spread_for_lvar.size < 5:
        spread_for_lvar = np.full(30, max(corwin.spread, 1e-6))

    dollar_volume = close[1:] * volume[1:]
    amihud = amihud_illiquidity(simple, dollar_volume)
    amihud_rolling = rolling_amihud(simple, dollar_volume, window=21)
    amihud_dates = dates[1:]

    session_paths, session_abs, session_volume, session_time = _sessions(market)
    if len(session_paths) >= 5:
        volatility = intraday_vol_estimators(session_paths, log_returns)
        daily_rv = _daily_realized(session_paths, dates)
    else:
        volatility = _empty_vol(log_returns)
        daily_rv = np.full(dates.size, np.nan)

    variance_proxy, variance_proxy_name, proxy_returns = _variance_proxy(daily_rv, log_returns)
    ou = calibrate_ou(variance_proxy, dt=DT)
    heston = calibrate_cir(variance_proxy, dt=DT, returns=proxy_returns, mu=gbm.mu)
    merton = calibrate_merton(close, dt=DT)
    garch = fit_garch(log_returns)
    hmm = fit_gaussian_hmm(log_returns, n_states=2, seed=seed)
    states_on_dates = np.concatenate([hmm.states[:1], hmm.states])

    vpin_result = vpin(
        market.intraday["trade"].to_numpy(dtype=float),
        market.intraday["volume"].to_numpy(dtype=float),
        bars_per_day=_bars_per_day(market),
    )
    seasonality = intraday_seasonality(session_time, session_volume, session_abs)

    spread_prop = market.model_spread if market.model_spread is not None else max(corwin.spread, 0.0004)
    planted_lambda = float(close[-1] * 5.0 * 1e-4 / 10_000.0)
    book = simulate_order_book(
        n_events=2400,
        s0=float(close[-1]),
        # Diffusion is damped versus a full session so the permanent-impact
        # slope is readable on a single simulated tape. The planted lambda is
        # disclosed next to the estimate.
        step_vol=float(close[-1] * ann_vol / np.sqrt(252.0 * 2400.0) * 0.35),
        spread=float(max(close[-1] * spread_prop, 0.01)),
        kyle_lambda=planted_lambda,
        tick=0.01,
        n_levels=5,
        trade_probability=0.70,
        mean_trade=800.0,
        mean_depth=20_000.0,
        seed=seed + 1,
    )
    mid_change = np.diff(book.mid)
    kyle = kyle_lambda(mid_change, book.signed_volume[1:])

    fan_gbm = _fan(simulate_gbm(close[-1], gbm.mu, gbm.sigma, 252, n_paths=1200, dt=DT, seed=seed))
    heston_price, heston_var = _simulate_heston_stable(close[-1], heston, gbm, seed)
    fan_heston = _fan(heston_price)
    fan_variance = _fan(heston_var)

    merton_paths = simulate_merton(
        close[-1],
        merton.mu,
        max(merton.sigma, 1e-4),
        merton.lam,
        merton.mu_j,
        max(merton.sigma_j, 1e-4),
        252,
        n_paths=1200,
        dt=DT,
        seed=seed + 3,
    )
    gbm_paths = simulate_gbm(close[-1], gbm.mu, gbm.sigma, 252, n_paths=1200, dt=DT, seed=seed + 4)
    centered = log_returns - log_returns.mean()
    moment = float(np.mean(centered**4) / (np.mean(centered**2) ** 2) - 3.0) if centered.size else float("nan")

    return Study(
        symbol=market.symbol,
        seed=seed,
        market=market,
        dates=dates,
        close=close,
        simple_returns=simple,
        log_returns=log_returns,
        drawdown=drawdown_path(close),
        roll_tape=roll_tape,
        roll_rolling_bps=roll_rolling_bps,
        corwin=corwin,
        cs_smooth=cs_smooth_series.to_numpy(dtype=float),
        cs_smooth_dates=pd.DatetimeIndex(cs_smooth_series.index),
        spread_for_lvar=spread_for_lvar,
        amihud=amihud,
        amihud_dates=amihud_dates,
        amihud_rolling=amihud_rolling,
        vpin_values=vpin_result.values,
        vpin_last=vpin_result.last,
        vpin_percentile=vpin_result.percentile,
        seasonality=seasonality,
        volatility=volatility,
        variance_proxy=variance_proxy,
        variance_proxy_name=variance_proxy_name,
        book=book,
        kyle=kyle,
        gbm=gbm,
        ou=ou,
        heston=heston,
        merton=merton,
        garch=garch,
        hmm=hmm,
        states_on_dates=states_on_dates,
        garch_dates=dates[1:],
        fan_gbm=fan_gbm,
        fan_heston=fan_heston,
        fan_variance=fan_variance,
        merton_terminal=merton_paths[-1] / close[-1] - 1.0,
        gbm_terminal=gbm_paths[-1] / close[-1] - 1.0,
        max_drawdowns=bootstrap_max_drawdowns(simple, horizon=252, n_paths=2000, seed=seed),
        excess_kurtosis=moment,
        ann_vol=ann_vol,
        planted_book_lambda=planted_lambda,
        planted_book_spread_bps=float(spread_prop * 1e4),
    )


def _fan(paths: np.ndarray) -> Fan:
    quantiles = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    return Fan(
        p05=quantiles[0],
        p25=quantiles[1],
        p50=quantiles[2],
        p75=quantiles[3],
        p95=quantiles[4],
    )


def _simulate_heston_stable(
    spot: float,
    heston: HestonParams,
    gbm: GBMParams,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    kappa = heston.kappa if np.isfinite(heston.kappa) and heston.kappa > 0.2 else 3.0
    theta = float(np.clip(heston.theta if np.isfinite(heston.theta) else gbm.sigma**2, 0.008, 0.20))
    xi = float(np.clip(heston.xi if np.isfinite(heston.xi) else 0.4, 0.05, 1.1))
    rho = float(np.clip(heston.rho if np.isfinite(heston.rho) else -0.4, -0.85, 0.85))
    v0 = float(np.clip(heston.v0 if np.isfinite(heston.v0) else theta, 0.005, 0.25))
    prices, variance = simulate_heston(
        spot,
        v0,
        gbm.mu,
        kappa,
        theta,
        xi,
        rho,
        252,
        n_paths=900,
        dt=DT,
        seed=seed + 2,
    )
    if not np.isfinite(prices).all():
        prices = simulate_gbm(spot, gbm.mu, gbm.sigma, 252, n_paths=900, dt=DT, seed=seed + 2)
        variance = np.full_like(prices, theta)
    return prices, variance


def _sessions(
    market: MarketData,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Intraday paths that start at the official open, so overnight is excluded."""
    intraday = market.intraday.sort_index()
    grouped = {stamp: frame for stamp, frame in intraday.groupby(intraday.index.normalize())}
    paths: list[np.ndarray] = []
    abs_chunks: list[np.ndarray] = []
    vol_chunks: list[np.ndarray] = []
    time_chunks: list[pd.DatetimeIndex] = []
    for stamp, row in market.daily.iterrows():
        frame = grouped.get(pd.Timestamp(stamp).normalize())
        if frame is None or len(frame) < 20:
            continue
        closes = frame["close"].to_numpy(dtype=float)
        path = np.concatenate([[float(row["open"])], closes])
        if np.any(path <= 0.0) or not np.all(np.isfinite(path)):
            continue
        returns = np.abs(np.diff(np.log(path)))
        paths.append(path)
        abs_chunks.append(returns)
        vol_chunks.append(frame["volume"].to_numpy(dtype=float))
        time_chunks.append(pd.DatetimeIndex(frame.index))
    if not paths:
        empty_time = pd.DatetimeIndex([])
        return [], np.array([]), np.array([]), empty_time
    return paths, np.concatenate(abs_chunks), np.concatenate(vol_chunks), pd.DatetimeIndex(np.concatenate(time_chunks))


def _daily_realized(paths: list[np.ndarray], dates: pd.DatetimeIndex) -> np.ndarray:
    realized = np.array([float(np.sum(np.diff(np.log(path)) ** 2)) for path in paths])
    if realized.size == dates.size:
        return realized
    out = np.full(dates.size, np.nan)
    out[: realized.size] = realized
    return out


def _variance_proxy(
    daily_rv: np.ndarray,
    log_returns: np.ndarray,
) -> tuple[np.ndarray, str, np.ndarray]:
    """Annualized variance proxy aligned with a return series for the leverage correlation."""
    if daily_rv.size == log_returns.size + 1 and np.isfinite(daily_rv[1:]).sum() >= 60:
        proxy = daily_rv[1:] * 252.0
        valid = np.isfinite(proxy)
        return proxy[valid], "annualized intraday realized variance", log_returns[valid]
    finite = daily_rv[np.isfinite(daily_rv)]
    if finite.size >= 60 and finite.size == log_returns.size:
        return finite * 252.0, "annualized intraday realized variance", log_returns
    # A single squared return is too noisy for a half-life. A 10-session rolling
    # quadratic variation is the proxy used when the intraday sample is short,
    # which is the case for the free 5-minute feed.
    window = 10
    squared = log_returns**2
    cumulative = np.cumsum(squared)
    rolled = cumulative[window - 1 :] - np.concatenate([np.array([0.0]), cumulative[:-window]])
    proxy = rolled / window * 252.0
    return proxy, "10-session rolling close-to-close variance", log_returns[window - 1 :]


def _empty_vol(log_returns: np.ndarray) -> VolEstimators:
    qv = float(np.dot(log_returns, log_returns))
    close_vol = float(np.sqrt(qv / log_returns.size * 252.0)) if log_returns.size else float("nan")
    return VolEstimators(
        rv_intraday=float("nan"),
        bipower_intraday=float("nan"),
        two_scale=float("nan"),
        kernel=float("nan"),
        close_to_close=close_vol,
        bipower_close=float("nan"),
        jump_share=float("nan"),
        n_days=0,
    )


def _bars_per_day(market: MarketData) -> int:
    counts = market.intraday.groupby(market.intraday.index.normalize()).size()
    if counts.empty:
        return 78
    return int(max(np.median(counts.to_numpy()), 1))
