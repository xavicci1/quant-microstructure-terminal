"""Seeded large-cap tape: two-regime volatility, overnight jumps, U-shaped session."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Proportional spread planted in the high/low and in the trade prints.
PLANTED_SPREAD = 0.0008
START_PRICE = 480.0


@dataclass(frozen=True)
class SyntheticTape:
    daily: pd.DataFrame
    intraday: pd.DataFrame
    spread: float
    note: str


def _u_shape(n_bars: int) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, n_bars)
    factor = 0.55 + 2.6 * (grid - 0.5) ** 2
    return factor / factor.mean()


def synthesize(symbol: str, seed: int = 7, n_days: int = 504, n_bars: int = 78) -> SyntheticTape:
    """Two years of business days and a matching 5-minute session.

    The daily return is a regime-switching diffusion plus a rare negative jump
    placed in the overnight move. Intraday increments sum to the open-to-close
    return and are scaled by a U-shaped activity factor. High and low are
    shifted by half the planted spread in log space, which is the observation
    model behind Corwin-Schultz.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    calm_vol, stress_vol = 0.10, 0.48
    calm_drift, stress_drift = 0.12, -0.18

    state = 0
    states = np.empty(n_days, dtype=int)
    for day in range(n_days):
        states[day] = state
        stay = 0.992 if state == 0 else 0.975
        if rng.random() > stay:
            state = 1 - state

    sigma = np.where(states == 0, calm_vol, stress_vol)
    mu = np.where(states == 0, calm_drift, stress_drift)
    jump_count = rng.poisson(1.2 * dt, size=n_days)
    jump = np.zeros(n_days)
    maximum = int(jump_count.max()) if n_days else 0
    for count in range(1, maximum + 1):
        active = jump_count >= count
        jump[active] += rng.normal(-0.045, 0.01, size=int(active.sum()))

    diffusion_vol = sigma * np.sqrt(dt)
    overnight = rng.normal(scale=np.sqrt(0.30) * diffusion_vol) + jump
    intraday_target = (mu - 0.5 * sigma**2) * dt + rng.normal(scale=np.sqrt(0.70) * diffusion_vol)

    shape = _u_shape(n_bars)
    raw = rng.normal(size=(n_days, n_bars)) * shape
    centered = raw - raw.mean(axis=1, keepdims=True)
    scale = (np.sqrt(0.70) * diffusion_vol / np.sqrt(n_bars))[:, None] / np.maximum(
        centered.std(axis=1, keepdims=True, ddof=0),
        1e-12,
    )
    intrabar = centered * scale + (intraday_target / n_bars)[:, None]

    log_prev = np.empty(n_days)
    running = np.log(START_PRICE)
    day_log = overnight + intraday_target
    for day in range(n_days):
        log_prev[day] = running
        running += day_log[day]

    log_open = log_prev + overnight
    log_bars = log_open[:, None] + np.cumsum(intrabar, axis=1)
    log_path = np.concatenate([log_open[:, None], log_bars], axis=1)
    log_close = log_bars[:, -1]
    half = PLANTED_SPREAD / 2.0
    high = np.exp(log_path.max(axis=1) + half)
    low = np.exp(log_path.min(axis=1) - half)
    open_px = np.exp(log_open)
    close = np.exp(log_close)

    daily_shares = np.where(states == 0, 7.5e6, 13.0e6) * rng.lognormal(0.0, 0.22, size=n_days)
    bar_weight = shape / shape.sum()
    bar_volume = daily_shares[:, None] * bar_weight

    signs = rng.choice(np.array([-1.0, 1.0]), size=log_bars.shape)
    trade = np.exp(log_bars + signs * half)

    days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    daily = pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": daily_shares,
        },
        index=pd.DatetimeIndex(days, name="date"),
    )

    end_minute = 9 * 60 + 35 + np.arange(n_bars) * 5
    offsets = end_minute.astype("timedelta64[m]")
    stamps = (days.values.astype("datetime64[D]")[:, None] + offsets[None, :]).ravel()
    intraday = pd.DataFrame(
        {
            "close": np.exp(log_bars).ravel(),
            "volume": bar_volume.ravel(),
            "trade": trade.ravel(),
        },
        index=pd.DatetimeIndex(stamps, name="timestamp"),
    )
    note = (
        f"Synthetic large-cap path for {symbol} (seed {seed}). "
        "Two-regime volatility, rare overnight jumps, an 8.0 bp proportional spread "
        "and a U-shaped intraday profile. Business days only; exchange holidays are not removed."
    )
    return SyntheticTape(daily=daily, intraday=intraday, spread=PLANTED_SPREAD, note=note)
