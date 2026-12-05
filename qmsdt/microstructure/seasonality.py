"""Intraday seasonality of volume and absolute returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Seasonality:
    minute_of_day: np.ndarray
    volume_factor: np.ndarray
    abs_return_factor: np.ndarray

    @property
    def open_close_vs_midday(self) -> float:
        """Mean factor in the first and last 30 minutes, divided by the midday factor."""
        if self.minute_of_day.size == 0:
            return float("nan")
        minute = self.minute_of_day
        edges = (minute <= minute.min() + 30) | (minute >= minute.max() - 30)
        middle = (minute >= 12 * 60) & (minute <= 13 * 60)
        if not np.any(middle):
            return float("nan")
        edge_level = float(np.nanmean(self.abs_return_factor[edges]))
        mid_level = float(np.nanmean(self.abs_return_factor[middle]))
        if mid_level <= 0.0:
            return float("nan")
        return edge_level / mid_level


def intraday_seasonality(
    timestamps: pd.DatetimeIndex | np.ndarray,
    volume: np.ndarray,
    abs_returns: np.ndarray,
) -> Seasonality:
    """Average volume and absolute return by minute of day, scaled to mean 1.

    A liquid equity session typically produces a U-shape: the open and the
    close print more volume and more absolute return than the middle of the day.
    """
    stamps = pd.DatetimeIndex(pd.to_datetime(timestamps))
    volume_arr = np.asarray(volume, dtype=float)
    move = np.asarray(abs_returns, dtype=float)
    if not (stamps.size == volume_arr.size == move.size):
        raise ValueError("timestamps, volume and returns must align")
    valid = np.isfinite(volume_arr) & np.isfinite(move)
    if valid.sum() < 10:
        raise ValueError("seasonality needs at least ten bars")
    frame = pd.DataFrame(
        {
            "minute": stamps[valid].hour * 60 + stamps[valid].minute,
            "volume": volume_arr[valid],
            "abs_return": move[valid],
        }
    )
    grouped = frame.groupby("minute", sort=True).mean(numeric_only=True)
    volume_mean = float(grouped["volume"].mean())
    move_mean = float(grouped["abs_return"].mean())
    volume_factor = grouped["volume"].to_numpy() / volume_mean if volume_mean > 0 else grouped["volume"].to_numpy()
    move_factor = (
        grouped["abs_return"].to_numpy() / move_mean if move_mean > 0 else grouped["abs_return"].to_numpy()
    )
    return Seasonality(
        minute_of_day=grouped.index.to_numpy(dtype=float),
        volume_factor=np.asarray(volume_factor, dtype=float),
        abs_return_factor=np.asarray(move_factor, dtype=float),
    )
