"""Order-flow imbalance and volume-synchronized toxicity (VPIN)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def order_flow_imbalance(
    bid: np.ndarray,
    ask: np.ndarray,
    bid_size: np.ndarray,
    ask_size: np.ndarray,
) -> np.ndarray:
    """Best-level order-flow imbalance. Cont, Kukanov and Stoikov (2014).

    The returned series has one entry per update after the first:

        e = 1_{Pb' >= Pb} qB' - 1_{Pb' <= Pb} qB
            - 1_{Pa' <= Pa} qA' + 1_{Pa' >= Pa} qA
    """
    bid_px = np.asarray(bid, dtype=float)
    ask_px = np.asarray(ask, dtype=float)
    bid_qty = np.asarray(bid_size, dtype=float)
    ask_qty = np.asarray(ask_size, dtype=float)
    n = bid_px.size
    if not (ask_px.size == bid_qty.size == ask_qty.size == n):
        raise ValueError("book series must have the same length")
    if n < 2:
        raise ValueError("order-flow imbalance needs at least two book states")

    bid_up = bid_px[1:] >= bid_px[:-1]
    bid_down = bid_px[1:] <= bid_px[:-1]
    ask_down = ask_px[1:] <= ask_px[:-1]
    ask_up = ask_px[1:] >= ask_px[:-1]
    imbalance = (
        bid_up.astype(float) * bid_qty[1:]
        - bid_down.astype(float) * bid_qty[:-1]
        - ask_down.astype(float) * ask_qty[1:]
        + ask_up.astype(float) * ask_qty[:-1]
    )
    return imbalance


@dataclass(frozen=True)
class VPINResult:
    """Volume-synchronized probability of informed trading."""

    values: np.ndarray
    last: float
    percentile: float
    bucket_volume: float
    n_buckets: int


def vpin(
    prices: np.ndarray,
    volumes: np.ndarray,
    buckets_per_day: float = 8.0,
    bars_per_day: int = 78,
    window: int = 16,
) -> VPINResult:
    """VPIN via bulk-volume classification. Easley, López de Prado, O'Hara (2012).

    Bars are packed into equal-volume buckets. The buy fraction of a bucket is
    the normal cdf of its price change, standardized by the sample of bucket
    price changes. VPIN is the trailing mean of |buy - sell| / bucket volume.
    """
    price = np.asarray(prices, dtype=float)
    volume = np.asarray(volumes, dtype=float)
    valid = np.isfinite(price) & np.isfinite(volume) & (volume > 0.0)
    price = price[valid]
    volume = volume[valid]
    if price.size < 10:
        raise ValueError("VPIN needs at least ten positive-volume bars")

    approx_days = max(price.size / max(bars_per_day, 1), 1.0)
    target_buckets = max(int(approx_days * buckets_per_day), window + 2)
    bucket_volume = float(volume.sum() / target_buckets)
    if bucket_volume <= 0.0:
        raise ValueError("VPIN bucket volume must be positive")

    changes: list[float] = []
    filled = 0.0
    weighted_price = 0.0
    bucket_start = float(price[0])
    for print_price, bar_volume in zip(price, volume, strict=True):
        remaining = float(bar_volume)
        while remaining > 0.0:
            room = bucket_volume - filled
            take = remaining if remaining < room else room
            filled += take
            weighted_price += take * float(print_price)
            remaining -= take
            if filled >= bucket_volume - 1e-8:
                end_price = weighted_price / filled
                changes.append(end_price - bucket_start)
                bucket_start = end_price
                filled = 0.0
                weighted_price = 0.0

    delta = np.asarray(changes, dtype=float)
    if delta.size < 5:
        raise ValueError("VPIN produced too few volume buckets")
    sigma = float(np.std(delta, ddof=1))
    if sigma <= 0.0:
        buy_fraction = np.ones(delta.size) if float(np.mean(delta)) > 0.0 else np.zeros(delta.size)
        if abs(float(np.mean(delta))) < 1e-15:
            buy_fraction = np.full(delta.size, 0.5)
    else:
        buy_fraction = norm.cdf(delta / sigma)
    imbalance = np.abs(2.0 * buy_fraction - 1.0)
    width = min(window, imbalance.size)
    kernel = np.ones(width) / width
    values = np.convolve(imbalance, kernel, mode="valid")
    last = float(values[-1])
    percentile = float(np.mean(values <= last))
    return VPINResult(
        values=values,
        last=last,
        percentile=percentile,
        bucket_volume=bucket_volume,
        n_buckets=int(delta.size),
    )
