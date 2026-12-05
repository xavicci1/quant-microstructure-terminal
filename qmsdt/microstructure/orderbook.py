"""Simulated limit-order book.

Tick-level quotes are not on the free daily feed, so the terminal simulates a
short session. The mid is a random walk plus a linear permanent impact
(Kyle). An inventory-aware market maker posts a five-level book around that
mid. Market orders consume the queue and walk the book when the touch is not
deep enough.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BookSimulation:
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    signed_volume: np.ndarray
    trade_price: np.ndarray
    depth_bid: np.ndarray
    depth_ask: np.ndarray
    tick: float
    planted_lambda: float
    planted_spread: float


def _consume(queue: np.ndarray, quantity: float) -> int:
    """Consume ``quantity`` from the touch outward. Returns extra levels walked."""
    remaining = float(quantity)
    walked = 0
    for level, available in enumerate(queue):
        if remaining <= available:
            queue[level] = available - remaining
            return walked
        remaining -= available
        queue[level] = 0.0
        walked += 1
    return walked


def simulate_order_book(
    n_events: int = 4000,
    s0: float = 100.0,
    step_vol: float = 0.02,
    spread: float = 0.10,
    kyle_lambda: float = 0.0,
    tick: float = 0.01,
    n_levels: int = 5,
    trade_probability: float = 0.45,
    mean_trade: float = 400.0,
    mean_depth: float = 2500.0,
    seed: int = 7,
) -> BookSimulation:
    """Simulate one session of quotes, trades and a relative depth profile.

    ``spread`` is the base dollar width of the quote. ``kyle_lambda`` is the
    permanent price change per share of signed market flow. ``step_vol`` is the
    dollar standard deviation of the efficient move between events.
    """
    if n_events < 20:
        raise ValueError("order-book simulation needs at least 20 events")
    if spread <= 0.0 or tick <= 0.0 or s0 <= 0.0:
        raise ValueError("spread, tick and price must be positive")
    if n_levels < 1:
        raise ValueError("the book needs at least one level")

    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=n_events)
    trade_draws = rng.random(size=n_events)
    sign_draws = rng.random(size=n_events)
    sizes = rng.lognormal(mean=np.log(mean_trade), sigma=0.35, size=n_events)
    arrival = np.linspace(mean_depth, mean_depth * 0.35, n_levels)

    mid = np.empty(n_events)
    bid = np.empty(n_events)
    ask = np.empty(n_events)
    bid_size = np.empty(n_events)
    ask_size = np.empty(n_events)
    signed = np.empty(n_events)
    trade_price = np.full(n_events, np.nan)
    depth_bid = np.empty((n_events, n_levels))
    depth_ask = np.empty((n_events, n_levels))

    price = float(s0)
    inventory = 0.0
    bid_queue = rng.exponential(arrival)
    ask_queue = rng.exponential(arrival)

    for event in range(n_events):
        price = max(price + step_vol * float(shocks[event]), tick * 5.0)
        bid_queue = bid_queue * 0.90 + rng.exponential(arrival)
        ask_queue = ask_queue * 0.90 + rng.exponential(arrival)

        traded = 0.0
        if trade_draws[event] < trade_probability:
            # A long inventory makes the market maker a more aggressive seller,
            # so the next market buy is slightly more likely.
            buy_probability = 0.5 - 0.15 * np.tanh(inventory / (mean_depth * 4.0))
            direction = 1.0 if sign_draws[event] < buy_probability else -1.0
            quantity = float(sizes[event])
            half = max(spread / 2.0, tick)
            if direction > 0.0:
                trade_price[event] = price + half
                walked = _consume(ask_queue, quantity)
            else:
                trade_price[event] = price - half
                walked = _consume(bid_queue, quantity)
            price += kyle_lambda * direction * quantity + direction * walked * tick
            inventory -= direction * quantity
            traded = direction * quantity
            bid_queue = np.maximum(bid_queue, 1.0)
            ask_queue = np.maximum(ask_queue, 1.0)

        half = max(spread / 2.0 + 1e-6 * abs(inventory), tick)
        skew = float(np.clip(2e-6 * inventory, -0.4 * half, 0.4 * half))
        quoted_bid = price - half - skew
        quoted_ask = max(price + half - skew, quoted_bid + tick)
        tilt = float(np.clip(inventory / (mean_depth * 5.0), -0.8, 0.8))
        shown_bid = bid_queue * np.exp(-tilt)
        shown_ask = ask_queue * np.exp(tilt)

        mid[event] = price
        bid[event] = quoted_bid
        ask[event] = quoted_ask
        bid_size[event] = float(shown_bid[0])
        ask_size[event] = float(shown_ask[0])
        signed[event] = traded
        depth_bid[event] = shown_bid
        depth_ask[event] = shown_ask

    return BookSimulation(
        mid=mid,
        bid=bid,
        ask=ask,
        bid_size=bid_size,
        ask_size=ask_size,
        signed_volume=signed,
        trade_price=trade_price,
        depth_bid=depth_bid,
        depth_ask=depth_ask,
        tick=tick,
        planted_lambda=kyle_lambda,
        planted_spread=spread,
    )
