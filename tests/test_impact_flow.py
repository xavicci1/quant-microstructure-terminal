import numpy as np

from qmsdt.microstructure.flow import order_flow_imbalance, vpin
from qmsdt.microstructure.impact import amihud_illiquidity, kyle_lambda


def test_kyle_recovers_a_planted_slope():
    rng = np.random.default_rng(1)
    flow = rng.normal(size=5_000)
    lam = 1.7e-4
    changes = 0.01 + lam * flow + rng.normal(scale=2e-5, size=flow.size)
    estimate = kyle_lambda(changes, flow)
    assert abs(estimate.lam - lam) / lam < 0.05
    assert estimate.r_squared > 0.95


def test_amihud_hand_calculation():
    returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    dollar_volume = np.array([1e6, 2e6, 1e6, 4e6, 2e6])
    expected = np.mean(np.abs(returns) / dollar_volume)
    assert abs(amihud_illiquidity(returns, dollar_volume) - expected) < 1e-18


def test_order_flow_imbalance_hand_calculation():
    bid = np.array([100.0, 100.0])
    ask = np.array([101.0, 101.0])
    bid_size = np.array([10.0, 15.0])
    ask_size = np.array([12.0, 12.0])
    imbalance = order_flow_imbalance(bid, ask, bid_size, ask_size)
    assert imbalance.shape == (1,)
    assert abs(imbalance[0] - 5.0) < 1e-12


def test_vpin_is_high_when_price_trends_and_low_when_it_alternates():
    n = 400
    volume = np.full(n, 100.0)
    trending = vpin(np.linspace(100.0, 110.0, n), volume, buckets_per_day=10, bars_per_day=20, window=5)
    alternating_price = 100.0 + np.where(np.arange(n) % 2 == 0, 0.0, 1.0)
    balanced = vpin(alternating_price, volume, buckets_per_day=10, bars_per_day=20, window=5)
    assert trending.last > 0.7
    assert balanced.last < 0.25
    assert 0.0 <= balanced.last <= 1.0
