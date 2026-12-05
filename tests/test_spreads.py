import math

import numpy as np

from qmsdt.microstructure.spreads import corwin_schultz, roll_spread


def test_roll_recovers_a_constant_spread():
    rng = np.random.default_rng(4)
    n = 40_000
    efficient = np.cumsum(rng.normal(0.0, 0.01, size=n))
    spread = 0.25
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    prices = efficient + 0.5 * spread * sign
    estimate = roll_spread(prices)
    assert abs(estimate.spread - spread) / spread < 0.08


def test_roll_is_zero_when_changes_are_positively_autocorrelated():
    rng = np.random.default_rng(0)
    changes = np.zeros(2_000)
    shock = rng.normal(size=changes.size)
    for index in range(1, changes.size):
        changes[index] = 0.7 * changes[index - 1] + shock[index]
    prices = 100.0 + np.cumsum(changes)
    estimate = roll_spread(prices)
    assert estimate.covariance > 0.0
    assert estimate.spread == 0.0


def test_corwin_schultz_matches_the_closed_form_on_one_pair():
    # Two identical sessions: ln(H/L) = 0.01, so beta = 2 * 0.01**2 and gamma = 0.01**2.
    low = 100.0
    high = 100.0 * math.exp(0.01)
    estimate = corwin_schultz(np.array([high, high, high]), np.array([low, low, low]))
    beta = 2.0 * 0.01**2
    gamma = 0.01**2
    alpha = (math.sqrt(2.0) + 1.0) * (math.sqrt(beta) - math.sqrt(gamma))
    expected = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
    assert abs(estimate.spread - expected) < 1e-12


def test_corwin_schultz_rejects_a_negative_alpha():
    # A two-day range much wider than the single-day ranges forces alpha below zero.
    high = np.array([101.0, 110.0, 101.0])
    low = np.array([100.0, 90.0, 100.0])
    estimate = corwin_schultz(high, low)
    assert np.all(estimate.pair_spreads >= 0.0)
