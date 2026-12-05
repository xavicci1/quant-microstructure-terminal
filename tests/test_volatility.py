import numpy as np

from qmsdt.microstructure.volatility import (
    bipower_variation,
    realized_kernel,
    realized_variance,
    two_scale_variance,
)


def test_realized_variance_is_the_sum_of_squares():
    returns = np.array([0.01, -0.02, 0.005, 0.004])
    assert abs(realized_variance(returns) - np.sum(returns**2)) < 1e-15


def test_bipower_matches_the_definition():
    returns = np.array([0.01, -0.02, 0.005, -0.004, 0.003])
    expected = (np.pi / 2.0) * np.sum(np.abs(returns[1:]) * np.abs(returns[:-1]))
    assert abs(bipower_variation(returns) - expected) < 1e-12


def test_two_scale_and_kernel_remove_noise_bias():
    rng = np.random.default_rng(11)
    n = 20_000
    dt = 1.0 / n
    sigma = 0.2
    efficient = np.cumsum(sigma * np.sqrt(dt) * rng.normal(size=n))
    noisy = efficient + rng.normal(scale=0.0015, size=n)
    rv = realized_variance(np.diff(noisy))
    tsrv = two_scale_variance(noisy, scale=25)
    kernel = realized_kernel(np.diff(noisy), bandwidth=40)
    true = sigma**2
    assert abs(tsrv - true) < abs(rv - true)
    assert abs(kernel - true) < abs(rv - true)
    assert abs(tsrv - true) / true < 0.35
    assert abs(kernel - true) / true < 0.35
