import numpy as np
from scipy.stats import norm

from qmsdt.risk.execution import almgren_chriss
from qmsdt.risk.measures import (
    bootstrap_max_drawdowns,
    compounded_returns,
    historical_cvar,
    historical_var,
    liquidity_adjusted_var,
    max_drawdown,
    parametric_cvar,
    parametric_var,
)


def test_gaussian_var_and_cvar_closed_forms():
    rng = np.random.default_rng(6)
    sample = rng.normal(size=200_000)
    alpha = 0.95
    z = norm.ppf(alpha)
    assert abs(parametric_var(sample, alpha) - z) < 0.02
    assert abs(historical_var(sample, alpha) - z) < 0.03
    expected_cvar = norm.pdf(z) / (1.0 - alpha)
    assert abs(parametric_cvar(0.0, 1.0, alpha) - expected_cvar) < 1e-10
    assert abs(historical_cvar(sample, alpha) - expected_cvar) < 0.04
    assert historical_cvar(sample, alpha) > historical_var(sample, alpha)


def test_drawdown_of_a_monotone_path_is_zero_and_a_round_trip_is_half():
    assert max_drawdown(np.array([1.0, 2.0, 3.0])) == 0.0
    assert abs(max_drawdown(np.array([1.0, 2.0, 1.0])) + 0.5) < 1e-12


def test_compounded_two_day_return():
    simple = np.array([0.10, -0.05, 0.02])
    out = compounded_returns(simple, 2)
    expected = np.array([1.1 * 0.95 - 1.0, 0.95 * 1.02 - 1.0])
    assert np.allclose(out, expected)


def test_liquidity_adjustment_exceeds_plain_var():
    rng = np.random.default_rng(2)
    returns = rng.normal(-0.0002, 0.01, size=1_000)
    spreads = np.full(200, 0.0010) + rng.normal(0.0, 0.0001, size=200)
    spreads = np.clip(spreads, 0.0, None)
    result = liquidity_adjusted_var(returns, spreads, 0.95)
    assert result.lvar_half_spread > result.var
    assert result.lvar_bangia >= result.lvar_half_spread


def test_bootstrap_drawdowns_are_negative():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0003, 0.01, size=300)
    drawdowns = bootstrap_max_drawdowns(returns, horizon=60, n_paths=200, seed=3)
    assert drawdowns.shape == (200,)
    assert np.all(drawdowns <= 1e-8)
    assert drawdowns.min() < -0.01


def test_almgren_chriss_boundaries_and_urgency():
    patient = almgren_chriss(2_000, 500.0, sigma_daily=5.0, horizon_days=5.0,
                             temporary_bps=10.0, permanent_bps=4.0, urgency=0.2)
    urgent = almgren_chriss(2_000, 500.0, sigma_daily=5.0, horizon_days=5.0,
                            temporary_bps=10.0, permanent_bps=4.0, urgency=6.0)
    assert abs(patient.remaining[0] - 2_000) < 1e-6
    assert abs(patient.remaining[-1]) < 1e-6
    assert abs(urgent.remaining[0] - 2_000) < 1e-6
    assert abs(urgent.remaining[-1]) < 1e-8
    # The urgent schedule has less inventory left at the midpoint.
    assert urgent.remaining[len(urgent.remaining) // 2] < patient.remaining[len(patient.remaining) // 2]
    assert urgent.temporary_cost > patient.temporary_cost
    assert abs(patient.permanent_cost - urgent.permanent_cost) < 1e-6
    assert patient.frontier_std[0] > patient.frontier_std[-1]
    # Closed form versus a trapezoid of the trajectory.
    dt = patient.times[1] - patient.times[0]
    rate = -np.diff(patient.remaining) / dt
    trap = np.sum(rate**2) * dt
    # The integral of v^2 equals temporary_cost / eta.
    assert abs(trap - patient.temporary_cost / patient.eta) / trap < 0.02
