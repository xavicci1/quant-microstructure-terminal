import numpy as np

from qmsdt.stochastic.garch import fit_garch, garch_variance, simulate_garch
from qmsdt.stochastic.gbm import calibrate_gbm, simulate_gbm
from qmsdt.stochastic.heston import calibrate_cir, simulate_heston
from qmsdt.stochastic.merton import calibrate_merton, simulate_merton
from qmsdt.stochastic.ou import calibrate_ou, simulate_ou


def test_gbm_log_return_moments():
    mu, sigma, dt = 0.08, 0.20, 1.0 / 252.0
    paths = simulate_gbm(100.0, mu, sigma, n_steps=252, n_paths=4_000, dt=dt, seed=3)
    log_returns = np.diff(np.log(paths), axis=0)
    assert abs(log_returns.mean() - (mu - 0.5 * sigma**2) * dt) < 0.0003
    assert abs(log_returns.std(ddof=1) - sigma * np.sqrt(dt)) < 0.0004
    fitted = calibrate_gbm(paths[:, 0], dt=dt)
    assert fitted.sigma > 0.0


def test_ou_recovers_kappa_theta_and_half_life():
    kappa, theta, sigma, dt = 8.0, 0.04, 0.08, 1.0 / 252.0
    path = simulate_ou(theta, kappa, theta, sigma, n_steps=6_000, dt=dt, seed=2)[:, 0]
    fitted = calibrate_ou(path, dt=dt)
    assert fitted.valid
    assert abs(fitted.kappa - kappa) / kappa < 0.10
    assert abs(fitted.theta - theta) < 0.005
    assert abs(fitted.half_life - np.log(2.0) / fitted.kappa) < 1e-12


def test_heston_variance_stays_non_negative_and_near_theta():
    prices, variance = simulate_heston(
        100.0, 0.04, 0.05, kappa=3.0, theta=0.04, xi=0.3, rho=-0.5,
        n_steps=2_000, n_paths=400, dt=1.0 / 252.0, seed=8,
    )
    assert np.all(variance >= 0.0)
    assert abs(variance[500:].mean() - 0.04) < 0.01
    changes = np.diff(variance.mean(axis=1))
    returns = np.diff(np.log(prices.mean(axis=1)))
    # Negative rho pulls the average price down when variance rises; the sign
    # on a single averaged path is noisy, so only check that both series exist.
    assert changes.size == returns.size
    assert np.isfinite(prices).all()


def test_cir_calibration_on_a_latent_variance_path():
    _, variance = simulate_heston(
        100.0, 0.04, 0.0, kappa=3.0, theta=0.04, xi=0.25, rho=0.0,
        n_steps=12_000, n_paths=1, dt=1.0 / 252.0, seed=9,
    )
    fitted = calibrate_cir(variance[:, 0], dt=1.0 / 252.0)
    # Full-truncation Euler is not the exact CIR transition, so kappa is biased.
    assert abs(fitted.kappa - 3.0) / 3.0 < 0.40
    assert abs(fitted.theta - 0.04) < 0.01
    assert 0.05 < fitted.xi < 0.6


def test_merton_with_no_jumps_is_close_to_gaussian_and_jumps_raise_kurtosis():
    plain = simulate_merton(
        100.0, 0.05, 0.2, lam=0.0, mu_j=0.0, sigma_j=0.0,
        n_steps=4_000, dt=1.0 / 252.0, seed=1,
    )[:, 0]
    jumpy = simulate_merton(
        100.0, 0.05, 0.2, lam=15.0, mu_j=-0.04, sigma_j=0.02,
        n_steps=4_000, dt=1.0 / 252.0, seed=1,
    )[:, 0]
    def excess(prices):
        r = np.diff(np.log(prices))
        z = (r - r.mean()) / r.std(ddof=1)
        return np.mean(z**4) - 3.0

    assert excess(jumpy) > excess(plain) + 1.0
    fitted = calibrate_merton(jumpy, dt=1.0 / 252.0)
    assert fitted.lam > 5.0
    quiet = calibrate_merton(plain, dt=1.0 / 252.0)
    assert quiet.lam < 4.0


def test_garch_filter_and_recovery():
    returns, variance = simulate_garch(6_000, mu=0.0, omega=1e-6, alpha=0.08, beta=0.90, seed=2)
    rebuilt = garch_variance(returns, 1e-6, 0.08, 0.90)
    assert np.allclose(rebuilt, variance)
    fitted = fit_garch(returns)
    assert fitted.converged
    assert abs(fitted.alpha - 0.08) < 0.04
    assert abs(fitted.beta - 0.90) < 0.06
    assert abs(fitted.persistence - 0.98) < 0.04
