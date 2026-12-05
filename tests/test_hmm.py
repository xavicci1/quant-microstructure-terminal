import numpy as np

from qmsdt.stochastic.hmm import fit_gaussian_hmm


def test_hmm_separates_two_volatility_regimes():
    rng = np.random.default_rng(0)
    n = 2_000
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.98 if state[t - 1] == 0 else 0.97
        state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
    scale = np.where(state == 0, 0.005, 0.03)
    returns = rng.normal(0.0, scale)
    fitted = fit_gaussian_hmm(returns, n_states=2, n_iter=30, seed=1)
    assert fitted.variances[0] < fitted.variances[1]
    accuracy = np.mean(fitted.states == state)
    assert accuracy > 0.85
    assert fitted.transition[0, 0] > 0.9
    assert fitted.transition[1, 1] > 0.9
    assert fitted.current_state in (0, 1)
    assert 0.0 < fitted.current_posterior <= 1.0
