"""Two- and three-state Gaussian hidden Markov model on returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HMMResult:
    means: np.ndarray
    variances: np.ndarray
    transition: np.ndarray
    start: np.ndarray
    posterior: np.ndarray
    states: np.ndarray
    loglik: float
    n_iter: int

    @property
    def n_states(self) -> int:
        return int(self.means.size)

    @property
    def current_state(self) -> int:
        return int(self.states[-1])

    @property
    def current_posterior(self) -> float:
        return float(self.posterior[-1, self.current_state])

    def state_name(self, state: int | None = None) -> str:
        index = self.current_state if state is None else state
        if self.n_states == 2:
            return "Calm" if index == 0 else "Stressed"
        return f"State {index + 1}"


def _log_emission(series: np.ndarray, mean: float, variance: float) -> np.ndarray:
    return -0.5 * (np.log(2.0 * np.pi * variance) + (series - mean) ** 2 / variance)


def fit_gaussian_hmm(
    series: np.ndarray,
    n_states: int = 2,
    n_iter: int = 40,
    seed: int = 7,
    tol: float = 1e-5,
) -> HMMResult:
    """Baum-Welch for a Gaussian HMM. States are ordered by increasing variance.

    Initialization splits the sample into equal groups by absolute return, so
    the first pass already separates a quiet state from a volatile one when
    that separation is in the data.
    """
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    if n_states < 2:
        raise ValueError("the HMM needs at least two states")
    if values.size < n_states * 20:
        raise ValueError("the HMM sample is too short for the requested number of states")

    order = np.argsort(np.abs(values))
    folds = np.array_split(order, n_states)
    means = np.array([float(values[idx].mean()) for idx in folds])
    variances = np.array([max(float(values[idx].var()), 1e-10) for idx in folds])
    rank = np.argsort(variances)
    means = means[rank]
    variances = variances[rank]
    stay = 0.94
    transition = np.full((n_states, n_states), (1.0 - stay) / (n_states - 1))
    np.fill_diagonal(transition, stay)
    start = np.full(n_states, 1.0 / n_states)

    previous = -np.inf
    posterior = np.full((values.size, n_states), 1.0 / n_states)
    loglik = previous
    used = 0
    for iteration in range(1, n_iter + 1):
        used = iteration
        log_b = np.column_stack(
            [_log_emission(values, means[k], variances[k]) for k in range(n_states)]
        )
        log_a = np.log(np.maximum(transition, 1e-300))
        log_start = np.log(np.maximum(start, 1e-300))
        log_alpha = np.empty_like(log_b)
        log_alpha[0] = log_start + log_b[0]
        for t in range(1, values.size):
            stacked = log_alpha[t - 1][:, None] + log_a
            log_alpha[t] = np.logaddexp.reduce(stacked, axis=0) + log_b[t]
        loglik = float(np.logaddexp.reduce(log_alpha[-1]))

        log_beta = np.zeros_like(log_b)
        for t in range(values.size - 2, -1, -1):
            stacked = log_a + log_b[t + 1][None, :] + log_beta[t + 1][None, :]
            log_beta[t] = np.logaddexp.reduce(stacked, axis=1)

        log_gamma = log_alpha + log_beta
        log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
        posterior = np.exp(log_gamma)

        expected_transitions = np.zeros((n_states, n_states))
        for t in range(values.size - 1):
            joint = (
                log_alpha[t][:, None]
                + log_a
                + log_b[t + 1][None, :]
                + log_beta[t + 1][None, :]
            )
            joint -= np.logaddexp.reduce(joint, axis=None)
            expected_transitions += np.exp(joint)

        start = posterior[0] / posterior[0].sum()
        row_mass = expected_transitions.sum(axis=1, keepdims=True)
        transition = expected_transitions / np.maximum(row_mass, 1e-300)
        occupancy = posterior.sum(axis=0)
        means = (posterior * values[:, None]).sum(axis=0) / np.maximum(occupancy, 1e-300)
        variances = (posterior * (values[:, None] - means) ** 2).sum(axis=0) / np.maximum(occupancy, 1e-300)
        variances = np.maximum(variances, 1e-12)
        if abs(loglik - previous) < tol * (1.0 + abs(loglik)):
            break
        previous = loglik

    # Viterbi on the fitted parameters, then reorder states by variance.
    log_b = np.column_stack([_log_emission(values, means[k], variances[k]) for k in range(n_states)])
    log_a = np.log(np.maximum(transition, 1e-300))
    log_start = np.log(np.maximum(start, 1e-300))
    delta = np.empty_like(log_b)
    psi = np.zeros_like(log_b, dtype=int)
    delta[0] = log_start + log_b[0]
    for t in range(1, values.size):
        stacked = delta[t - 1][:, None] + log_a
        psi[t] = np.argmax(stacked, axis=0)
        delta[t] = np.max(stacked, axis=0) + log_b[t]
    states = np.empty(values.size, dtype=int)
    states[-1] = int(np.argmax(delta[-1]))
    for t in range(values.size - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    rank = np.argsort(variances)
    inverse = np.empty_like(rank)
    inverse[rank] = np.arange(n_states)
    return HMMResult(
        means=means[rank],
        variances=variances[rank],
        transition=transition[np.ix_(rank, rank)],
        start=start[rank],
        posterior=posterior[:, rank],
        states=inverse[states],
        loglik=loglik,
        n_iter=used,
    )
