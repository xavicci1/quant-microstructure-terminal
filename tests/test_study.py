import numpy as np

from qmsdt.study import _variance_proxy, build_study
from qmsdt.viewmodel import client_view


def test_synthetic_study_is_finite_and_offline(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("Yahoo Finance should not be called for a synthetic study")

    monkeypatch.setattr("qmsdt.data.load.fetch_yahoo", boom)
    study = build_study("DEMO", source="synthetic", seed=7)
    assert study.market.daily_source == "synthetic"
    assert study.market.model_spread == 0.0008
    assert study.close.size > 200
    assert np.isfinite(study.ann_vol)
    assert study.hmm.n_states == 2
    assert 0.0 <= study.vpin_last <= 1.0
    assert study.volatility.n_days > 100
    view = client_view(study, notional=1_000_000, alpha=0.95)
    assert view.risk.cvar_1d >= view.risk.var_1d
    assert view.risk.liquidity.lvar_half_spread >= view.risk.var_1d
    assert view.execution.expected_cost > 0.0
    assert len(view.paragraphs) == 6
    assert view.metrics
    text = " ".join(view.paragraphs)
    assert "1,000,000" in text or "$1,000,000" in text


def test_short_intraday_sample_uses_a_rolling_variance_proxy():
    log_returns = np.linspace(0.001, 0.002, 40)
    daily_rv = np.full(41, np.nan)
    daily_rv[-5:] = 1e-4
    proxy, name, aligned = _variance_proxy(daily_rv, log_returns)
    assert name.startswith("10-session")
    assert proxy.shape == aligned.shape == (31,)
    assert np.all(np.isfinite(proxy))
