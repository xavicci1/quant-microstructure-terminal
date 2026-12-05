"""Risk view on top of a fitted study. Cheap relative to rebuilding the tape."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qmsdt.format import bps, dollars, number, pct
from qmsdt.narrative import client_brief
from qmsdt.risk.execution import ExecutionResult, almgren_chriss
from qmsdt.risk.measures import (
    RiskSummary,
    compounded_returns,
    historical_cvar,
    historical_var,
    liquidity_adjusted_var,
    parametric_cvar,
    parametric_var,
)
from qmsdt.study import Study


@dataclass(frozen=True)
class ClientView:
    study: Study
    alpha: float
    notional: float
    horizon_days: int
    temporary_bps: float
    permanent_bps: float
    urgency: float
    risk: RiskSummary
    execution: ExecutionResult
    paragraphs: list[str]
    lede: str
    metrics: list[tuple[str, str]]


def client_view(
    study: Study,
    notional: float = 1_000_000.0,
    alpha: float = 0.95,
    horizon_days: int = 5,
    temporary_bps: float = 8.0,
    permanent_bps: float = 4.0,
    urgency: float = 1.5,
) -> ClientView:
    notional = float(notional) if np.isfinite(notional) and notional > 0 else 1_000_000.0
    alpha = float(alpha) if alpha in (0.95, 0.99) else 0.95
    horizon = int(min(max(int(horizon_days), 1), 20))
    temporary_bps = float(np.clip(temporary_bps, 0.0, 100.0))
    permanent_bps = float(np.clip(permanent_bps, 0.0, 100.0))
    urgency = float(np.clip(urgency, 0.05, 8.0))

    returns = study.simple_returns
    var_1d = historical_var(returns, alpha)
    cvar_1d = historical_cvar(returns, alpha)
    var_param = parametric_var(returns, alpha)
    mu = float(np.mean(returns))
    sigma = float(np.std(returns, ddof=1))
    cvar_param = parametric_cvar(mu, sigma, alpha)
    ten = compounded_returns(returns, 10) if returns.size >= 10 else returns
    horizon_returns = compounded_returns(returns, horizon) if returns.size >= horizon else returns
    liquidity = liquidity_adjusted_var(returns, study.spread_for_lvar, alpha)
    from qmsdt.risk.measures import DrawdownResult

    risk = RiskSummary(
        alpha=alpha,
        var_1d=var_1d,
        cvar_1d=cvar_1d,
        var_parametric=var_param,
        cvar_parametric=cvar_param,
        var_10d=historical_var(ten, alpha),
        cvar_10d=historical_cvar(ten, alpha),
        var_horizon=historical_var(horizon_returns, alpha),
        cvar_horizon=historical_cvar(horizon_returns, alpha),
        horizon=horizon,
        liquidity=liquidity,
        drawdown=DrawdownResult(historical=float(study.drawdown.min()), bootstrap=study.max_drawdowns),
    )
    shares = notional / study.close[-1]
    sigma_daily = study.close[-1] * study.ann_vol / np.sqrt(252.0)
    execution = almgren_chriss(
        shares=shares,
        price=float(study.close[-1]),
        sigma_daily=float(sigma_daily),
        horizon_days=float(horizon),
        temporary_bps=temporary_bps,
        permanent_bps=permanent_bps,
        urgency=urgency,
    )
    paragraphs = client_brief(study, risk, execution, notional)
    regime = study.hmm.state_name()
    metrics = [
        ("Last", number(study.close[-1], 2)),
        ("Ann. vol", pct(study.ann_vol)),
        ("Roll", bps(study.roll_tape.spread)),
        ("Corwin-Schultz", bps(study.corwin.spread)),
        ("Amihud ×10^6", number(study.amihud * 1e6, 4)),
        ("VPIN", number(study.vpin_last, 2)),
        (f"{pct(alpha, 0)} 1d VaR", dollars(var_1d * notional)),
        (f"{pct(alpha, 0)} 1d CVaR", dollars(cvar_1d * notional)),
        ("LVaR + ½ spread", dollars(liquidity.lvar_half_spread * notional)),
        ("Regime", f"{regime}  {pct(study.hmm.current_posterior, 0)}"),
    ]
    return ClientView(
        study=study,
        alpha=alpha,
        notional=notional,
        horizon_days=horizon,
        temporary_bps=temporary_bps,
        permanent_bps=permanent_bps,
        urgency=urgency,
        risk=risk,
        execution=execution,
        paragraphs=paragraphs,
        lede=paragraphs[0],
        metrics=metrics,
    )
