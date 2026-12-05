"""Client-facing reading of the fitted numbers."""

from __future__ import annotations

from qmsdt.format import bps, days, dollars, number, pct
from qmsdt.risk.execution import ExecutionResult
from qmsdt.risk.measures import RiskSummary
from qmsdt.study import Study


def client_brief(
    study: Study,
    risk: RiskSummary,
    execution: ExecutionResult,
    notional: float,
) -> list[str]:
    """Five short notes a wealth manager can read without opening the model file."""
    source = _source_phrase(study)
    var_dollars = risk.var_1d * notional
    cvar_dollars = risk.cvar_1d * notional
    lvar_dollars = risk.liquidity.lvar_half_spread * notional
    bangia_dollars = risk.liquidity.lvar_bangia * notional
    half_spread_cost = risk.liquidity.half_spread * notional
    regime = study.hmm.state_name()
    posterior = study.hmm.current_posterior
    impact_10k = study.kyle.lam * 10_000.0
    impact_bps = impact_10k / study.close[-1] * 1e4 if study.close[-1] else float("nan")
    planted_bps = study.planted_book_lambda * 10_000.0 / study.close[-1] * 1e4
    dd_median = abs(float(np_median(study.max_drawdowns)))
    dd_tail = abs(float(np_quantile(study.max_drawdowns, 0.05)))
    historical_dd = abs(float(study.drawdown.min()))

    tape = (
        f"{study.symbol} {source}. Close-to-close volatility is {pct(study.ann_vol)} annualized "
        f"and the latest close is {number(study.close[-1], 2)}. "
        f"On a {dollars(notional)} book, the one-day {pct(risk.alpha, 0)} historical VaR is "
        f"{dollars(var_dollars)} ({pct(risk.var_1d)}). "
        f"CVaR, the average loss on days beyond that threshold, is {dollars(cvar_dollars)} "
        f"({pct(risk.cvar_1d)}). The distance between the two is the tail a single quantile leaves unnamed."
    )

    liquidity = (
        f"Corwin-Schultz puts the average proportional spread at {bps(study.corwin.spread)}. "
        f"Roll, applied to log trade prints, reads {bps(study.roll_tape.spread)}. "
        f"Half of the Corwin-Schultz spread on this notional is {dollars(half_spread_cost)}, "
        f"which is the cost of crossing the book once. "
        f"Adding that half-spread to historical VaR produces a liquidity-adjusted VaR of "
        f"{dollars(lvar_dollars)}. The Bangia add-on, which also charges for spread volatility, "
        f"moves the figure to {dollars(bangia_dollars)}. "
        f"Amihud illiquidity, scaled by 10^6, is {number(study.amihud * 1e6, 4)}."
    )

    book = (
        f"Consolidated depth is not on the free feed, so the order-book panel is a simulated session "
        f"scaled to the last price and to sample volatility, with a quote spread of {number(study.planted_book_spread_bps, 1)} bp. "
        f"Permanent impact was planted at {number(planted_bps, 1)} bp per 10,000 shares. "
        f"The Kyle regression on that session estimates {number(impact_bps, 1)} bp "
        f"per 10,000 shares (lambda {number(study.kyle.lam, 4)} per share, "
        f"t-statistic {number(study.kyle.t_stat, 1)}, R² {number(study.kyle.r_squared, 2)}). "
        f"VPIN, the volume-synchronized imbalance, finishes at {number(study.vpin_last, 2)}, "
        f"the {_ordinal(study.vpin_percentile)} percentile of its own sample. "
        f"{_vpin_sentence(study.vpin_percentile)}"
    )

    dynamics = (
        f"The variance filter puts the latest session in {regime} with posterior {pct(posterior, 0)}. "
        f"GARCH(1,1) persistence is {number(study.garch.persistence, 3)}, so a volatility shock "
        f"decays with a half-life of {days(study.garch.half_life_days)}. "
        f"The Ornstein-Uhlenbeck fit on the {study.variance_proxy_name} "
        f"{_ou_sentence(study)}. "
        f"Close-to-close excess kurtosis is {number(study.excess_kurtosis, 2)}. "
        f"The Merton threshold estimator counts {study.merton.n_jumps} jumps "
        f"({number(study.merton.lam, 1)} per year) with a mean log jump of {pct(study.merton.mu_j)}. "
        f"Bipower variation attributes {pct(study.volatility.jump_share)} of close-to-close quadratic "
        f"variation to a jump component."
    )

    trading = (
        f"Liquidating {number(execution.shares, 0)} shares ({dollars(execution.notional)}) "
        f"over {number(execution.horizon_days, 0)} sessions at urgency κT = {number(execution.kappa * execution.horizon_days, 2)} "
        f"has an expected implementation shortfall of {number(execution.cost_bps, 1)} bp "
        f"({dollars(execution.expected_cost)}). "
        f"Permanent impact contributes {dollars(execution.permanent_cost)} of that and does not depend on the schedule. "
        f"Temporary impact contributes {dollars(execution.temporary_cost)}. "
        f"The standard deviation of shortfall under this schedule is {dollars(np_sqrt(execution.cost_variance))}. "
        f"A rebalance with no cash deadline can sit near the patient end of the frontier. "
        f"A redemption with a known settlement date is the case for a higher urgency and a wider expected cost."
    )

    drawdowns = (
        f"The worst peak-to-trough move in the loaded window is {pct(historical_dd)}. "
        f"Bootstrap paths that resample this sample's daily returns for one year have a median "
        f"maximum drawdown of {pct(dd_median)} and a 95th percentile of {pct(dd_tail)} "
        f"({dollars(dd_tail * notional)} on the stated notional). "
        f"One-day VaR does not size a position for a client who cannot sit through that path. "
        f"Intraday realized volatility is {pct(study.volatility.rv_intraday)} against a two-scale estimate of "
        f"{pct(study.volatility.two_scale)} and a realized-kernel estimate of {pct(study.volatility.kernel)}. "
        f"The gap versus close-to-close volatility is mostly the overnight move, which the intraday estimators exclude."
    )
    return [tape, liquidity, book, dynamics, trading, drawdowns]


def _source_phrase(study: Study) -> str:
    daily = study.market.daily_source
    intra = study.market.intraday_source
    start = study.dates[0].date().isoformat()
    end = study.dates[-1].date().isoformat()
    if daily == "yahoo" and intra == "yahoo":
        origin = "Yahoo Finance daily and 5-minute bars"
    elif daily == "yahoo":
        origin = "Yahoo Finance daily bars, with a synthetic intraday session"
    else:
        origin = "a seeded synthetic large-cap tape"
    return f"is loaded from {origin}, {start} to {end}, {study.dates.size} sessions"


def _ou_sentence(study: Study) -> str:
    if not study.ou.valid:
        return "does not support a positive finite half-life in this sample"
    return (
        f"has kappa {number(study.ou.kappa, 2)} per year and a half-life of "
        f"{days(study.ou.half_life_days)} (R² {number(study.ou.r_squared, 2)})"
    )


def _ordinal(percentile: float) -> str:
    percent = int(round(percentile * 100))
    if 10 <= percent % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(percent % 10, "th")
    return f"{percent}{suffix}"


def _vpin_sentence(percentile: float) -> str:
    if percentile >= 0.80:
        return (
            "That is inside the top quintile of this sample, the region where the VPIN literature "
            "reports a higher chance of trading against informed flow. Working a large order more slowly "
            "is the conservative response."
        )
    return (
        "That sits outside the top quintile of this sample, so the toxicity reading is not, by itself, "
        "a reason to abandon a patient execution schedule."
    )


def np_median(values) -> float:
    import numpy as np

    return float(np.median(values))


def np_quantile(values, q: float) -> float:
    import numpy as np

    return float(np.quantile(values, q))


def np_sqrt(value: float) -> float:
    import math

    return math.sqrt(max(value, 0.0))
