"""Choose a market tape: Yahoo when it answers, synthetic otherwise."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from qmsdt.data.synthetic import synthesize
from qmsdt.data.yahoo import fetch_yahoo


@dataclass
class MarketData:
    symbol: str
    daily: pd.DataFrame
    intraday: pd.DataFrame
    daily_source: str
    intraday_source: str
    note: str
    model_spread: float | None


def load_market(symbol: str, source: str = "auto", seed: int = 7) -> MarketData:
    """Load ``symbol``. ``source`` is ``auto``, ``yahoo`` or ``synthetic``.

    ``auto`` and ``yahoo`` both fall back to the seeded synthetic tape when the
    download fails, so the terminal still opens offline. The note records which
    path was taken.
    """
    mode = source.lower().strip()
    if mode not in {"auto", "yahoo", "synthetic"}:
        raise ValueError("source must be auto, yahoo or synthetic")
    if mode == "synthetic":
        tape = synthesize(symbol, seed=seed)
        return MarketData(
            symbol=symbol,
            daily=tape.daily,
            intraday=tape.intraday,
            daily_source="synthetic",
            intraday_source="synthetic",
            note=tape.note,
            model_spread=tape.spread,
        )

    daily, intraday = fetch_yahoo(symbol)
    if daily is None:
        tape = synthesize(symbol, seed=seed)
        reason = (
            "Yahoo Finance did not return usable daily history."
            if mode == "yahoo"
            else "Yahoo Finance was unreachable."
        )
        return MarketData(
            symbol=symbol,
            daily=tape.daily,
            intraday=tape.intraday,
            daily_source="synthetic",
            intraday_source="synthetic",
            note=f"{reason} {tape.note}",
            model_spread=tape.spread,
        )

    if intraday is None or intraday.empty:
        tape = synthesize(symbol, seed=seed)
        return MarketData(
            symbol=symbol,
            daily=daily,
            intraday=tape.intraday,
            daily_source="yahoo",
            intraday_source="synthetic",
            note=(
                f"Daily bars for {symbol} are from Yahoo Finance. "
                "The intraday session and the trade prints are synthetic, scaled as a "
                "large-cap profile, because the 5-minute download did not return data."
            ),
            model_spread=tape.spread,
        )

    intraday = intraday.copy()
    if "trade" not in intraday.columns:
        intraday["trade"] = intraday["close"]
    return MarketData(
        symbol=symbol,
        daily=daily,
        intraday=intraday,
        daily_source="yahoo",
        intraday_source="yahoo",
        note=(
            f"Daily and 5-minute bars for {symbol} are from Yahoo Finance. "
            "Five-minute closes stand in for trade prints. The limit-order book is simulated."
        ),
        model_spread=None,
    )
