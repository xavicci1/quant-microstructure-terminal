"""Yahoo Finance loader. Any failure returns None so the caller can fall back."""

from __future__ import annotations

import pandas as pd


def fetch_yahoo(symbol: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Daily history (about two years) and a short 5-minute sample, if both download."""
    try:
        import yfinance as yf
    except Exception:
        return None, None
    daily = _download(yf, symbol, period="2y", interval="1d")
    intraday = _download(yf, symbol, period="5d", interval="5m")
    return _normalize_daily(daily), _normalize_intraday(intraday)


def _download(yf, symbol: str, period: str, interval: str):
    kwargs = {
        "period": period,
        "interval": interval,
        "auto_adjust": True,
        "progress": False,
        "threads": False,
    }
    try:
        return yf.download(symbol, timeout=12, **kwargs)
    except TypeError:
        try:
            return yf.download(symbol, **kwargs)
        except Exception:
            return None
    except Exception:
        return None


def _flatten(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(column[0]).lower().strip() for column in out.columns]
    else:
        out.columns = [str(column).lower().strip() for column in out.columns]
    return out.rename(columns={"adj close": "close"})


def _strip_tz(frame: pd.DataFrame, zone: str = "UTC") -> pd.DataFrame:
    """Drop timezone information after converting to ``zone``.

    Daily bars stay on the UTC date. Intraday bars are converted to
    America/New_York so the session clock reads 09:30-16:00.
    """
    if getattr(frame.index, "tz", None) is not None:
        frame = frame.copy()
        frame.index = frame.index.tz_convert(zone).tz_localize(None)
    return frame


def _normalize_daily(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    out = _require_ohlcv(frame, minimum=60)
    if out is None:
        return None
    return out.sort_index()


def _normalize_intraday(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    out = _require_ohlcv(frame, minimum=30, zone="America/New_York")
    if out is None:
        return None
    out = out.sort_index()
    out["trade"] = out["close"]
    return out[["close", "volume", "trade"]]


def _require_ohlcv(frame: pd.DataFrame | None, minimum: int, zone: str = "UTC") -> pd.DataFrame | None:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    out = _strip_tz(_flatten(frame), zone=zone)
    needed = ["open", "high", "low", "close"]
    if any(column not in out.columns for column in needed):
        return None
    if "volume" not in out.columns:
        out["volume"] = np_nan(len(out))
    keep = out[needed + ["volume"]].apply(pd.to_numeric, errors="coerce")
    keep = keep.dropna(subset=["close"])
    keep = keep[keep["close"] > 0.0]
    keep = keep[(keep["high"] >= keep["low"]) & (keep["low"] > 0.0)]
    if len(keep) < minimum:
        return None
    keep.index.name = "date"
    return keep


def np_nan(length: int):
    import numpy as np

    return np.full(length, np.nan)
