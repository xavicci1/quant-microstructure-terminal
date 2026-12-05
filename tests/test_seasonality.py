import numpy as np
import pandas as pd

from qmsdt.microstructure.seasonality import intraday_seasonality


def test_u_shape_is_recovered():
    days = pd.bdate_range("2024-01-02", periods=40)
    minutes = np.arange(9 * 60 + 30, 16 * 60, 5)
    stamps = []
    volume = []
    moves = []
    for day in days:
        for minute in minutes:
            stamps.append(day + pd.Timedelta(minutes=int(minute)))
            # High at the open and the close, flat at midday.
            tau = (minute - minutes[0]) / (minutes[-1] - minutes[0])
            factor = 0.4 + 2.2 * (tau - 0.5) ** 2
            volume.append(factor)
            moves.append(factor)
    profile = intraday_seasonality(pd.DatetimeIndex(stamps), np.array(volume), np.array(moves))
    assert profile.open_close_vs_midday > 1.5
