import numpy as np

from qmsdt.microstructure.impact import kyle_lambda
from qmsdt.microstructure.orderbook import simulate_order_book
from qmsdt.microstructure.spreads import roll_spread


def test_book_quotes_stay_ordered_and_depth_is_positive():
    book = simulate_order_book(n_events=600, s0=100.0, step_vol=0.01, spread=0.08, seed=1)
    assert np.all(book.ask > book.bid)
    assert np.all(book.depth_bid >= 0.0)
    assert np.all(book.depth_ask >= 0.0)
    assert np.all(np.isfinite(book.mid))


def test_book_recovers_planted_lambda_when_noise_is_small():
    lam = 0.01
    book = simulate_order_book(
        n_events=4_000,
        s0=50.0,
        step_vol=0.0,
        spread=0.20,
        kyle_lambda=lam,
        trade_probability=1.0,
        mean_trade=2.0,
        mean_depth=1e9,
        seed=12,
    )
    estimate = kyle_lambda(np.diff(book.mid), book.signed_volume[1:])
    assert abs(estimate.lam - lam) / lam < 0.15


def test_roll_on_book_prints_sees_the_quote():
    book = simulate_order_book(
        n_events=8_000,
        s0=100.0,
        step_vol=0.0,
        spread=0.40,
        kyle_lambda=0.0,
        trade_probability=1.0,
        mean_trade=1.0,
        mean_depth=1e9,
        seed=13,
    )
    prints = book.trade_price[np.isfinite(book.trade_price)]
    estimate = roll_spread(prints)
    assert abs(estimate.spread - 0.40) / 0.40 < 0.15
