"""The engine against the naive implementations in reference.py."""

import dataclasses

import numpy as np
import pytest

import lob_engine
import reference as ref
from conftest import random_records

FLOATS = ["midprice", "microprice", "imbalance_l1", "imbalance_lk"]
FILL_MODELS = ["exact_l3_fifo", "conservative", "pro_rata"]


def assert_features_match(path, depth, interval=0):
    result = lob_engine.extract_features(path, depth=depth, sample_interval_ns=interval)
    expected = ref.features(ref.read_tape(path), depth, interval)
    assert len(result) == len(expected)
    table, arrays = result.to_pyarrow(), result.as_numpy()
    nan_row = [np.nan] * depth
    for name in table.column_names:
        want = [row[name] for row in expected]
        # Arrow knows which values are missing...
        assert [v is None for v in table[name].to_pylist()] == [v is None for v in want]
        # ... and NumPy sees the documented placeholders.
        if name == "ofi":
            want = np.array([nan_row if v is None else v for v in want], dtype=float)
            want = want.reshape(-1, depth)
        elif name in FLOATS:
            want = np.array([np.nan if v is None else v for v in want], dtype=float)
        else:
            want = [lob_engine.PRICE_INVALID if v is None else v for v in want]
            assert arrays[name].tolist() == want, name
            continue
        np.testing.assert_allclose(
            arrays[name], want, rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=name
        )
    return expected


@pytest.mark.parametrize("depth", [1, 5])
def test_features_on_erratic_books(tmp_path, depth):
    sides = set()
    for seed in range(4):
        path = ref.write_tape(tmp_path / f"{seed}.lob", random_records(seed, 1_500))
        rows = assert_features_match(path, depth)
        sides |= {(row["bid_px"] is None, row["ask_px"] is None) for row in rows}
    assert len(sides) == 4, "the tape should produce empty and one-sided books"


@pytest.mark.parametrize("interval", [1, 700, 50_000])
def test_features_on_a_time_grid(tmp_path, interval):
    path = ref.write_tape(tmp_path / "t.lob", random_records(11, 300))
    assert_features_match(path, 3, interval)


def test_features_on_a_synthetic_tape(tmp_path):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(path, seed=3, count=3_000, target_resting=150)
    assert_features_match(path, 5)


def test_features_of_an_empty_tape(tmp_path):
    path = ref.write_tape(tmp_path / "t.lob", [])
    assert assert_features_match(path, 2) == []


def test_replay_matches(tmp_path):
    records = random_records(5, 3_000)
    path = ref.write_tape(tmp_path / "t.lob", records)
    result = lob_engine.replay_tape(path)
    book, trades, refused = ref.Book(), [], 0
    for r in records:
        accepted, _, _, new = book.apply(r)
        refused += not accepted
        trades += [(r.ts, m, r.order_id, p, q, 1 - s) for m, s, p, q in new]
    columns = result.as_numpy()
    assert list(zip(*(c.tolist() for c in columns.values()))) == trades
    assert result.fill_count == len(trades) == len(result) > 100
    assert result.rejected_commands == refused > 10
    assert result.resting_orders == len(book.orders)
    assert result.best_bid == book.best(ref.BID)
    assert result.best_ask == book.best(ref.ASK)


def assert_backtest_matches(path, feed, order, fill_model, **params):
    result = lob_engine.run_backtest(
        path,
        strategy="fixed_spread_mm",
        strategy_params=params,
        feed_latency_ns=feed,
        order_latency_ns=order,
        fill_model=fill_model,
    )
    maker = ref.MarketMaker(**params)
    want = ref.Backtest(ref.read_tape(path), maker, feed, order, fill_model).run()
    table = result.to_pyarrow()
    rows = list(zip(*(column.to_pylist() for column in table.columns)))
    for row, (got, expected) in enumerate(zip(rows, want.log)):
        assert got == expected, f"row {row}"
    assert len(rows) == len(want.log)
    assert result.final_position == want.position
    assert result.final_cash_ticks == want.cash
    assert result.final_pnl_ticks == want.twice_pnl / 2
    assert result.max_drawdown_ticks == want.drawdown / 2
    fills = [row for row in want.log if row[2] == ref.FILL]
    assert result.fill_count == len(fills)
    assert result.reject_count == sum(row[2] == ref.REJECTED for row in want.log)
    return want


@pytest.mark.parametrize("fill_model", FILL_MODELS)
@pytest.mark.parametrize("latency", [(0, 0), (0, 700), (900, 0), (1_300, 2_100)])
def test_backtest_on_erratic_books(tmp_path, latency, fill_model):
    makers = takers = 0
    for seed in range(4):
        path = ref.write_tape(tmp_path / f"{seed}.lob", random_records(seed, 1_200))
        for post_only in (True, False):
            want = assert_backtest_matches(
                path, *latency, fill_model, half_spread_ticks=seed % 2, post_only=post_only
            )
            makers += sum(row[7] == ref.MAKER for row in want.log)
            takers += sum(row[7] == ref.TAKER for row in want.log)
    assert makers > 50 and takers > 5


@pytest.mark.parametrize("fill_model", FILL_MODELS)
def test_backtest_with_trades_reported_apart(tmp_path, fill_model):
    fills = 0
    for seed in range(4):
        records = random_records(seed, 1_500, traded_apart=True)
        path = ref.write_tape(tmp_path / f"{seed}.lob", records)
        want = assert_backtest_matches(path, 100, 200, fill_model, qty=5)
        fills += sum(row[2] == ref.FILL for row in want.log)
    assert fills > 100


@pytest.mark.parametrize("fill_model", FILL_MODELS)
def test_replacements_are_single_changes(tmp_path, fill_model):
    """Orders that move are reported as a cancel and an add that belong together."""
    fills = 0
    for seed in range(4):
        records = random_records(seed, 1_500, traded_apart=True, replacements=True)
        assert sum(r.aux == ref.REPLACED and r.kind == ref.CANCEL for r in records) > 50
        path = ref.write_tape(tmp_path / f"{seed}.lob", records, ref.VENUE_DELTAS)
        assert_features_match(path, 3)
        want = assert_backtest_matches(path, 100, 200, fill_model, qty=5)
        fills += sum(row[2] == ref.FILL for row in want.log)
    assert fills > 100


def test_backtest_on_a_synthetic_tape(tmp_path):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(
        path, seed=21, count=5_000, target_resting=100, spread_ticks=4
    )
    want = assert_backtest_matches(path, 500, 1_500, "exact_l3_fifo", max_position=40)
    assert any(row[2] == ref.FILL for row in want.log)


def quoting_tape(tmp_path, *more):
    """Bid 99 and ask 102; a maker at one tick quotes 99 and 102 at t=20."""
    records = [
        ref.add(10, 1, ref.BID, 99, 10),
        ref.add(20, 2, ref.ASK, 102, 10),
        ref.add(30, 3, ref.BID, 99, 5),
        *more[:1],
        ref.add(45, 4, ref.BID, 99, 20),  # Behind us, so that sells find buyers.
        *more[1:],
    ]
    return ref.write_tape(tmp_path / "t.lob", records)


@pytest.mark.parametrize(
    ("change", "ahead"),
    [
        (ref.modify(40, 1, 99, 4), 4),  # Keeps its place.
        (ref.modify(40, 1, 99, 12), 0),  # Goes to the back.
        (ref.cancel(40, 1), 0),
        (ref.cancel(40, 3), 10),  # Was behind us.
    ],
)
def test_queue_position_by_hand(tmp_path, change, ahead):
    """Sells `ahead` + 3 into our bid: exactly 3 must be ours."""
    sell = ref.add(50, 9, ref.ASK, 99, ahead + 3, ref.IOC)
    path = quoting_tape(tmp_path, change, sell)
    want = assert_backtest_matches(path, 0, 0, "exact_l3_fifo", qty=10)
    fills = [row for row in want.log if row[2] == ref.FILL]
    assert [(f[0], f[5], f[6], f[7]) for f in fills] == [(50, 99, 3, ref.MAKER)]


def test_strategy_never_sees_the_future(tmp_path):
    """Cutting the tape must not change anything that happened before the cut."""
    records = random_records(2, 1_500)
    config = dict(
        strategy="fixed_spread_mm",
        strategy_params={"half_spread_ticks": 0, "post_only": False},
        feed_latency_ns=800,
        order_latency_ns=1_200,
    )

    def log(tape_records):
        path = ref.write_tape(tmp_path / f"{len(tape_records)}.lob", tape_records)
        columns = lob_engine.run_backtest(path, **config).as_numpy()
        return list(zip(*(c.tolist() for c in columns.values())))

    full = log(records)
    for cut in (300, 700, 1_100):
        end = records[cut - 1].ts
        before = [row for row in full if row[0] < end]
        partial = [row for row in log(records[:cut]) if row[0] < end]
        assert partial == before and len(before) > 20


def test_latency_delays_information_and_orders(tmp_path):
    """The market jumps while the strategy is still working with old prices."""
    path = ref.write_tape(
        tmp_path / "t.lob",
        [
            ref.add(1_000, 1, ref.BID, 99, 10),
            ref.add(2_000, 2, ref.ASK, 101, 10),
            ref.cancel(2_100, 2),
            ref.add(2_200, 3, ref.ASK, 201, 10),
            ref.add(9_000, 4, ref.BID, 50, 1),
        ],
    )
    want = assert_backtest_matches(path, 500, 300, "exact_l3_fifo", post_only=False)
    first = [row for row in want.log if row[2] == ref.ACCEPTED][:2]
    # Decided at 2500 from the book of 2000, although 101 was gone by then.
    assert [(r[0], r[1], r[5]) for r in first] == [(2_800, 2_500, 99), (2_800, 2_500, 101)]
    # From the book of 2200, seen at 2700.
    later = [row for row in want.log if row[2] == ref.ACCEPTED][2:]
    assert [(r[0], r[1], r[5]) for r in later] == [(3_000, 2_700, 149), (3_000, 2_700, 151)]


def test_noop_strategy_does_nothing(tape):
    result = lob_engine.run_backtest(tape)
    assert result.event_count == 20_000
    assert len(result) == result.order_count == result.fill_count == 0
    assert result.final_pnl_ticks == result.max_drawdown_ticks == 0.0


def test_reference_defaults_match():
    fields = {f.name: f.default for f in dataclasses.fields(ref.MarketMaker)}
    assert fields["half_spread_ticks"] == 1 and fields["post_only"] is True
