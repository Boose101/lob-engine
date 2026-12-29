"""Arguments, errors, ITCH conversion and threading."""

import os
import struct
import threading
import time

import pytest

import lob_engine
import reference as ref


def test_price_invalid():
    assert lob_engine.PRICE_INVALID == ref.PRICE_INVALID == -(2**63)


def test_exception_hierarchy():
    for error in (
        lob_engine.FeedParseError,
        lob_engine.TapeFormatError,
        lob_engine.SimulationError,
    ):
        assert issubclass(error, lob_engine.LobEngineError)
    assert lob_engine.LobEngineError.__bases__ == (Exception,)


def test_paths_can_be_strings(tape, tmp_path):
    assert lob_engine.replay_tape(str(tape)).event_count == 20_000
    lob_engine.generate_synthetic_tape(str(tmp_path / "t.lob"), seed=1, count=3)
    with pytest.raises(TypeError):
        lob_engine.replay_tape(42)


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        (lob_engine.extract_features, {"depth": 0}),
        (lob_engine.extract_features, {"depth": -1}),
        (lob_engine.extract_features, {"depth": 257}),
        (lob_engine.extract_features, {"depth": 10**50}),
        (lob_engine.extract_features, {"sample_interval_ns": -1}),
        (lob_engine.extract_features, {"base_price": 2**63}),
        (lob_engine.extract_features, {"base_price": lob_engine.PRICE_INVALID}),
        (lob_engine.replay_tape, {"capacity": 0}),
        (lob_engine.replay_tape, {"capacity": 2**40}),
        (lob_engine.run_backtest, {"fill_model": "optimistic"}),
        (lob_engine.run_backtest, {"strategy": "momentum"}),
        (lob_engine.run_backtest, {"strategy_params": {"qty": 1}}),
        (lob_engine.run_backtest, {"feed_latency_ns": -1}),
        (lob_engine.run_backtest, {"order_latency_ns": 2**64}),
        (lob_engine.run_backtest, {"seed": -1}),
    ],
)
def test_invalid_arguments(tape, function, arguments):
    with pytest.raises(ValueError):
        function(tape, **arguments)


@pytest.mark.parametrize(
    "params",
    [
        {"qty": 0},
        {"qty": -5},
        {"qty": 2**63},
        {"half_spread_ticks": -1},
        {"max_position": -1},
        {"spread": 1},
        {1: 1},
    ],
)
def test_invalid_strategy_params(tape, params):
    with pytest.raises(ValueError):
        lob_engine.run_backtest(tape, strategy="fixed_spread_mm", strategy_params=params)


def test_wrongly_typed_arguments(tape):
    with pytest.raises(TypeError):
        lob_engine.extract_features(tape, depth=1.5)
    with pytest.raises(TypeError):
        lob_engine.run_backtest(
            tape, strategy="fixed_spread_mm", strategy_params={"qty": "ten"}
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {"count": -1},
        {"spread_ticks": 0},
        {"target_resting": 0},
        {"base_price": 0},
        {"p_add": 1.5},
        {"p_add": float("nan")},
        {"p_add": 0, "p_cancel": 0, "p_modify": 0, "p_cross": 0},
    ],
)
def test_invalid_synthetic_config(tmp_path, arguments):
    path = tmp_path / "t.lob"
    path.write_bytes(b"precious")
    with pytest.raises(ValueError):
        lob_engine.generate_synthetic_tape(path, **({"seed": 1, "count": 10} | arguments))
    assert path.read_bytes() == b"precious"
    assert list(tmp_path.iterdir()) == [path]


def test_synthetic_tapes_are_reproducible(tmp_path):
    paths = [tmp_path / name for name in "abc"]
    for path, seed in zip(paths, [1, 1, 2]):
        lob_engine.generate_synthetic_tape(path, seed=seed, count=500)
    a, b, c = (path.read_bytes() for path in paths)
    assert a == b != c


def test_io_errors(tape, tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        lob_engine.replay_tape(missing)
    with pytest.raises(FileNotFoundError):
        lob_engine.convert_itch_to_tape(missing, tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        lob_engine.generate_synthetic_tape(missing / "t.lob", seed=1, count=1)
    with pytest.raises(OSError):
        lob_engine.generate_synthetic_tape(tmp_path, seed=1, count=1)


def test_malformed_tapes(tmp_path):
    path = tmp_path / "bad.lob"
    functions = [
        lob_engine.replay_tape,
        lob_engine.extract_features,
        lob_engine.run_backtest,
    ]
    good = ref.write_tape(path, [ref.add(1, 1, ref.BID, 5, 5)]).read_bytes()
    invalid_kind = ref.pack(ref.Record(1, kind=9))
    for data in [b"", good[:63], b"X" + good[1:], good[:-1], good[:64] + invalid_kind]:
        path.write_bytes(data)
        for function in functions:
            with pytest.raises(lob_engine.TapeFormatError):
                function(path)


def test_version_1_tapes_are_refused(tmp_path):
    """They do not say whether to match, so they must not be guessed at."""
    records = [ref.add(1, 1, ref.BID, 5, 5)]
    path = ref.write_tape(tmp_path / "old.lob", records, version=1)
    for function in (
        lob_engine.replay_tape,
        lob_engine.extract_features,
        lob_engine.run_backtest,
    ):
        with pytest.raises(lob_engine.TapeFormatError, match="version 1.*convert it again"):
            function(path)


def test_flow_decides_between_matching_and_recording(tmp_path):
    records = [ref.add(1, 1, ref.ASK, 100, 5), ref.add(2, 2, ref.BID, 101, 8)]
    for flags, flow, fills, resting in (
        (0, "orders", 1, 1),
        (ref.VENUE_DELTAS, "venue_deltas", 0, 2),
    ):
        path = ref.write_tape(tmp_path / f"{flow}.lob", records, flags)
        replay = lob_engine.replay_tape(path)
        assert (replay.flow, replay.fill_count, replay.resting_orders) == (flow, fills, resting)
        assert lob_engine.extract_features(path).flow == flow
        assert lob_engine.run_backtest(path).flow == flow


def test_incomplete_replacement(tmp_path):
    records = [ref.add(1, 1, ref.BID, 5, 5), *ref.replace(2, 1, 2, ref.BID, 6, 5)]
    path = ref.write_tape(tmp_path / "t.lob", records, ref.VENUE_DELTAS)
    assert len(lob_engine.extract_features(path)) == 2
    ref.write_tape(path, records[:-1], ref.VENUE_DELTAS)
    with pytest.raises(lob_engine.TapeFormatError, match="record 1.*replacement"):
        lob_engine.replay_tape(path)


def readers(tmp_path):
    """The ways to pass an input file."""
    return [
        lob_engine.replay_tape,
        lob_engine.extract_features,
        lob_engine.run_backtest,
        lambda path: lob_engine.convert_itch_to_tape(path, tmp_path / "out.lob"),
    ]


def test_only_regular_files_are_read(tmp_path):
    """The others may block, or never end."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for read in readers(tmp_path):
        with pytest.raises(IsADirectoryError):
            read(tmp_path)
        for path in (pipe, "/dev/zero"):
            with pytest.raises(OSError, match="not a regular file"):
                read(path)
    assert list(tmp_path.iterdir()) == [pipe]


def test_huge_files(tmp_path):
    """Sparse files, larger than any memory."""
    itch, not_a_tape, tape = (tmp_path / name for name in ("itch", "not_a_tape", "tape"))
    size = 2**43
    not_a_tape.write_bytes(b"x" * 64)
    count = (size - 64) // 48
    size = 64 + 48 * count
    tape.write_bytes(ref.HEADER.pack(b"LOBTAPE\0", 2, 0, 48, count, 0, bytes(8), 0))
    for path in (itch, not_a_tape, tape):
        try:
            with open(path, "ab") as file:
                file.truncate(size)
        except OSError:
            pytest.skip("the file system does not support files of this size")
    with pytest.raises(lob_engine.TapeFormatError, match="magic"):
        lob_engine.replay_tape(not_a_tape)
    with open("/proc/sys/vm/overcommit_memory") as file:
        if file.read().strip() == "1":
            pytest.skip("the kernel hands out memory it does not have")
    with pytest.raises(MemoryError):
        lob_engine.replay_tape(tape)
    with pytest.raises(MemoryError):
        lob_engine.convert_itch_to_tape(itch, tmp_path / "out.lob")


def test_simulation_errors(tmp_path):
    late = ref.write_tape(tmp_path / "late.lob", [ref.add(2**63, 1, ref.BID, 5, 5)])
    with pytest.raises(lob_engine.SimulationError, match="63 bits"):
        lob_engine.replay_tape(late)
    gap = [ref.add(0, 1, ref.BID, 5, 5), ref.add(2**40, 2, ref.BID, 5, 5)]
    with pytest.raises(lob_engine.SimulationError, match="rows"):
        lob_engine.extract_features(
            ref.write_tape(tmp_path / "gap.lob", gap), sample_interval_ns=1
        )


def test_extreme_values_do_not_crash(tmp_path):
    top = 2**63 - 1
    records = [
        ref.add(0, 1, ref.BID, -top, 2**64 - 1),
        ref.add(1, 2, ref.ASK, top, 2**64 - 1),
        ref.add(2, 3, ref.BID, -top, 1),  # Would overflow its level.
        ref.add(top, 4, ref.BID, 0, 1),
    ]
    path = ref.write_tape(tmp_path / "t.lob", records)
    assert lob_engine.replay_tape(path).rejected_commands == 1
    assert len(lob_engine.extract_features(path)) == 3
    result = lob_engine.run_backtest(
        path,
        strategy="fixed_spread_mm",
        strategy_params={"qty": top, "max_position": top, "half_spread_ticks": top},
        order_latency_ns=2**64 - 1,
    )
    assert result.event_count == 4


# --- ITCH conversion ---------------------------------------------------------


def itch(ts, msg_type, layout, *fields, locate=7):
    head = struct.pack(">cHH", msg_type, locate, 0) + ts.to_bytes(6, "big")
    payload = head + struct.pack(">" + layout, *fields)
    return struct.pack(">H", len(payload)) + payload


def session():
    directory = b"ACME    ".ljust(28, b" ")
    return b"".join(
        [
            itch(1, b"S", "c", b"O"),
            itch(2, b"R", "28s", directory),
            itch(3, b"A", "QcI8sI", 1, b"B", 30, b"ACME    ", 9_900),
            itch(4, b"A", "QcI8sI", 2, b"S", 40, b"ACME    ", 10_200),
            itch(5, b"A", "QcI8sI", 9, b"S", 40, b"OTHER   ", 10_100, locate=8),
            itch(6, b"F", "QcI8sI4s", 3, b"B", 25, b"ACME    ", 9_900, b"MPID"),
            itch(7, b"X", "QI", 1, 10),
            itch(8, b"E", "QIQ", 1, 20, 500),
            itch(9, b"E", "QIQ", 3, 15, 501),
            itch(10, b"U", "QQII", 2, 4, 35, 10_300),
            itch(11, b"C", "QIQcI", 4, 5, 502, b"Y", 10_250),
            itch(12, b"D", "Q", 3),
            itch(13, b"D", "Q", 77),
        ]
    )


def test_convert_and_backtest_itch(tmp_path):
    source, path = tmp_path / "day.itch", tmp_path / "day.lob"
    source.write_bytes(session())
    stats = lob_engine.convert_itch_to_tape(source, path, symbol="ACME", tick_divisor=50)
    assert (stats.messages, stats.filtered, stats.unknown_order_ref) == (13, 1, 1)
    assert (stats.directory_matches, stats.trade_marks) == (1, 3)

    features = lob_engine.extract_features(path, depth=1)
    assert features.to_pyarrow().schema.metadata[b"symbol"] == b"ACME"
    assert features.to_pyarrow().schema.metadata[b"tick_size"] == b"0.005"
    # A bid of 198 and an ask of 204, then 206 after the replacement.
    assert features.as_numpy()["ask_px"].max() == 206

    trades = lob_engine.replay_tape(path).to_pyarrow()
    assert trades["price"].to_pylist() == [198, 198, 205]
    assert trades["taker_order_id"].null_count == 3

    # Our bid at 198 arrives at t=4 behind order 1. The execution of 20 at t=8
    # uses up order 1, the one of 15 at t=9 reaches us. At t=10 we move our ask to
    # 205, ahead of the replacement at 206, of which 5 are executed at t=11.
    params = {"half_spread_ticks": 3, "qty": 10}
    result = lob_engine.run_backtest(
        path, strategy="fixed_spread_mm", strategy_params=params
    )
    want = ref.Backtest(
        ref.read_tape(path), ref.MarketMaker(**params), 0, 0, "exact_l3_fifo"
    ).run()
    rows = result.to_pyarrow().to_pylist()
    assert [tuple(row.values()) for row in rows] == want.log
    fills = [r for r in rows if r["kind"] == lob_engine.EventKind.FILL]
    trades = [(f["timestamp_ns"], f["price"], f["qty"]) for f in fills]
    assert trades == [(9, 198, 10), (11, 205, 5)]
    assert {f["liquidity"] for f in fills} == {lob_engine.Liquidity.MAKER}
    assert fills[0]["side"] == lob_engine.Side.BID


def test_convert_without_a_symbol(tmp_path):
    source, path = tmp_path / "day.itch", tmp_path / "day.lob"
    expected = tmp_path / "expected.lob"
    messages = session()
    start = messages.index(b"OTHER") - 26  # Its length prefix.
    source.write_bytes(messages[:start] + messages[start + 38 :])
    lob_engine.convert_itch_to_tape(source, expected, symbol="ACME")
    stats = lob_engine.convert_itch_to_tape(source, path)
    assert (stats.messages, stats.filtered) == (12, 0)
    assert path.read_bytes() == expected.read_bytes()

    # With the order of the other security it is ambiguous.
    source.write_bytes(messages)
    path.unlink()
    with pytest.raises(lob_engine.FeedParseError, match="ACME.* and OTHER.*symbol"):
        lob_engine.convert_itch_to_tape(source, path)
    assert sorted(tmp_path.iterdir()) == [source, expected]
    with pytest.raises(lob_engine.FeedParseError, match="ACNE"):
        lob_engine.convert_itch_to_tape(source, path, symbol="ACNE")
    assert sorted(tmp_path.iterdir()) == [source, expected]


def test_conflicting_tickers(tmp_path):
    """Two tickers under one locate code must not end up in one book."""
    source, path = tmp_path / "day.itch", tmp_path / "day.lob"

    def listed(ticker):
        return itch(1, b"R", "28s", ticker.ljust(28, b" "), locate=42)

    def order(order_id, ticker):
        fields = (order_id, b"B", 5, ticker.ljust(8, b" "), 100)
        return itch(2, b"A", "QcI8sI", *fields, locate=42)

    aapl, msft = b"AAPL", b"MSFT"
    for messages in (
        [listed(aapl), order(1, msft)],
        [order(1, aapl), order(2, msft)],
        [order(1, aapl), listed(msft)],
    ):
        source.write_bytes(b"".join(messages))
        with pytest.raises(lob_engine.FeedParseError, match="AAPL.* and MSFT"):
            lob_engine.convert_itch_to_tape(source, path)
    for messages in (
        [listed(aapl), order(1, msft)],
        [listed(aapl), order(1, aapl), listed(msft)],
    ):
        source.write_bytes(b"".join(messages))
        with pytest.raises(lob_engine.FeedParseError, match="code of AAPL .*MSFT"):
            lob_engine.convert_itch_to_tape(source, path, symbol="AAPL")
    assert list(tmp_path.iterdir()) == [source]


def test_crossed_session(tmp_path):
    """A bid rests above an ask until the ask is deleted: nobody traded."""
    source, path = tmp_path / "day.itch", tmp_path / "day.lob"
    source.write_bytes(
        b"".join(
            [
                itch(10, b"A", "QcI8sI", 1, b"S", 5, b"ACME    ", 100),
                itch(20, b"A", "QcI8sI", 2, b"B", 8, b"ACME    ", 101),
                itch(30, b"A", "QcI8sI", 3, b"S", 5, b"ACME    ", 105),
                itch(40, b"D", "Q", 1),
            ]
        )
    )
    lob_engine.convert_itch_to_tape(source, path)
    replay = lob_engine.replay_tape(path)
    assert (replay.fill_count, replay.rejected_commands) == (0, 0)
    assert (replay.best_bid, replay.best_ask, replay.resting_orders) == (101, 105, 2)
    features = lob_engine.extract_features(path)
    assert features.rejected_commands == 0
    assert features.to_pyarrow()["spread_ticks"].to_pylist() == [None, -1, -1, 4]
    for latency in (0, 5):
        result = lob_engine.run_backtest(path, feed_latency_ns=latency)
        assert (result.rejected_commands, result.fill_count) == (0, 0)


def test_convert_errors(tmp_path):
    source, path = tmp_path / "day.itch", tmp_path / "day.lob"
    source.write_bytes(session()[:-3])
    path.write_bytes(b"precious")
    for symbol, message in ((None, "at byte"), ("ACME", "at byte .* ends inside a message")):
        with pytest.raises(lob_engine.FeedParseError, match=message):
            lob_engine.convert_itch_to_tape(source, path, symbol=symbol)
        assert path.read_bytes() == b"precious"
        assert sorted(tmp_path.iterdir()) == [source, path]
    for arguments in ({"tick_divisor": 0}, {"tick_divisor": 2**32}, {"symbol": "TOO LONG"}):
        with pytest.raises(ValueError):
            lob_engine.convert_itch_to_tape(source, path, **arguments)


def test_reject_codes(tmp_path):
    """One rejected quote: its price locks the bid when it arrives."""
    records = [
        ref.add(10, 1, ref.BID, 99, 10),
        ref.add(20, 2, ref.ASK, 103, 10),
        ref.add(25, 3, ref.BID, 102, 10),
        ref.add(90, 4, ref.BID, 50, 10),
    ]
    path = ref.write_tape(tmp_path / "t.lob", records)
    result = lob_engine.run_backtest(path, strategy="fixed_spread_mm", order_latency_ns=10)
    rows = result.to_pyarrow().to_pylist()
    rejected = [r for r in rows if r["kind"] == lob_engine.EventKind.REJECTED]
    assert rejected[0]["reject_reason"] == lob_engine.RejectReason.POST_ONLY_WOULD_CROSS
    assert (rejected[0]["timestamp_ns"], rejected[0]["price"]) == (30, 102)
    assert result.reject_count == len(rejected)


# --- Threads -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["replay_tape", "extract_features", "run_backtest"])
def test_gil_is_released(tmp_path, name):
    """A Python thread keeps running while the native code does."""
    path, count = tmp_path / "t.lob", 400_000
    function = getattr(lob_engine, name)
    while True:
        lob_engine.generate_synthetic_tape(path, seed=1, count=count)
        if function(path).elapsed_ns >= 50_000_000:
            break
        count *= 2

    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter_ns())
            time.sleep(0.0005)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        while not ticks:
            time.sleep(0.001)
        start = time.perf_counter_ns()
        function(path)
        end = time.perf_counter_ns()
    finally:
        stop.set()
        thread.join()
    # With the GIL held there could be no tick in the middle of the call at all,
    # so a handful is proof enough even on a busy machine.
    margin = (end - start) // 5
    during = [t for t in ticks if start + margin < t < end - margin]
    print(f"\n{name}: {len(during)} ticks inside {(end - start) / 1e6:.0f} ms")
    assert len(during) >= 5
