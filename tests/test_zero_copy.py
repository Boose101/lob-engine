"""Results share one block of memory with everything made from them."""

import gc
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

import lob_engine
from lob_engine import _core


def make_results(tape):
    return {
        "features": lob_engine.extract_features(tape),
        "backtest": lob_engine.run_backtest(tape, strategy="fixed_spread_mm"),
        "replay": lob_engine.replay_tape(tape),
    }


def address(array):
    return array.__array_interface__["data"][0]


def arrow_address(chunked):
    assert chunked.num_chunks == 1
    chunk = chunked.chunk(0)
    if pa.types.is_fixed_size_list(chunk.type):
        chunk = chunk.values
    assert chunk.offset == 0
    return chunk.buffers()[1].address


def polars_address(series):
    # Exporting a series to Arrow does not copy numbers.
    return arrow_address(pa.chunked_array([series.to_arrow()]))


@pytest.mark.parametrize("kind", ["features", "backtest", "replay"])
def test_views_share_memory_and_outlive_the_result(tape, kind):
    res = make_results(tape)[kind]
    assert len(res) > 100
    arrays = res.as_numpy()
    table = pa.table(res)
    struct = pl.from_arrow(res)  # Polars makes a struct series of any non-pyarrow table.
    frame = struct.struct.unnest()
    assert list(arrays) == table.column_names == frame.columns

    for name, array in arrays.items():
        assert array.flags.c_contiguous
        assert array.flags.writeable is False
        assert array.flags.owndata is False
        assert array.base is not None
        assert address(array) == arrow_address(table[name]), name
        assert address(array) == polars_address(frame[name]), name
        with pytest.raises(ValueError):
            array[0] = 0
        with pytest.raises(ValueError):
            array.setflags(write=True)

    # Exporting does not use the result up.
    again = res.as_numpy()
    assert all(address(again[name]) == address(arrays[name]) for name in arrays)
    assert pa.table(res).equals(table)
    assert pa.record_batch(res).num_rows == len(res)
    assert res.to_pyarrow().equals(table)
    assert res.to_polars().equals(frame)

    # Use after free: overwrite whatever memory would have been released.
    copies = {name: array.copy() for name, array in arrays.items()}
    rows = len(res)
    del res, again, array
    gc.collect()
    junk = [np.full(rows, 0x5A5A5A5A5A5A5A5A) for _ in range(50)]
    for name, copy in copies.items():
        np.testing.assert_array_equal(arrays[name], copy)
        values = table[name].combine_chunks()
        if name == "ofi":
            values = values.values
        else:
            polars_values = frame[name].drop_nulls().to_numpy()
            mask = ~np.asarray(frame[name].is_null())
            np.testing.assert_array_equal(polars_values, copy[mask])
        raw = np.frombuffer(values.buffers()[1], dtype=copy.dtype)
        np.testing.assert_array_equal(raw, copy.ravel())
    del junk

    # Each view stands on its own.
    first, *others = arrays
    last = arrays.pop(first)
    for name in others:
        del arrays[name]
    del table, frame, struct
    gc.collect()
    np.testing.assert_array_equal(last, copies[first])


def test_list_column_is_two_dimensional(tape):
    res = lob_engine.extract_features(tape, depth=7)
    ofi = res.as_numpy()["ofi"]
    assert ofi.shape == (len(res), 7)
    assert ofi.dtype == np.float64
    # The book starts one-sided: null in Arrow, NaN in NumPy.
    column = res.to_pyarrow()["ofi"]
    assert column[0].as_py() is None and np.isnan(ofi[0]).all()
    assert column[-1].as_py() == ofi[-1].tolist()


def test_views_of_empty_results(tape):
    res = lob_engine.run_backtest(tape)
    arrays = res.as_numpy()
    assert all(array.shape == (0,) for array in arrays.values())
    assert pa.table(res).num_rows == res.to_polars().height == 0


def test_metadata(tape):
    metadata = lob_engine.extract_features(tape).to_pyarrow().schema.metadata
    assert metadata[b"tick_size"] == b"0.01"
    assert metadata[b"tick_size_nanos"] == b"10000000"


def median_us(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        out = function()
        times.append(time.perf_counter_ns() - start)
        del out
    return sorted(times)[repeats // 2] / 1e3


@pytest.mark.parametrize(("rows", "limit_us"), [(1_000_000, 1_000), (0, 50)])
def test_export_overhead(rows, limit_us):
    """Handing over a finished table must not depend on its size."""
    res = _core._bench_make_result(rows)
    assert len(res) == rows
    exports = {
        "as_numpy": res.as_numpy,
        "pa.table": lambda: pa.table(res),
        "pl.from_arrow": lambda: pl.from_arrow(res),
        "to_polars": res.to_polars,
    }
    timings = {name: median_us(export, 200) for name, export in exports.items()}
    report = ", ".join(f"{name} {us:.1f} us" for name, us in timings.items())
    print(f"\nexport of {rows} rows, median of 200: {report}")
    assert max(timings.values()) < limit_us, report
