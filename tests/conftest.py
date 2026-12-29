"""Shared fixtures."""

import random

import pytest

import lob_engine
import reference as ref


@pytest.fixture(scope="session")
def tape(tmp_path_factory):
    """A synthetic tape of 20,000 events."""
    path = tmp_path_factory.mktemp("tape") / "synthetic.lob"
    lob_engine.generate_synthetic_tape(path, seed=7, count=20_000, spread_ticks=6)
    return path


def random_records(seed, count, traded_apart=False, replacements=False):
    """Order flow in a narrow price range: books that cross, lock and run empty.

    Includes refused commands and events without effect. With `traded_apart`,
    nothing crosses, and executions come as a trade mark followed by the change
    of the resting order, as in converted exchange data. `replacements` adds orders
    that are replaced by others on the same side.
    """
    rng = random.Random(seed)
    book, records, ts = ref.Book(), [], 0
    for order_id in range(1, count + 1):
        ts += rng.choice([0, 1, 50, 400, 1_000])
        side = rng.randrange(2)
        live = rng.choice(list(book.orders) or [999_999])
        order = book.orders.get(live)
        roll = rng.random()
        new = []
        if traded_apart and roll < 0.3 and order:
            best = book.best(order.side)
            maker_id = book.queues[order.side, best][0]
            maker = book.orders[maker_id]
            qty = rng.randint(1, maker.qty)
            price = best + rng.choice([0, 0, 0, 1])
            new.append(ref.trade_mark(ts, maker_id, maker.side, price, qty))
            if qty == maker.qty:
                new.append(ref.cancel(ts, maker_id))
            else:
                new.append(ref.modify(ts, maker_id, best, maker.qty - qty))
        elif roll < 0.6 or not order:
            if traded_apart:
                price = rng.randint(995, 999) if side == ref.BID else rng.randint(1001, 1005)
                tif = ref.GTC
            else:
                price = rng.randint(996, 1002) + 2 * side
                tif = rng.choice([ref.GTC] * 5 + [ref.IOC, ref.IOC, ref.FOK, ref.POST_ONLY])
            new.append(ref.add(ts, order_id, side, price, rng.randint(1, 30), tif))
        elif roll < 0.8:
            new.append(ref.cancel(ts, rng.choice([live] * 9 + [999_999])))
        elif replacements and order and roll < 0.95:
            price = rng.randint(995, 999) + 6 * order.side
            qty = rng.randint(1, 30)
            new += ref.replace(ts, live, order_id, order.side, price, qty)
        elif roll < 0.9 or traded_apart:
            new.append(ref.modify(ts, live, order.price, rng.randint(1, order.qty)))
        else:
            price = order.price + rng.choice([-2, -1, 0, 1, 2])
            new.append(ref.modify(ts, live, price, rng.randint(1, 30)))
        for record in new:
            if record.aux == ref.REPLACED and record.kind == ref.CANCEL:
                book.apply(new[-1]._replace(kind=ref.REPLACE, old=record.order_id))
                break
            if record.kind != ref.TRADE_MARK:
                book.apply(record)
        records += new
    return records
