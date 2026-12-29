"""Slow, obvious re-implementations to check the engine against.

Nothing here shares code or data structures with the Rust side. The book is a
dict of orders, a queue is a list of order ids, and whoever stands before a
strategy order is remembered as a set of ids instead of a quantity.
"""

import heapq
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

BID, ASK = 0, 1
GTC, IOC, FOK, POST_ONLY = 0, 1, 2, 3
ADD, CANCEL, MODIFY, TRADE_MARK, SYSTEM_EVENT = 0, 1, 2, 3, 4
REPLACE = 100  # Not a kind on tape: a marked cancel and the add after it, as one.
REPLACED = 1  # The mark, in `aux` of a cancel.
VERSION = 2
VENUE_DELTAS = 1
PRICE_INVALID = -(2**63)
STRATEGY_ID_BASE = 2**63

HEADER = struct.Struct("<8sHHIQQ8sQ16x")
RECORD = struct.Struct("<QQqQIBBBBB7x")


class Record(NamedTuple):
    ts: int
    order_id: int = 0
    price: int = 0
    qty: int = 0
    trader: int = 0
    kind: int = ADD
    side: int = BID
    tif: int = GTC
    stp: int = 0
    aux: int = 0
    old: int = 0  # Not on tape: the order that a REPLACE removes.


def add(ts, order_id, side, price, qty, tif=GTC):
    return Record(ts, order_id, price, qty, kind=ADD, side=side, tif=tif)


def cancel(ts, order_id):
    return Record(ts, order_id, kind=CANCEL)


def replace(ts, old, order_id, side, price, qty):
    """The two records of a replacement."""
    return [
        Record(ts, old, kind=CANCEL, aux=REPLACED),
        add(ts, order_id, side, price, qty),
    ]


def modify(ts, order_id, price, qty):
    return Record(ts, order_id, price, qty, kind=MODIFY)


def trade_mark(ts, order_id, side, price, qty):
    return Record(ts, order_id, price, qty, kind=TRADE_MARK, side=side, aux=1)


def pack(record: Record) -> bytes:
    return RECORD.pack(*record[:10])  # Without `old`.


def write_tape(path: Path, records, flags=0, version=VERSION) -> Path:
    fields = (48, len(records), 10**7, bytes(8), 0)
    header = HEADER.pack(b"LOBTAPE\0", version, flags, *fields)
    path.write_bytes(header + b"".join(map(pack, records)))
    return path


def read_tape(path: Path) -> list[Record]:
    """The records, with the two halves of every replacement put together."""
    data = path.read_bytes()
    records: list[Record] = []
    for r in (Record(*fields) for fields in RECORD.iter_unpack(data[HEADER.size :])):
        last = records[-1] if records else None
        if last and last.kind == CANCEL and last.aux & REPLACED:
            assert (r.kind, r.ts) == (ADD, last.ts)
            records[-1] = r._replace(kind=REPLACE, old=last.order_id)
        else:
            records.append(r)
    return records


@dataclass
class Order:
    side: int
    price: int
    qty: int
    tif: int


def marketable(side, limit, price):
    return limit >= price if side == BID else limit <= price


class Book:
    def __init__(self):
        self.orders: dict[int, Order] = {}
        self.queues: dict[tuple[int, int], list[int]] = {}

    def prices(self, side):
        """Prices of one side, best first."""
        found = [p for (s, p), queue in self.queues.items() if s == side and queue]
        return sorted(found, reverse=side == BID)

    def best(self, side):
        return next(iter(self.prices(side)), None)

    def levels(self, side, depth):
        return [
            (p, sum(self.orders[i].qty for i in self.queues[side, p]))
            for p in self.prices(side)[:depth]
        ]

    def _join(self, order_id, order):
        self.orders[order_id] = order
        self.queues.setdefault((order.side, order.price), []).append(order_id)

    def _leave(self, order_id):
        order = self.orders.pop(order_id)
        self.queues[order.side, order.price].remove(order_id)
        return order

    def _match(self, order_id, order):
        """Matches and rests; returns trades as (maker id, side, price, qty)."""
        trades = []
        while order.qty:
            best = self.best(1 - order.side)
            if best is None or not marketable(order.side, order.price, best):
                break
            maker_id = self.queues[1 - order.side, best][0]
            maker = self.orders[maker_id]
            qty = min(order.qty, maker.qty)
            trades.append((maker_id, maker.side, best, qty))
            maker.qty -= qty
            order.qty -= qty
            if not maker.qty:
                self._leave(maker_id)
        if order.qty and order.tif in (GTC, POST_ONLY):
            self._join(order_id, order)
        return trades

    def apply(self, r: Record):
        """Returns (accepted, changed, order that lost its place, trades)."""
        refused = (False, False, None, [])
        if r.order_id == 0:
            return refused
        if r.kind == CANCEL:
            if r.order_id not in self.orders:
                return refused
            self._leave(r.order_id)
            return True, True, r.order_id, []
        if r.kind == REPLACE:
            self._leave(r.old)
            self._join(r.order_id, Order(r.side, r.price, r.qty, r.tif))
            return True, True, r.old, []
        if r.price == PRICE_INVALID or r.qty == 0:
            return refused
        if r.kind == ADD:
            if r.order_id in self.orders:
                return refused
            opposite = self.best(1 - r.side)
            crosses = opposite is not None and marketable(r.side, r.price, opposite)
            if r.tif == POST_ONLY and crosses:
                return refused
            if r.tif == FOK:
                levels = self.levels(1 - r.side, None)
                offered = sum(q for p, q in levels if marketable(r.side, r.price, p))
                if offered < r.qty:
                    return refused
            trades = self._match(r.order_id, Order(r.side, r.price, r.qty, r.tif))
            changed = bool(trades) or r.tif in (GTC, POST_ONLY)
            return True, changed, None, trades
        order = self.orders.get(r.order_id)
        if order is None:
            return refused
        if r.price == order.price and r.qty <= order.qty:
            changed = r.qty < order.qty
            order.qty = r.qty
            return True, changed, None, []
        opposite = self.best(1 - order.side)
        crosses = opposite is not None and marketable(order.side, r.price, opposite)
        if order.tif == POST_ONLY and crosses:
            return refused
        self._leave(r.order_id)
        order.price, order.qty = r.price, r.qty
        return True, True, r.order_id, self._match(r.order_id, order)


# --- Features ----------------------------------------------------------------


def level_flow(old, new):
    """Order flow imbalance of one level; each state is (bid, ask) levels."""
    (old_bid, old_bid_qty), (old_ask, old_ask_qty) = old
    (bid, bid_qty), (ask, ask_qty) = new
    flow = 0.0
    if bid > old_bid:
        flow += bid_qty
    elif bid == old_bid:
        flow += bid_qty - old_bid_qty
    else:
        flow -= old_bid_qty
    if ask < old_ask:
        flow -= ask_qty
    elif ask == old_ask:
        flow -= ask_qty - old_ask_qty
    else:
        flow += old_ask_qty
    return flow


def features(records, depth, interval=0):
    """Rows as dicts, with None for null."""
    book = Book()
    rows = []
    nothing = [((-math.inf, 0), (math.inf, 0))] * depth
    previous, flow = nothing, [0.0] * depth

    def snapshot():
        bids, asks = book.levels(BID, depth), book.levels(ASK, depth)
        bids += [(-math.inf, 0)] * (depth - len(bids))
        asks += [(math.inf, 0)] * (depth - len(asks))
        return list(zip(bids, asks))

    def sample(ts):
        nonlocal flow
        levels = snapshot()
        (bid, bid_qty), (ask, ask_qty) = levels[0]
        row = dict.fromkeys(
            ["spread_ticks", "midprice", "microprice", "ofi"]
            + ["imbalance_l1", "imbalance_lk"]
        )
        row |= {
            "timestamp_ns": ts,
            "bid_px": bid if bid_qty else None,
            "bid_qty": bid_qty,
            "ask_px": ask if ask_qty else None,
            "ask_qty": ask_qty,
        }
        if bid_qty and ask_qty:
            bids, asks = (sum(level[s][1] for level in levels) for s in (0, 1))
            total = bid_qty + ask_qty
            row |= {
                "spread_ticks": ask - bid,
                "midprice": (bid + ask) / 2,
                "microprice": (bid * ask_qty + ask * bid_qty) / total,
                "ofi": flow,
                "imbalance_l1": (bid_qty - ask_qty) / total,
                "imbalance_lk": (bids - asks) / (bids + asks),
            }
        rows.append(row)
        flow = [0.0] * depth

    # Sampling times, computed up front.
    grid = []
    if interval and records:
        first, last = records[0].ts, records[-1].ts
        grid = [t for t in range(0, last + 1, interval) if t >= first]
    for r in records:
        while grid and grid[0] < r.ts:
            sample(grid.pop(0))
        if r.kind in (TRADE_MARK, SYSTEM_EVENT):
            continue
        _, changed, _, _ = book.apply(r)
        if not changed:
            continue
        current = snapshot()
        flow = [f + level_flow(o, n) for f, o, n in zip(flow, previous, current)]
        previous = current
        if not interval:
            sample(r.ts)
    for ts in grid:
        sample(ts)
    return rows


# --- Backtest ----------------------------------------------------------------

ACCEPTED, FILL, CANCELED, REJECTED = 0, 1, 2, 3
MAKER, TAKER = 1, 2
ORDER_NOT_FOUND, POST_ONLY_WOULD_CROSS = 5, 7


@dataclass
class Shadow:
    order_id: int
    side: int
    price: int
    qty: int
    submitted: int
    ahead_ids: set[int]
    ahead_qty: int


@dataclass
class MarketMaker:
    half_spread_ticks: int = 1
    qty: int = 10
    max_position: int = 100
    post_only: bool = True
    position: int = 0
    last_id: int = STRATEGY_ID_BASE
    quotes: dict[int, tuple[int, int]] = field(default_factory=dict)

    def on_book(self, bid, ask):
        """Returns actions: ("cancel", id) or ("submit", id, side, price)."""
        actions = []
        if bid is None or ask is None:
            return actions
        targets = {
            BID: math.floor((bid + ask) / 2) - self.half_spread_ticks,
            ASK: math.ceil((bid + ask) / 2) + self.half_spread_ticks,
        }
        for side, target in targets.items():
            quote = self.quotes.get(side)
            if quote and quote[1] == target:
                continue
            if quote:
                actions.append(("cancel", quote[0]))
                del self.quotes[side]
            held = self.position if side == BID else -self.position
            if held + self.qty <= self.max_position:
                self.last_id += 1
                self.quotes[side] = (self.last_id, target)
                actions.append(("submit", self.last_id, side, target))
        return actions

    def on_done(self, order_id):
        self.quotes = {s: q for s, q in self.quotes.items() if q[0] != order_id}


class Backtest:
    """One market maker with fixed latencies."""

    def __init__(self, records, maker, feed_latency, order_latency, fill_model):
        self.records, self.maker = records, maker
        self.feed_latency, self.order_latency = feed_latency, order_latency
        self.fill_model = fill_model
        self.book = Book()
        self.resting: list[Shadow] = []
        self.taken: dict[int, int] = {}  # Historical id -> qty we took.
        self.marked: dict[int, int] = {}  # Historical id -> qty announced as traded.
        self.messages, self.seq = [], 0
        self.log = []
        self.position = self.cash = 0
        self.twice_mark = None
        self.last_price = 0
        self.peak = self.drawdown = 0

    # Messages.

    def send(self, now, latency, *message):
        self.seq += 1
        heapq.heappush(self.messages, (now + latency, self.seq, message))

    def run(self):
        end = self.records[-1].ts if self.records else 0
        for r in self.records:
            self.deliver(lambda t: t < r.ts)
            self.market(r)
        self.deliver(lambda t: t <= end)
        return self

    def deliver(self, due):
        while self.messages and due(self.messages[0][0]):
            now, _, (what, *args) = heapq.heappop(self.messages)
            getattr(self, what)(now, *args)

    # Strategy side.

    def act(self, now, actions):
        for action in actions:
            self.send(now, self.order_latency, "arrive", now, action)

    def see_book(self, now, bid, ask):
        self.act(now, self.maker.on_book(bid, ask))

    def see_fill(self, _now, order_id, signed_qty, done):
        self.maker.position += signed_qty
        if done:
            self.maker.on_done(order_id)

    def see_reject(self, _now, order_id):
        self.maker.on_done(order_id)

    # Exchange side.

    def record(self, now, submitted, kind, order_id, order, qty, liquidity=0, reason=0):
        side, price = order or (None, None)
        self.log.append(
            (now, submitted, kind, order_id, side, price, qty, liquidity, reason)
            + (self.position, self.cash)
        )

    def fill(self, now, order, price, qty, liquidity):
        order.qty -= qty
        signed = qty if order.side == BID else -qty
        self.position += signed
        self.cash -= signed * price
        self.record(
            now, order.submitted, FILL, order.order_id, (order.side, price), qty, liquidity
        )
        args = (order.order_id, signed, order.qty == 0)
        self.send(now, self.feed_latency, "see_fill", *args)

    def value(self, last_price=None):
        bid, ask = self.book.best(BID), self.book.best(ASK)
        if bid is not None and ask is not None:
            self.twice_mark = bid + ask
        if last_price is not None:
            self.last_price = last_price
        mark = self.twice_mark
        if mark is None:  # No midprice so far.
            mark = 2 * self.last_price
        self.twice_pnl = 2 * self.cash + self.position * mark
        self.peak = max(self.peak, self.twice_pnl)
        self.drawdown = max(self.drawdown, self.peak - self.twice_pnl)

    def in_priority(self, side):
        """Our resting orders of one side, best first, then oldest."""
        mine = [o for o in self.resting if o.side == side]
        return sorted(mine, key=lambda o: -o.price if side == BID else o.price)

    def left(self, order_id):
        """What a historical order still offers us."""
        order = self.book.orders[order_id]
        gone = self.taken.get(order_id, 0) + self.marked.get(order_id, 0)
        return max(0, order.qty - gone)

    def offers(self, taker_side, limit):
        """Historical orders we could take, in price-time order."""
        bid, ask = self.book.best(BID), self.book.best(ASK)
        if bid is not None and ask is not None and bid >= ask:
            return []  # Locked or crossed: nothing trades.
        maker_side = 1 - taker_side
        return [
            (price, order_id)
            for price in self.book.prices(maker_side)
            if marketable(taker_side, limit, price)
            for order_id in self.book.queues[maker_side, price]
            if self.left(order_id)
        ]

    def take(self, side, limit, qty):
        """Takes liquidity; returns (price, qty) per level."""
        got: dict[int, int] = {}
        for price, order_id in self.offers(side, limit):
            part = min(qty, self.left(order_id))
            if part:
                self.taken[order_id] = self.taken.get(order_id, 0) + part
                got[price] = got.get(price, 0) + part
                qty -= part
        return list(got.items())

    def queue_ahead(self, order):
        if self.fill_model == "conservative":
            return order.ahead_qty
        ids = [i for i in order.ahead_ids if i in self.book.orders]
        return sum(self.book.orders[i].qty - self.marked.get(i, 0) for i in ids)

    def traded(self, now, side, price, volume, ahead, level_qty):
        """Gives us our part of a historical trade; `ahead` as it was before."""
        given = 0
        mine = self.in_priority(side)
        level_open = level_qty + sum(o.qty for o in mine if o.price == price)
        better = [o for o in mine if o.price != price and marketable(side, o.price, price)]
        for order in better:
            part = min(order.qty, volume - given)
            given += part
            order.ahead_ids, order.ahead_qty = set(), 0
            if part:
                self.fill(now, order, order.price, part, MAKER)
        pool = volume - given
        for order in [o for o in mine if o.price == price]:
            if self.fill_model == "pro_rata":
                part = pool * order.qty // level_open
            else:
                part = max(0, volume - ahead[order.order_id] - given)
            part = min(part, order.qty)
            order.ahead_qty = max(0, order.ahead_qty - volume)
            given += part
            if part:
                self.fill(now, order, price, part, MAKER)
        self.resting = [o for o in self.resting if o.qty]

    def market(self, r):
        now = r.ts
        if r.kind == SYSTEM_EVENT:
            return
        ahead = {o.order_id: self.queue_ahead(o) for o in self.resting}
        fills_before = len(self.log)
        if r.kind == TRADE_MARK:
            maker = self.book.orders.get(r.order_id)
            side, price = (maker.side, maker.price) if maker else (r.side, r.price)
            level = dict(self.book.levels(side, None)).get(price, 0)
            self.traded(now, side, price, r.qty, ahead, level)
            self.marked = {r.order_id: r.qty}
            if len(self.log) > fills_before:
                self.value(self.log[-1][5])
            return

        levels = {s: dict(self.book.levels(s, None)) for s in (BID, ASK)}
        accepted, changed, moved, trades = self.book.apply(r)
        if not accepted:
            return
        self.marked.pop(moved if r.kind == REPLACE else r.order_id, None)
        if moved:
            self.taken.pop(moved, None)
            for order in self.resting:
                order.ahead_ids.discard(moved)
        for order_id in list(self.taken):
            if order_id in self.book.orders:
                qty = self.book.orders[order_id].qty
                self.taken[order_id] = min(self.taken[order_id], qty)
            else:
                del self.taken[order_id]
        volumes: dict[tuple[int, int], int] = {}
        for _, side, price, qty in trades:
            volumes[side, price] = volumes.get((side, price), 0) + qty
        for (side, price), volume in volumes.items():
            self.traded(now, side, price, volume, ahead, levels[side][price])

        # Historical quotes that reach our price.
        for side in (BID, ASK):
            offers = self.offers(side, math.inf if side == BID else -math.inf)
            if not offers:
                continue
            best = offers[0][0]
            for order in self.in_priority(side):
                if marketable(side, order.price, best):
                    qty = order.qty
                    self.fill(now, order, order.price, qty, MAKER)
                    self.take(side, order.price, qty)
            self.resting = [o for o in self.resting if o.qty]

        fills = self.log[fills_before:]
        self.value(fills[-1][5] if fills else None)
        if changed:
            bbo = (self.book.best(BID), self.book.best(ASK))
            self.send(now, self.feed_latency, "see_book", *bbo)

    def arrive(self, now, submitted, action):
        if action[0] == "cancel":
            order_id = action[1]
            found = [o for o in self.resting if o.order_id == order_id]
            if found:
                self.resting.remove(found[0])
                what = (found[0].side, found[0].price)
                self.record(now, submitted, CANCELED, order_id, what, found[0].qty)
            else:
                reason = ORDER_NOT_FOUND
                self.record(now, submitted, REJECTED, order_id, None, 0, reason=reason)
                self.send(now, self.feed_latency, "see_reject", order_id)
            return
        _, order_id, side, price = action
        qty = self.maker.qty
        if self.maker.post_only and self.offers(side, price):
            reason = POST_ONLY_WOULD_CROSS
            self.record(
                now, submitted, REJECTED, order_id, (side, price), qty, reason=reason
            )
            self.send(now, self.feed_latency, "see_reject", order_id)
            return
        self.record(now, submitted, ACCEPTED, order_id, (side, price), qty)
        order = Shadow(order_id, side, price, qty, submitted, set(), 0)
        fills = self.take(side, price, qty)
        for at, part in fills:
            self.fill(now, order, at, part, TAKER)
        if fills:
            self.value(fills[-1][0])
        if order.qty:
            order.ahead_ids = set(self.book.queues.get((side, price), []))
            order.ahead_qty = sum(
                self.book.orders[i].qty - self.marked.get(i, 0) for i in order.ahead_ids
            )
            self.resting.append(order)
