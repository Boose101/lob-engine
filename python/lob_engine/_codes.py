"""Meaning of the integer codes in result tables."""

from enum import IntEnum


class Side(IntEnum):
    """The ``side`` and ``aggressor_side`` columns."""

    BID = 0
    ASK = 1


class EventKind(IntEnum):
    """The ``kind`` column of a backtest."""

    ACCEPTED = 0
    FILL = 1
    CANCELED = 2
    REJECTED = 3


class Liquidity(IntEnum):
    """The ``liquidity`` column of a backtest."""

    NONE = 0
    MAKER = 1
    TAKER = 2


class RejectReason(IntEnum):
    """The ``reject_reason`` column of a backtest."""

    NONE = 0
    INVALID_ORDER_ID = 1
    DUPLICATE_ORDER_ID = 2
    INVALID_PRICE = 3
    INVALID_QTY = 4
    ORDER_NOT_FOUND = 5
    BOOK_FULL = 6
    POST_ONLY_WOULD_CROSS = 7
    FOK_INSUFFICIENT_LIQUIDITY = 8
