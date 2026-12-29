"""Validation and immutable storage shared by the research subpackages."""

import math
from collections.abc import Callable, Mapping
from dataclasses import Field, dataclass, field, fields
from types import MappingProxyType
from typing import Any, ClassVar, NamedTuple, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt

_Type = TypeVar("_Type")

IntLike: TypeAlias = int | np.integer[Any]
"""Accepted for integers; stored as int."""
FloatLike: TypeAlias = float | np.integer[Any] | np.floating[Any]
"""Accepted for real numbers; stored as float."""

MAX_ROWS = int(np.iinfo(np.int64).max) // 8
"""Most 64-bit row numbers that can be addressed at all."""


# Numbers, names and mappings


def _is_integer(value: object) -> bool:
    # timedelta64 is a subclass of np.signedinteger, bool one of int.
    if isinstance(value, np.generic):
        return value.dtype.kind in "iu"
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    if isinstance(value, np.generic):
        return value.dtype.kind in "iuf"
    return isinstance(value, float) or _is_integer(value)


def check_int(
    name: str, value: Any, minimum: int, maximum: int | None = None
) -> int:
    """Returns `value` as a Python int, which unlike NumPy's cannot overflow.

    Raises ValueError unless it is an integer from `minimum` to `maximum`.
    """
    if not _is_integer(value):
        raise ValueError(f"{name} must be an integer, not {value!r}")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {number}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}, not {number}")
    return number


def check_float(name: str, value: Any) -> float:
    """Returns a real number as a Python float; NaN and infinities pass.

    Raises ValueError for anything else, including arrays without dimensions.
    """
    if not _is_real(value):
        raise ValueError(f"{name} must be a real number, not {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    # Wider types of NumPy turn into infinity without an error.
    if math.isinf(number) and value not in (math.inf, -math.inf):
        raise ValueError(f"{name} is too large for a float")
    return number


def check_name(name: str, value: object) -> str:
    """Returns `value` as a plain str; raises ValueError if it is none or empty."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, not {value!r}")
    return str.__str__(value)


def check_scalar(name: str, value: Any) -> str | float | int:
    """Returns a string or real number as a plain Python object."""
    if isinstance(value, str):
        return str.__str__(value)
    if _is_integer(value):
        return int(value)
    return check_float(name, value)


def check_mapping(name: str, value: object) -> dict[str, object]:
    """Returns a new dict; raises ValueError unless all keys are proper names."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, not {value!r}")
    return {check_name(f"key of {name}", key): item for key, item in value.items()}


# Rows


def check_rows(
    timestamps: npt.NDArray[np.int64], source_indices: npt.NDArray[np.int64]
) -> None:
    """Raises ValueError unless rows are in time order and identified."""
    if len(timestamps) != len(source_indices):
        raise ValueError(
            "timestamps_ns and source_indices must have equal lengths, not "
            f"{len(timestamps)} and {len(source_indices)}"
        )
    if (timestamps[1:] < timestamps[:-1]).any():
        raise ValueError("timestamps_ns must not decrease")
    check_increasing("source_indices", source_indices)


def check_increasing(name: str, rows: npt.NDArray[np.integer]) -> None:
    """Raises ValueError unless `rows` are distinct row numbers in order."""
    if len(rows) and rows[0] < 0 or (rows[1:] <= rows[:-1]).any():
        raise ValueError(f"{name} must be non-negative and strictly increasing")


def check_selection(rows: object, length: int) -> slice | npt.NDArray[np.int64]:
    """Checks a selection of rows out of `length`.

    A slice is cut off at the ends, as usual in Python, and needs a positive
    step. An array must hold strictly increasing row numbers within bounds.
    Rows that follow each other are always returned as a slice with step 1.
    """
    if isinstance(rows, slice):
        for part in (rows.start, rows.stop, rows.step):
            if part is not None and not _is_integer(part):
                raise ValueError(f"slices of rows need integers, not {part!r}")
        if rows.step is not None and rows.step < 1:
            raise ValueError("slices of rows need a positive step")
        start, stop, step = rows.indices(length)
        return slice(start, max(start, stop), step)
    check_plain_array("rows", rows)
    rows = np.asarray(rows)
    if rows.dtype.kind not in "iu" or rows.ndim != 1:
        raise ValueError("rows must be a slice or a one-dimensional integer array")
    if not len(rows):
        return slice(0, 0, 1)
    if not length:
        raise ValueError("there are no rows to select from")
    # In increasing order, the ends tell the bounds and whether there are gaps.
    check_increasing("rows", rows)
    first, last = int(rows[0]), int(rows[-1])
    if last >= length:
        raise ValueError(f"rows must be from 0 to {length - 1}")
    if last - first + 1 == len(rows):
        return slice(first, last + 1, 1)
    return rows.astype(np.int64, copy=False)


# Immutable storage


@dataclass(frozen=True, slots=True, eq=False)
class RowBlock:
    """The row numbers from `start` to `stop`, as storage for many ranges.

    Only the ends are pickled. The numbers are made anew from them, once for all
    ranges that are pickled or copied together, so there is nothing to validate.
    """

    start: int
    stop: int
    data: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        check_int("start", self.start, 0)
        check_int("stop", self.stop, self.start + 1)
        numbers = np.arange(self.start, self.stop, dtype=np.int64)
        object.__setattr__(self, "data", np.ndarray.tobytes(numbers))

    def __reduce__(self) -> tuple[Any, ...]:
        return RowBlock, (self.start, self.stop)

    def rows(self, start: int, stop: int) -> "StoredArray":
        """The storage of a range, whose bounds are checked in constant time."""
        check_int("first row", start, self.start)
        check_int("end of rows", stop, start + 1, self.stop)
        offset = (start - self.start) * 8
        return StoredArray(self.data, (stop - start,), offset, self)


class StoredArray(NamedTuple):
    """Where the values of an array are kept."""

    data: bytes
    shape: tuple[int, ...]
    offset: int = 0
    """In bytes."""
    block: RowBlock | None = None
    """Where `data` comes from, if it is a range of row numbers."""


def freeze(values: npt.NDArray[Any]) -> StoredArray:
    """Copies the values of an array into immutable storage."""
    # Called on the class, because an instance of memmap can have its own `tobytes`.
    return StoredArray(np.ndarray.tobytes(values), values.shape)


def check_plain_array(name: str, values: object) -> None:
    """Raises ValueError unless `values` is an ordinary NumPy array."""
    # Subclasses can give the same memory another meaning, like the mask of a
    # masked array. A memory-mapped array is an ordinary one.
    if type(values) not in (np.ndarray, np.memmap):
        raise ValueError(f"{name} must be a plain array, not {type(values).__name__}")


def check_array(name: str, values: Any, dtype: type[np.generic], ndim: int) -> None:
    """Raises ValueError unless `values` is an ordinary array of this kind.

    Nothing is converted: a wrong dtype is an error, not a silent cast.
    """
    check_plain_array(name, values)
    if values.dtype != np.dtype(dtype):
        raise ValueError(f"{name} must be a {dtype.__name__} array, not {values.dtype}")
    if values.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {values.ndim}")


class _ArrayField:
    """Stores an array attribute of a slotted dataclass as bytes.

    An array that owns its memory can be made writeable again, even through the
    `base` of its views; memory of a bytes object cannot. Every access returns a
    new array object over the same bytes, since shape and dtype of an array can
    be changed even if its values cannot.
    """

    def __init__(self, name: str, dtype: type[np.generic], ndim: int, slot: Any):
        self._name, self._dtype, self._ndim, self._slot = name, dtype, ndim, slot

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        if instance is None:
            return self
        stored = self._stored(instance)
        return np.ndarray(stored.shape, self._dtype, stored.data, stored.offset)

    def __set__(self, instance: object, values: Any) -> None:
        check_array(self._name, values, self._dtype, self._ndim)
        self._install(instance, freeze(values))

    def _stored(self, instance: object) -> StoredArray:
        """The bytes themselves, to share them without copying."""
        stored: StoredArray = self._slot.__get__(instance)
        return stored

    def _install(self, instance: object, stored: StoredArray) -> None:
        """Shares existing bytes, which a constructor does not accept.

        Private like `_stored`: it writes to finished instances as well.
        """
        data, shape, offset, block = stored
        size = np.dtype(self._dtype).itemsize
        # `type` instead of `isinstance`: only bytes proper are known not to change.
        if type(data) is not bytes:
            raise ValueError(f"{self._name} must be stored as bytes")
        if block is not None and block.data is not data:
            raise ValueError(f"{self._name} is not stored in its block")
        if (
            type(shape) is not tuple
            or len(shape) != self._ndim
            or any(type(length) is not int or length < 0 for length in shape)
        ):
            raise ValueError(f"{self._name} cannot be stored with shape {shape!r}")
        if type(offset) is not int or offset < 0 or offset % size:
            raise ValueError(f"{self._name} cannot be stored at offset {offset!r}")
        if offset + math.prod(shape) * size > len(data):
            raise ValueError(f"{self._name} does not fit into its bytes")
        self._slot.__set__(instance, stored)


def array_fields(
    **kinds: tuple[type[np.generic], int],
) -> Callable[[type[_Type]], type[_Type]]:
    """Class decorator: keeps the named fields, given as (dtype, ndim), immutable.

    To be applied on top of ``@dataclass(frozen=True, slots=True)``. Values are
    checked and copied when the constructor assigns them.
    """

    def decorate(cls: type[_Type]) -> type[_Type]:
        for name, (dtype, ndim) in kinds.items():
            setattr(cls, name, _ArrayField(name, dtype, ndim, vars(cls)[name]))
        return cls

    return decorate


def _array_field(cls: type, name: str) -> _ArrayField | None:
    attribute = getattr(cls, name, None)
    return attribute if isinstance(attribute, _ArrayField) else None


def build_trusted(cls: type[_Type], **values: object) -> _Type:
    """An instance made of values known to be valid, without checking or copying.

    Array fields are given as `StoredArray`, of which only the memory is checked.
    """
    instance = object.__new__(cls)
    for name, value in values.items():
        array = _array_field(cls, name)
        if array is None:
            object.__setattr__(instance, name, value)
        elif isinstance(value, StoredArray):
            array._install(instance, value)
        else:
            raise TypeError(f"{name} must be a StoredArray")
    return instance


def stored_array(instance: object, name: str) -> StoredArray:
    """The storage behind an array field."""
    array = _array_field(type(instance), name)
    assert array is not None
    return array._stored(instance)


class Immutable:
    """Base of the domain types: copying and unpickling validate like a constructor.

    Otherwise NumPy would restore arrays as ordinary, writeable ones, and
    read-only mappings could not be pickled at all.
    """

    __slots__ = ()
    _added_fields: ClassVar[Mapping[str, object]] = MappingProxyType({})
    """Values of fields that older pickles of a class do not have. A class that does
    not declare any needs all of its fields."""
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def __reduce__(self) -> tuple[Any, ...]:
        values: dict[str, object] = {}
        for name in (field.name for field in fields(self)):
            array = _array_field(type(self), name)
            value = getattr(self, name) if array is None else array._stored(self)
            values[name] = dict(value) if isinstance(value, MappingProxyType) else value
        return _rebuild, (type(self), values)


def _rebuild(cls: Any, values: dict[str, object]) -> Any:
    instance = build_trusted(cls, **{**cls._added_fields, **values})
    instance.__post_init__()
    return instance


_Rows = TypeVar("_Rows", bound=Immutable)


def take_rows(instance: _Rows, rows: object, length: int) -> _Rows:
    """The given rows of all array fields, and everything else as it is.

    The rows are copied into memory of their own, one field after the other, so
    that rows left out cannot be reached through the `base` of an array. A part
    of valid rows in order is valid itself.
    """
    selected = check_selection(rows, length)
    values = {field.name: getattr(instance, field.name) for field in fields(instance)}
    for name in values:
        if _array_field(type(instance), name) is not None:
            values[name] = freeze(values[name][selected])
    return build_trusted(type(instance), **values)
