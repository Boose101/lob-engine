//! The `.lob` binary tape, version 2 (RFC 0002 §1.2).
//!
//! A tape is a 64-byte [`TapeHeader`] followed by 48-byte [`LobRecord`]s and
//! nothing else. All integers are little-endian. Everything is decoded with
//! `from_le_bytes`, so corrupt input yields a [`TapeError`], never undefined
//! behaviour.
//!
//! Which record fields are meaningful depends on `kind`; the others are written
//! as 0:
//!
//! | `kind` | `order_id` | `price_ticks` | `qty` | `trader_id` | `side` | `tif`, `stp` | `aux_flags` |
//! |---|---|---|---|---|---|---|---|
//! | 0 Add | yes | limit | open | yes | yes | yes | 0 |
//! | 1 Cancel | yes | 0 | 0 | 0 | 0 | 0 | bit 0: replaced |
//! | 2 Modify | yes | new limit | new open | 0 | 0 | 0 | 0 |
//! | 3 TradeMark | maker | execution | executed | 0 | maker's | 0 | bit 0: printable |
//! | 4 SystemEvent | 0 | 0 | 0 | 0 | 0 | 0 | ASCII event code |
//!
//! Whether the commands are requests to be matched or a venue's reports of what
//! happened is a property of the whole tape, see [`TapeFlow`]. Version 1 did not
//! record it, so tapes of that version are refused.
//!
//! # Replacements
//!
//! When a venue replaces an order by another one, that is a single change of its
//! book, but two records: a `Cancel` of the old order with [`AUX_REPLACED`] set,
//! then at once an `Add` of the new one with the same timestamp and on the same
//! side. The mark is what tells the pair from a cancel and an unrelated add that
//! happen to be neighbours. It decodes to [`TapeEvent::Replaced`]. On a tape of
//! [`TapeFlow::VenueDeltas`], whoever shows the book to others should apply both
//! records before doing so, for instance with
//! [`OrderBook::replace`](lob_core::OrderBook::replace): the state in between
//! never existed. On a tape of [`TapeFlow::Orders`] the mark means nothing.
//!
//! # Trade marks
//!
//! A tape need not have trade marks: see
//! [`ItchConfig::trade_marks`](crate::ItchConfig::trade_marks). Without them, an
//! execution looks like a cancel or a reduction, and a replay finds no trades. If
//! it has them, an execution on a venue tape is two records: the [`TradeMark`], then at once
//! the `Modify` or `Cancel` that takes the executed shares out of the book. When
//! the mark is read, the book therefore still contains them. The second record
//! is not another trade: count executions by their marks only.

#![forbid(unsafe_code)]

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::iter::FusedIterator;
use std::mem::{align_of, size_of};
use std::path::Path;

use lob_core::{
    Command, NewOrder, OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp, TraderId,
};

use crate::bytes::array;
use crate::itch::{Symbol, SystemEventCode};

/// First eight bytes of every tape.
pub const MAGIC: [u8; 8] = *b"LOBTAPE\0";
/// The format version that is written, and the only one that is read. Version 1
/// had the same layout, but its flags did not tell what the commands mean.
pub const VERSION: u16 = 2;
/// Encoded size of a [`TapeHeader`].
pub const HEADER_SIZE: usize = 64;
/// Encoded size of a [`LobRecord`].
pub const RECORD_SIZE: usize = 48;

/// [`LobRecord::kind`] of a [`Command::Add`].
pub const KIND_ADD: u8 = 0;
/// [`LobRecord::kind`] of a [`Command::Cancel`].
pub const KIND_CANCEL: u8 = 1;
/// [`LobRecord::kind`] of a [`Command::Modify`].
pub const KIND_MODIFY: u8 = 2;
/// [`LobRecord::kind`] of a [`TradeMark`].
pub const KIND_TRADE_MARK: u8 = 3;
/// [`LobRecord::kind`] of a [`TapeEvent::SystemEvent`].
pub const KIND_SYSTEM_EVENT: u8 = 4;

/// Bit of [`LobRecord::aux_flags`] set on printable trade marks. The other bits
/// of a trade mark are reserved and ignored.
pub const AUX_PRINTABLE: u8 = 1;

/// Bit of [`LobRecord::aux_flags`] set on a cancel whose order is replaced by the
/// `Add` in the next record. The other bits of a cancel are reserved and ignored.
pub const AUX_REPLACED: u8 = 1;

/// Bit of [`TapeMeta::flags`] set on tapes of [`TapeFlow::VenueDeltas`]. The
/// other bits are reserved: write 0. Readers pass them through.
pub const FLAG_VENUE_DELTAS: u16 = 1;

/// `record_count` of a tape whose writer never finished. No file is that long,
/// so readers refuse it.
const UNFINISHED: u64 = u64::MAX;
/// Where `record_count` is in an encoded header.
const RECORD_COUNT_OFFSET: u64 = 16;

/// Why a tape could not be read or written.
#[derive(Debug)]
#[non_exhaustive]
pub enum TapeError {
    /// The operating system reported an error.
    Io(io::Error),
    /// The input is shorter than a header.
    TruncatedHeader {
        /// Length of the input.
        len: usize,
    },
    /// The input does not start with [`MAGIC`].
    BadMagic([u8; 8]),
    /// The format version is not [`VERSION`].
    UnsupportedVersion(u16),
    /// The header's record size is not [`RECORD_SIZE`].
    BadRecordSize(u32),
    /// The size implied by the record count does not fit in 64 bits. Tapes
    /// whose writer was not finished also end up here.
    RecordCountOverflow(u64),
    /// The input is not exactly as long as its record count implies.
    LengthMismatch {
        /// Length implied by the header.
        expected: u64,
        /// Length of the input.
        actual: u64,
    },
    /// Undefined record kind.
    InvalidKind(u8),
    /// Undefined side.
    InvalidSide(u8),
    /// Undefined time in force.
    InvalidTif(u8),
    /// Undefined self-trade prevention mode.
    InvalidStp(u8),
    /// Undefined system event code.
    InvalidEventCode(u8),
    /// A [`TapeEvent::Replaced`] without the `Add` that must follow it at the
    /// same time. Only noticed by consumers that apply the two as one.
    UnpairedReplacement,
}

impl fmt::Display for TapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "tape I/O failed: {error}"),
            Self::TruncatedHeader { len } => {
                write!(f, "tape is {len} bytes long, shorter than its header")
            }
            Self::BadMagic(found) => {
                write!(f, "not a .lob tape: magic is \"{}\"", found.escape_ascii())
            }
            Self::UnsupportedVersion(1) => f.write_str(
                "tape has format version 1, which predates the flow flag and does not say \
                 whether its commands are to be matched; convert it again from ITCH, or \
                 generate it again",
            ),
            Self::UnsupportedVersion(found) => {
                write!(
                    f,
                    "unsupported tape version {found}, only {VERSION} can be read"
                )
            }
            Self::BadRecordSize(found) => {
                write!(f, "record size is {found}, expected {RECORD_SIZE}")
            }
            Self::RecordCountOverflow(count) => {
                write!(
                    f,
                    "record count {count} is impossible or tape is unfinished"
                )
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "tape is {actual} bytes long, its header implies {expected}"
                )
            }
            Self::InvalidKind(found) => write!(f, "invalid record kind {found}"),
            Self::InvalidSide(found) => write!(f, "invalid side {found}"),
            Self::InvalidTif(found) => write!(f, "invalid time in force {found}"),
            Self::InvalidStp(found) => write!(f, "invalid self-trade prevention mode {found}"),
            Self::InvalidEventCode(found) => write!(f, "invalid system event code {found}"),
            Self::UnpairedReplacement => f.write_str(
                "cancel is marked as a replacement, but no add at the same time follows",
            ),
        }
    }
}

impl std::error::Error for TapeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for TapeError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// What the commands of a tape, or of another stream of events, mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TapeFlow {
    /// Orders on their way to an exchange. Replaying means matching them, with
    /// [`OrderBook::process`](lob_core::OrderBook::process); that is where the
    /// trades come from. Synthetic tapes are of this kind.
    Orders,
    /// What a venue reports to have happened to its book. Matching is over:
    /// trades are on the tape as [`TradeMark`]s (if it was written with them), and orders that lock or cross
    /// the book rest there. Replaying means recording them, with
    /// [`OrderBook::apply_delta`](lob_core::OrderBook::apply_delta). Tapes
    /// converted from ITCH are of this kind.
    VenueDeltas,
}

/// The descriptive header fields, chosen by whoever writes a tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TapeMeta {
    /// 0 or [`FLAG_VENUE_DELTAS`]; see [`flow`](Self::flow).
    pub flags: u16,
    /// Size of one price tick in units of 10⁻⁹ of the currency (a cent is
    /// 10 000 000), or 0 if unspecified.
    pub tick_size_nanos: u64,
    /// Ticker, or [`Symbol::NONE`].
    pub symbol: Symbol,
    /// Seed of a synthetic feed; 0 for real ones.
    pub seed: u64,
}

impl TapeMeta {
    /// What the commands on the tape mean, according to `flags`.
    #[inline]
    #[must_use]
    pub const fn flow(&self) -> TapeFlow {
        if self.flags & FLAG_VENUE_DELTAS != 0 {
            TapeFlow::VenueDeltas
        } else {
            TapeFlow::Orders
        }
    }
}

/// First 64 bytes of a tape, laid out as in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TapeHeader {
    magic: [u8; 8],
    version: u16,
    flags: u16,
    record_size: u32,
    record_count: u64,
    tick_size_nanos: u64,
    symbol: Symbol,
    seed: u64,
    _reserved: [u8; 16],
}

const _: () = assert!(size_of::<TapeHeader>() == HEADER_SIZE);
const _: () = assert!(align_of::<TapeHeader>() == 8);

impl TapeHeader {
    /// Header of a tape with `record_count` records.
    #[must_use]
    pub const fn new(meta: TapeMeta, record_count: u64) -> Self {
        Self {
            magic: MAGIC,
            version: VERSION,
            flags: meta.flags,
            record_size: RECORD_SIZE as u32,
            record_count,
            tick_size_nanos: meta.tick_size_nanos,
            symbol: meta.symbol,
            seed: meta.seed,
            _reserved: [0; 16],
        }
    }

    /// Number of records in the tape.
    #[must_use]
    pub const fn record_count(&self) -> u64 {
        self.record_count
    }

    /// The descriptive fields.
    #[must_use]
    pub const fn meta(&self) -> TapeMeta {
        TapeMeta {
            flags: self.flags,
            tick_size_nanos: self.tick_size_nanos,
            symbol: self.symbol,
            seed: self.seed,
        }
    }

    /// Encodes the header.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0; HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.record_size.to_le_bytes());
        out[16..24].copy_from_slice(&self.record_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.tick_size_nanos.to_le_bytes());
        out[32..40].copy_from_slice(&self.symbol.0);
        out[40..48].copy_from_slice(&self.seed.to_le_bytes());
        out
    }

    /// Decodes a header. Reserved bytes are ignored.
    ///
    /// # Errors
    /// [`TapeError::BadMagic`], [`TapeError::UnsupportedVersion`] or
    /// [`TapeError::BadRecordSize`], checked in this order.
    pub fn from_bytes(bytes: &[u8; HEADER_SIZE]) -> Result<Self, TapeError> {
        let magic = array(bytes, 0);
        if magic != MAGIC {
            return Err(TapeError::BadMagic(magic));
        }
        let version = u16::from_le_bytes(array(bytes, 8));
        if version != VERSION {
            return Err(TapeError::UnsupportedVersion(version));
        }
        let record_size = u32::from_le_bytes(array(bytes, 12));
        if record_size != RECORD_SIZE as u32 {
            return Err(TapeError::BadRecordSize(record_size));
        }
        let meta = TapeMeta {
            flags: u16::from_le_bytes(array(bytes, 10)),
            tick_size_nanos: u64::from_le_bytes(array(bytes, 24)),
            symbol: Symbol(array(bytes, 32)),
            seed: u64::from_le_bytes(array(bytes, 40)),
        };
        Ok(Self::new(meta, u64::from_le_bytes(array(bytes, 16))))
    }

    /// Decodes the header of a complete tape and checks the tape's length.
    pub(crate) fn of_tape(tape: &[u8]) -> Result<Self, TapeError> {
        let bytes = tape
            .first_chunk()
            .ok_or(TapeError::TruncatedHeader { len: tape.len() })?;
        let header = Self::from_bytes(bytes)?;
        header.check_len(tape.len() as u64)?;
        Ok(header)
    }

    /// Checks that a tape with this header is `actual` bytes long.
    pub(crate) fn check_len(&self, actual: u64) -> Result<(), TapeError> {
        let expected = self
            .record_count
            .checked_mul(RECORD_SIZE as u64)
            .and_then(|n| n.checked_add(HEADER_SIZE as u64))
            .ok_or(TapeError::RecordCountOverflow(self.record_count))?;
        if expected != actual {
            return Err(TapeError::LengthMismatch { expected, actual });
        }
        Ok(())
    }
}

/// An execution against a resting order. It informs analytics and does not
/// change the book: the `Modify` or `Cancel` that follows it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TradeMark {
    /// Time of the execution.
    pub timestamp: Timestamp,
    /// The resting order.
    pub order_id: OrderId,
    /// Side of the resting order; the aggressor was on the other one.
    pub maker_side: Side,
    /// Execution price, which can differ from the order's limit.
    pub price: Price,
    /// Executed quantity.
    pub qty: Qty,
    /// Whether the trade counts towards volume. Non-printable executions are
    /// reported a second time in bulk.
    pub printable: bool,
}

/// A decoded [`LobRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TapeEvent {
    /// Input for [`OrderBook::process`](lob_core::OrderBook::process) or
    /// [`OrderBook::apply_delta`](lob_core::OrderBook::apply_delta), depending
    /// on the [`TapeFlow`].
    Command {
        /// Time of the command. When encoding, this one is stored and the
        /// timestamp inside `command` is ignored; decoding sets both.
        timestamp: Timestamp,
        /// The command.
        command: Command,
    },
    /// A cancel, because the order is replaced by the one that the next event
    /// adds. [`command`](Self::command) returns it as an ordinary cancel. See the
    /// [module docs](self#replacements).
    Replaced {
        /// Time of the replacement.
        timestamp: Timestamp,
        /// The order that is replaced.
        order_id: OrderId,
    },
    /// An execution; not a command.
    TradeMark(TradeMark),
    /// A session marker; not a command.
    SystemEvent {
        /// Time of the event.
        timestamp: Timestamp,
        /// Which marker.
        code: SystemEventCode,
    },
}

impl TapeEvent {
    /// Time of the event.
    #[inline]
    #[must_use]
    pub const fn timestamp(&self) -> Timestamp {
        match self {
            Self::Command { timestamp, .. }
            | Self::Replaced { timestamp, .. }
            | Self::SystemEvent { timestamp, .. } => *timestamp,
            Self::TradeMark(mark) => mark.timestamp,
        }
    }

    /// The book command, or `None` for trade marks and system events.
    #[inline]
    #[must_use]
    pub const fn command(&self) -> Option<Command> {
        match self {
            Self::Command { command, .. } => Some(*command),
            Self::Replaced { order_id, .. } => Some(Command::Cancel {
                order_id: *order_id,
            }),
            Self::TradeMark(_) | Self::SystemEvent { .. } => None,
        }
    }
}

/// One tape record, laid out as in the file.
///
/// The enum-like fields are raw bytes that may hold anything until
/// [`event`](Self::event) checks them. See the [module docs](self) for their
/// meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct LobRecord {
    /// Event time in nanoseconds.
    pub timestamp_ns: u64,
    /// Order concerned.
    pub order_id: u64,
    /// Price in ticks.
    pub price_ticks: i64,
    /// Quantity.
    pub qty: u64,
    /// Owner of the order.
    pub trader_id: u32,
    /// One of the `KIND_*` constants.
    pub kind: u8,
    /// [`Side`] as `u8`.
    pub side: u8,
    /// [`TimeInForce`] as `u8`.
    pub tif: u8,
    /// [`StpMode`] as `u8`.
    pub stp: u8,
    /// Extra information whose meaning depends on `kind`.
    pub aux_flags: u8,
    _pad: [u8; 7],
}

const _: () = assert!(size_of::<LobRecord>() == RECORD_SIZE);
const _: () = assert!(align_of::<LobRecord>() == 8);

impl LobRecord {
    /// Encodes the record.
    #[inline]
    #[must_use]
    pub fn to_bytes(&self) -> [u8; RECORD_SIZE] {
        let mut out = [0; RECORD_SIZE];
        out[0..8].copy_from_slice(&self.timestamp_ns.to_le_bytes());
        out[8..16].copy_from_slice(&self.order_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.price_ticks.to_le_bytes());
        out[24..32].copy_from_slice(&self.qty.to_le_bytes());
        out[32..36].copy_from_slice(&self.trader_id.to_le_bytes());
        out[36] = self.kind;
        out[37] = self.side;
        out[38] = self.tif;
        out[39] = self.stp;
        out[40] = self.aux_flags;
        out
    }

    /// Reads the fields without checking them. Padding is ignored.
    #[inline]
    #[must_use]
    pub fn from_bytes(bytes: &[u8; RECORD_SIZE]) -> Self {
        Self {
            timestamp_ns: u64::from_le_bytes(array(bytes, 0)),
            order_id: u64::from_le_bytes(array(bytes, 8)),
            price_ticks: i64::from_le_bytes(array(bytes, 16)),
            qty: u64::from_le_bytes(array(bytes, 24)),
            trader_id: u32::from_le_bytes(array(bytes, 32)),
            kind: bytes[36],
            side: bytes[37],
            tif: bytes[38],
            stp: bytes[39],
            aux_flags: bytes[40],
            _pad: [0; 7],
        }
    }

    /// Checks and converts the record, without allocating.
    ///
    /// Ids, prices and quantities are passed on as they are: judging them is up
    /// to the book, which rejects what it cannot accept.
    ///
    /// # Errors
    /// The `Invalid*` error of the first undefined value among kind, side, time
    /// in force and self-trade prevention, which are checked whatever the kind,
    /// or [`TapeError::InvalidEventCode`].
    #[inline]
    pub fn event(&self) -> Result<TapeEvent, TapeError> {
        if self.kind > KIND_SYSTEM_EVENT {
            return Err(TapeError::InvalidKind(self.kind));
        }
        let side = match self.side {
            0 => Side::Bid,
            1 => Side::Ask,
            other => return Err(TapeError::InvalidSide(other)),
        };
        let tif = match self.tif {
            0 => TimeInForce::Gtc,
            1 => TimeInForce::Ioc,
            2 => TimeInForce::Fok,
            3 => TimeInForce::PostOnly,
            other => return Err(TapeError::InvalidTif(other)),
        };
        let stp = match self.stp {
            0 => StpMode::None,
            1 => StpMode::CancelNewest,
            2 => StpMode::CancelOldest,
            3 => StpMode::CancelBoth,
            other => return Err(TapeError::InvalidStp(other)),
        };
        let timestamp = Timestamp(self.timestamp_ns);
        let order_id = OrderId(self.order_id);
        let price = Price(self.price_ticks);
        let qty = Qty(self.qty);
        let command = match self.kind {
            KIND_ADD => Command::Add(NewOrder {
                order_id,
                trader_id: TraderId(self.trader_id),
                side,
                price,
                qty,
                tif,
                stp,
                timestamp,
            }),
            KIND_CANCEL if self.aux_flags & AUX_REPLACED != 0 => {
                return Ok(TapeEvent::Replaced {
                    timestamp,
                    order_id,
                })
            }
            KIND_CANCEL => Command::Cancel { order_id },
            KIND_MODIFY => Command::Modify {
                order_id,
                new_price: price,
                new_qty: qty,
                timestamp,
            },
            KIND_TRADE_MARK => {
                return Ok(TapeEvent::TradeMark(TradeMark {
                    timestamp,
                    order_id,
                    maker_side: side,
                    price,
                    qty,
                    printable: self.aux_flags & AUX_PRINTABLE != 0,
                }))
            }
            _ => {
                let code = SystemEventCode::from_byte(self.aux_flags)
                    .ok_or(TapeError::InvalidEventCode(self.aux_flags))?;
                return Ok(TapeEvent::SystemEvent { timestamp, code });
            }
        };
        Ok(TapeEvent::Command { timestamp, command })
    }
}

impl From<TapeEvent> for LobRecord {
    #[inline]
    fn from(event: TapeEvent) -> Self {
        let base = Self {
            timestamp_ns: event.timestamp().0,
            ..Self::default()
        };
        match event {
            TapeEvent::Command { command, .. } => match command {
                Command::Add(order) => Self {
                    kind: KIND_ADD,
                    order_id: order.order_id.0,
                    price_ticks: order.price.0,
                    qty: order.qty.0,
                    trader_id: order.trader_id.0,
                    side: order.side as u8,
                    tif: order.tif as u8,
                    stp: order.stp as u8,
                    ..base
                },
                Command::Cancel { order_id } => Self {
                    kind: KIND_CANCEL,
                    order_id: order_id.0,
                    ..base
                },
                Command::Modify {
                    order_id,
                    new_price,
                    new_qty,
                    ..
                } => Self {
                    kind: KIND_MODIFY,
                    order_id: order_id.0,
                    price_ticks: new_price.0,
                    qty: new_qty.0,
                    ..base
                },
            },
            TapeEvent::Replaced { order_id, .. } => Self {
                kind: KIND_CANCEL,
                order_id: order_id.0,
                aux_flags: AUX_REPLACED,
                ..base
            },
            TapeEvent::TradeMark(mark) => Self {
                kind: KIND_TRADE_MARK,
                order_id: mark.order_id.0,
                price_ticks: mark.price.0,
                qty: mark.qty.0,
                side: mark.maker_side as u8,
                aux_flags: if mark.printable { AUX_PRINTABLE } else { 0 },
                ..base
            },
            TapeEvent::SystemEvent { code, .. } => Self {
                kind: KIND_SYSTEM_EVENT,
                aux_flags: code as u8,
                ..base
            },
        }
    }
}

/// Writes a tape record by record.
///
/// The record count is only known at the end, so [`finish`](Self::finish) goes
/// back and completes the header, the record count last. Until that is written,
/// every reader refuses the tape. Each record is a separate small write; use a [`BufWriter`] unless
/// the output is in memory.
#[derive(Debug)]
pub struct TapeWriter<W: Write + Seek> {
    out: W,
    /// Position of the header in `out`.
    start: u64,
    meta: TapeMeta,
    records: u64,
}

impl TapeWriter<BufWriter<File>> {
    /// Creates the file at `path`, or truncates it if it exists. It must not be
    /// mapped by a [`MmapTapeReader`](crate::MmapTapeReader) at that time.
    ///
    /// # Errors
    /// [`TapeError::Io`].
    pub fn create(path: impl AsRef<Path>, meta: TapeMeta) -> Result<Self, TapeError> {
        Self::new(BufWriter::new(File::create(path)?), meta)
    }
}

impl<W: Write + Seek> TapeWriter<W> {
    /// Starts a tape at the current position of `out`.
    ///
    /// # Errors
    /// [`TapeError::Io`].
    pub fn new(mut out: W, meta: TapeMeta) -> Result<Self, TapeError> {
        let start = out.stream_position()?;
        out.write_all(&TapeHeader::new(meta, UNFINISHED).to_bytes())?;
        Ok(Self {
            out,
            start,
            meta,
            records: 0,
        })
    }

    /// Appends a record, without checking its fields.
    ///
    /// # Errors
    /// [`TapeError::Io`]. The tape is then unusable.
    #[inline]
    pub fn write_record(&mut self, record: &LobRecord) -> Result<(), TapeError> {
        self.out.write_all(&record.to_bytes())?;
        self.records += 1;
        Ok(())
    }

    /// Appends an event.
    ///
    /// # Errors
    /// As for [`write_record`](Self::write_record).
    #[inline]
    pub fn write_event(&mut self, event: TapeEvent) -> Result<(), TapeError> {
        self.write_record(&LobRecord::from(event))
    }

    /// Changes the ticker in the header, for when it is only known after the
    /// first records.
    pub fn set_symbol(&mut self, symbol: Symbol) {
        self.meta.symbol = symbol;
    }

    /// Records written so far.
    #[must_use]
    pub fn records_written(&self) -> u64 {
        self.records
    }

    /// Completes the header, flushes, and returns the output positioned at the
    /// end of the tape.
    ///
    /// The records and the descriptive fields are written and flushed before the
    /// record count, which is what makes the tape valid. So whatever fails before
    /// leaves an output that readers refuse, and so does a count that is only
    /// written in part.
    ///
    /// # Errors
    /// [`TapeError::Io`]. The output must then be discarded. If the very last
    /// steps are what failed, flushing the count and returning to the end, it can
    /// be a valid tape all the same: a [`Write`] cannot take back what it has
    /// passed on. Nor does flushing make a file durable, or keep the operating
    /// system from writing back the count first if the machine crashes. Callers
    /// that need all or nothing should write to a temporary file and rename it.
    pub fn finish(mut self) -> Result<W, TapeError> {
        let end = self.out.stream_position()?;
        self.out.seek(SeekFrom::Start(self.start))?;
        let unfinished = TapeHeader::new(self.meta, UNFINISHED);
        self.out.write_all(&unfinished.to_bytes())?;
        self.out.flush()?;
        // Little-endian, so the byte that makes `UNFINISHED` impossibly large is
        // the last one to go.
        let count = self.start + RECORD_COUNT_OFFSET;
        self.out.seek(SeekFrom::Start(count))?;
        self.out.write_all(&self.records.to_le_bytes())?;
        self.out.flush()?;
        self.out.seek(SeekFrom::Start(end))?;
        Ok(self.out)
    }
}

/// A complete, validated tape in memory.
#[derive(Debug, Clone, Copy)]
pub struct TapeView<'a> {
    header: TapeHeader,
    /// A whole number of records.
    records: &'a [u8],
}

impl<'a> TapeView<'a> {
    /// Validates the header and the length of `tape`. Records are checked when
    /// they are read.
    ///
    /// # Errors
    /// [`TapeError::TruncatedHeader`], the errors of
    /// [`TapeHeader::from_bytes`], [`TapeError::RecordCountOverflow`] or
    /// [`TapeError::LengthMismatch`], checked in this order.
    pub fn from_bytes(tape: &'a [u8]) -> Result<Self, TapeError> {
        let header = TapeHeader::of_tape(tape)?;
        Ok(Self::from_validated(header, tape))
    }

    /// `header` must come from [`TapeHeader::of_tape`] on the same `tape`.
    #[inline]
    pub(crate) fn from_validated(header: TapeHeader, tape: &'a [u8]) -> Self {
        Self {
            header,
            records: &tape[HEADER_SIZE..],
        }
    }

    /// The tape's header.
    #[must_use]
    pub fn header(&self) -> &TapeHeader {
        &self.header
    }

    /// What the commands on the tape mean.
    #[inline]
    #[must_use]
    pub fn flow(&self) -> TapeFlow {
        self.header.meta().flow()
    }

    /// The encoded records, without the header.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.records
    }

    /// Number of records.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len() / RECORD_SIZE
    }

    /// Whether there are no records.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The record at `idx`, unchecked, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn record(&self, idx: usize) -> Option<LobRecord> {
        let start = idx.checked_mul(RECORD_SIZE)?;
        let bytes = self.records.get(start..)?.first_chunk()?;
        Some(LobRecord::from_bytes(bytes))
    }

    /// The event at `idx`, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<Result<TapeEvent, TapeError>> {
        self.record(idx).map(|record| record.event())
    }

    /// All events in order.
    #[inline]
    #[must_use]
    pub fn iter(&self) -> TapeIter<'a> {
        TapeIter {
            records: self.records,
            flow: self.flow(),
        }
    }
}

impl<'a> IntoIterator for TapeView<'a> {
    type Item = Result<TapeEvent, TapeError>;
    type IntoIter = TapeIter<'a>;

    fn into_iter(self) -> TapeIter<'a> {
        self.iter()
    }
}

/// Iterator over the events of a tape. Never allocates.
///
/// Yields one event per record, so a replacement comes as two.
///
/// Records have a fixed size, so iteration can go on after an invalid one.
#[derive(Debug, Clone)]
pub struct TapeIter<'a> {
    records: &'a [u8],
    flow: TapeFlow,
}

impl TapeIter<'_> {
    /// What the commands on the tape mean.
    #[inline]
    #[must_use]
    pub fn flow(&self) -> TapeFlow {
        self.flow
    }
}

impl Iterator for TapeIter<'_> {
    type Item = Result<TapeEvent, TapeError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (bytes, rest) = self.records.split_first_chunk()?;
        self.records = rest;
        Some(LobRecord::from_bytes(bytes).event())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.records.len() / RECORD_SIZE;
        (len, Some(len))
    }
}

impl ExactSizeIterator for TapeIter<'_> {}
impl FusedIterator for TapeIter<'_> {}
