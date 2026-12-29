//! NASDAQ TotalView-ITCH 5.0 framing and message decoding (RFC 0002 §1.1).
//!
//! [`Frames`] splits a buffer into messages and [`ItchMessage::parse`] decodes
//! one of them. Both borrow the input and never allocate or panic, whatever the
//! bytes are.

#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

use lob_core::{Side, Timestamp};

use crate::bytes::array;

/// Bytes of the big-endian length in front of every message.
const LEN_PREFIX: usize = 2;

/// Why ITCH input, or the configuration for reading it, was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// The buffer ends inside a length prefix.
    TruncatedLength {
        /// Bytes left where two were needed.
        available: usize,
    },
    /// The buffer ends inside a message.
    TruncatedPayload {
        /// Length announced by the prefix.
        expected: usize,
        /// Bytes left after the prefix.
        available: usize,
    },
    /// A message without even a type byte. [`Frames`] never yields one.
    EmptyMessage,
    /// The type byte is not part of ITCH 5.0.
    UnknownType {
        /// The type byte.
        msg_type: u8,
    },
    /// A known message type with a length other than the specified one.
    BadLength {
        /// The type byte.
        msg_type: u8,
        /// Length in the specification.
        expected: usize,
        /// Length received.
        actual: usize,
    },
    /// The buy/sell indicator is neither `B` nor `S`.
    InvalidSide(u8),
    /// The printable flag is neither `Y` nor `N`.
    InvalidPrintable(u8),
    /// The system event code is not one of `O S Q M E C`.
    InvalidEventCode(u8),
    /// An added order has reference number 0, which `lob-core` reserves.
    InvalidOrderRef,
    /// An added order has the reference number of an order that is still live.
    DuplicateOrderRef(u64),
    /// An added order has no shares.
    ZeroShares {
        /// Reference number of the new order.
        order_ref: u64,
    },
    /// The price is not a whole number of ticks.
    PriceNotOnTick {
        /// Price in units of $0.0001.
        price4: u32,
        /// Configured tick size in the same units.
        tick_divisor: u32,
    },
    /// The configured tick divisor is 0.
    InvalidTickDivisor,
    /// A ticker is not 1 to 8 printable ASCII characters without spaces.
    InvalidSymbol,
    /// No ticker is configured and the input is about more than one security.
    MultipleSymbols {
        /// The security everything before was about.
        first: Security,
        /// The other one.
        second: Security,
    },
    /// A message about the configured ticker's locate code names another ticker.
    SymbolMismatch {
        /// The configured ticker.
        expected: Symbol,
        /// The security according to the message.
        found: Security,
    },
}

/// A security as the input identifies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Security {
    /// Locate code.
    pub stock_locate: u16,
    /// Ticker, or [`Symbol::NONE`] if the input has not given it so far.
    pub symbol: Symbol,
}

impl fmt::Display for Security {
    /// The ticker, if known, and the locate code.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.symbol != Symbol::NONE {
            write!(f, "{} ", self.symbol)?;
        }
        write!(f, "(stock locate {})", self.stock_locate)
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ascii = |byte: u8| byte.escape_ascii();
        match *self {
            Self::TruncatedLength { available } => {
                write!(
                    f,
                    "input ends inside a length prefix ({available} of 2 bytes)"
                )
            }
            Self::TruncatedPayload {
                expected,
                available,
            } => write!(
                f,
                "input ends inside a message ({available} of {expected} bytes)"
            ),
            Self::EmptyMessage => f.write_str("message is empty"),
            Self::UnknownType { msg_type } => {
                write!(f, "unknown message type '{}'", ascii(msg_type))
            }
            Self::BadLength {
                msg_type,
                expected,
                actual,
            } => write!(
                f,
                "message type '{}' must be {expected} bytes long, got {actual}",
                ascii(msg_type)
            ),
            Self::InvalidSide(byte) => write!(f, "invalid buy/sell indicator '{}'", ascii(byte)),
            Self::InvalidPrintable(byte) => write!(f, "invalid printable flag '{}'", ascii(byte)),
            Self::InvalidEventCode(byte) => {
                write!(f, "invalid system event code '{}'", ascii(byte))
            }
            Self::InvalidOrderRef => f.write_str("order reference 0 is reserved"),
            Self::DuplicateOrderRef(order_ref) => {
                write!(f, "order reference {order_ref} is already live")
            }
            Self::ZeroShares { order_ref } => write!(f, "order {order_ref} has zero shares"),
            Self::PriceNotOnTick {
                price4,
                tick_divisor,
            } => write!(
                f,
                "price {price4} is not a multiple of the tick divisor {tick_divisor}"
            ),
            Self::InvalidTickDivisor => f.write_str("tick divisor must be at least 1"),
            Self::InvalidSymbol => {
                f.write_str("symbol must be 1 to 8 printable ASCII characters without spaces")
            }
            Self::MultipleSymbols { first, second } => write!(
                f,
                "input contains several securities, {first} and {second}; \
                 choose one by its symbol"
            ),
            Self::SymbolMismatch { expected, found } => write!(
                f,
                "input uses the locate code of {expected} for another security, {found}"
            ),
        }
    }
}

impl std::error::Error for ParseError {}

/// Iterator over the length-prefixed messages in a buffer.
///
/// Each message is a big-endian `u16` length followed by that many bytes: the
/// format of MoldUDP64 message blocks and of the session files NASDAQ
/// publishes. Packet headers of the transport itself are not handled.
///
/// A zero length marks the end of the data, as in those files. Iteration stops
/// there without an error and ignores whatever follows. Reaching the end of the
/// buffer between two messages is equally fine, with or without a marker.
///
/// After an error the iterator is exhausted, since there is no way to find the
/// next message.
#[derive(Debug, Clone)]
pub struct Frames<'a> {
    buf: &'a [u8],
    offset: usize,
    done: bool,
}

impl<'a> Frames<'a> {
    /// Starts at the first byte of `buf`, which must be a length prefix.
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            offset: 0,
            done: false,
        }
    }

    /// Offset of the next length prefix. After an error this is the offset of
    /// the prefix that caused it; after an end marker, the offset just past it.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }
}

impl<'a> Iterator for Frames<'a> {
    type Item = Result<&'a [u8], ParseError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let rest = &self.buf[self.offset..];
        let Some((prefix, rest)) = rest.split_first_chunk::<LEN_PREFIX>() else {
            self.done = true;
            return (!rest.is_empty()).then_some(Err(ParseError::TruncatedLength {
                available: rest.len(),
            }));
        };
        let len = usize::from(u16::from_be_bytes(*prefix));
        if len == 0 {
            self.done = true;
            self.offset += LEN_PREFIX;
            return None;
        }
        let Some(payload) = rest.get(..len) else {
            self.done = true;
            return Some(Err(ParseError::TruncatedPayload {
                expected: len,
                available: rest.len(),
            }));
        };
        self.offset += LEN_PREFIX + len;
        Some(Ok(payload))
    }
}

impl std::iter::FusedIterator for Frames<'_> {}

/// An 8-byte ticker, left-justified and padded with spaces as in ITCH.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Symbol(pub [u8; 8]);

impl Symbol {
    /// All zero bytes: no particular symbol.
    pub const NONE: Self = Self([0; 8]);

    /// Pads `ticker` to 8 bytes.
    ///
    /// # Errors
    /// [`ParseError::InvalidSymbol`] unless `ticker` is 1 to 8 printable ASCII
    /// characters without spaces.
    pub fn new(ticker: &str) -> Result<Self, ParseError> {
        let bytes = ticker.as_bytes();
        if !(1..=8).contains(&bytes.len()) || !bytes.iter().all(u8::is_ascii_graphic) {
            return Err(ParseError::InvalidSymbol);
        }
        let mut padded = [b' '; 8];
        padded[..bytes.len()].copy_from_slice(bytes);
        Ok(Self(padded))
    }

    /// Whether this names no ticker: nothing but padding.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        self.0.iter().all(|b| matches!(b, b' ' | 0))
    }
}

impl Default for Symbol {
    fn default() -> Self {
        Self::NONE
    }
}

impl FromStr for Symbol {
    type Err = ParseError;

    fn from_str(ticker: &str) -> Result<Self, ParseError> {
        Self::new(ticker)
    }
}

impl fmt::Display for Symbol {
    /// The ticker without its padding.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let end = self.0.iter().rposition(|b| !matches!(b, b' ' | 0));
        write!(f, "{}", self.0[..end.map_or(0, |i| i + 1)].escape_ascii())
    }
}

/// Session markers of the System Event message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SystemEventCode {
    /// Start of messages; always the first message of the day.
    StartOfMessages = b'O',
    /// Start of system hours.
    StartOfSystemHours = b'S',
    /// Start of market hours.
    StartOfMarketHours = b'Q',
    /// End of market hours.
    EndOfMarketHours = b'M',
    /// End of system hours.
    EndOfSystemHours = b'E',
    /// End of messages; always the last message of the day.
    EndOfMessages = b'C',
}

impl SystemEventCode {
    /// Decodes the ASCII event code.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<Self> {
        Some(match byte {
            b'O' => Self::StartOfMessages,
            b'S' => Self::StartOfSystemHours,
            b'Q' => Self::StartOfMarketHours,
            b'M' => Self::EndOfMarketHours,
            b'E' => Self::EndOfSystemHours,
            b'C' => Self::EndOfMessages,
            _ => return None,
        })
    }
}

/// One decoded message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItchMessage {
    /// Security the message is about; 0 if it is about none.
    pub stock_locate: u16,
    /// NASDAQ-internal tracking number.
    pub tracking_number: u16,
    /// Nanoseconds since midnight.
    pub timestamp: Timestamp,
    /// Type-specific content.
    pub body: ItchBody,
}

/// Type-specific part of an [`ItchMessage`]. Prices (`price4`) are in units of
/// $0.0001.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItchBody {
    /// `S`: System Event.
    SystemEvent {
        /// Session marker.
        code: SystemEventCode,
    },
    /// `R`: Stock Directory. Only the ticker is decoded.
    StockDirectory {
        /// Ticker that this message's `stock_locate` stands for today.
        symbol: Symbol,
    },
    /// `A` or `F`: Add Order, without or with attribution.
    AddOrder {
        /// Reference number of the new order.
        order_ref: u64,
        /// Buy or sell.
        side: Side,
        /// Displayed shares.
        shares: u32,
        /// Ticker.
        symbol: Symbol,
        /// Limit price.
        price4: u32,
        /// Market participant, for `F` only.
        mpid: Option<[u8; 4]>,
    },
    /// `E`: Order Executed, at the order's own price.
    OrderExecuted {
        /// Resting order.
        order_ref: u64,
        /// Shares executed.
        shares: u32,
        /// Match number.
        match_number: u64,
    },
    /// `C`: Order Executed With Price.
    OrderExecutedWithPrice {
        /// Resting order.
        order_ref: u64,
        /// Shares executed.
        shares: u32,
        /// Match number.
        match_number: u64,
        /// Whether the trade counts towards time-and-sales and volume.
        printable: bool,
        /// Execution price.
        price4: u32,
    },
    /// `X`: Order Cancel, a partial reduction.
    OrderCancel {
        /// Resting order.
        order_ref: u64,
        /// Shares removed.
        shares: u32,
    },
    /// `D`: Order Delete.
    OrderDelete {
        /// Resting order.
        order_ref: u64,
    },
    /// `U`: Order Replace. The new order is on the same side.
    OrderReplace {
        /// Order being replaced.
        orig_order_ref: u64,
        /// Reference number of its replacement.
        new_order_ref: u64,
        /// Shares of the replacement.
        shares: u32,
        /// Limit price of the replacement.
        price4: u32,
    },
    /// Any other ITCH 5.0 message; its content is not decoded.
    Skipped {
        /// The type byte.
        msg_type: u8,
    },
}

/// Specified length of each message type, including the type byte.
const fn spec_len(msg_type: u8) -> Option<usize> {
    Some(match msg_type {
        b'S' => 12, // System Event
        b'R' => 39, // Stock Directory
        b'H' => 25, // Stock Trading Action
        b'Y' => 20, // Reg SHO Restriction
        b'L' => 26, // Market Participant Position
        b'V' => 35, // MWCB Decline Level
        b'W' => 12, // MWCB Status
        b'K' => 28, // IPO Quoting Period Update
        b'J' => 35, // LULD Auction Collar
        b'h' => 21, // Operational Halt
        b'A' => 36, // Add Order
        b'F' => 40, // Add Order with MPID Attribution
        b'E' => 31, // Order Executed
        b'C' => 36, // Order Executed With Price
        b'X' => 23, // Order Cancel
        b'D' => 19, // Order Delete
        b'U' => 35, // Order Replace
        b'P' => 44, // Trade (Non-Cross)
        b'Q' => 40, // Cross Trade
        b'B' => 19, // Broken Trade
        b'I' => 50, // Net Order Imbalance Indicator
        b'N' => 20, // Retail Price Improvement Indicator
        b'O' => 48, // Direct Listing with Capital Raise Price Discovery
        _ => return None,
    })
}

impl ItchMessage {
    /// Decodes one message, as yielded by [`Frames`].
    ///
    /// # Errors
    /// Checks run in this order: [`ParseError::EmptyMessage`],
    /// [`ParseError::UnknownType`], [`ParseError::BadLength`], then the
    /// `Invalid*` error of a field with an undefined value.
    #[inline]
    pub fn parse(payload: &[u8]) -> Result<Self, ParseError> {
        let &msg_type = payload.first().ok_or(ParseError::EmptyMessage)?;
        let expected = spec_len(msg_type).ok_or(ParseError::UnknownType { msg_type })?;
        if payload.len() != expected {
            return Err(ParseError::BadLength {
                msg_type,
                expected,
                actual: payload.len(),
            });
        }

        // Every offset below is within the length just checked.
        let u16_at = |at| u16::from_be_bytes(array(payload, at));
        let u32_at = |at| u32::from_be_bytes(array(payload, at));
        let u64_at = |at| u64::from_be_bytes(array(payload, at));

        let body = match msg_type {
            b'S' => ItchBody::SystemEvent {
                code: SystemEventCode::from_byte(payload[11])
                    .ok_or(ParseError::InvalidEventCode(payload[11]))?,
            },
            b'R' => ItchBody::StockDirectory {
                symbol: Symbol(array(payload, 11)),
            },
            b'A' | b'F' => ItchBody::AddOrder {
                order_ref: u64_at(11),
                side: match payload[19] {
                    b'B' => Side::Bid,
                    b'S' => Side::Ask,
                    other => return Err(ParseError::InvalidSide(other)),
                },
                shares: u32_at(20),
                symbol: Symbol(array(payload, 24)),
                price4: u32_at(32),
                mpid: (msg_type == b'F').then(|| array(payload, 36)),
            },
            b'E' => ItchBody::OrderExecuted {
                order_ref: u64_at(11),
                shares: u32_at(19),
                match_number: u64_at(23),
            },
            b'C' => ItchBody::OrderExecutedWithPrice {
                order_ref: u64_at(11),
                shares: u32_at(19),
                match_number: u64_at(23),
                printable: match payload[31] {
                    b'Y' => true,
                    b'N' => false,
                    other => return Err(ParseError::InvalidPrintable(other)),
                },
                price4: u32_at(32),
            },
            b'X' => ItchBody::OrderCancel {
                order_ref: u64_at(11),
                shares: u32_at(19),
            },
            b'D' => ItchBody::OrderDelete {
                order_ref: u64_at(11),
            },
            b'U' => ItchBody::OrderReplace {
                orig_order_ref: u64_at(11),
                new_order_ref: u64_at(19),
                shares: u32_at(27),
                price4: u32_at(31),
            },
            _ => ItchBody::Skipped { msg_type },
        };
        // 48-bit timestamp: two high bytes, then four low ones.
        let nanos = u64::from(u16_at(5)) << 32 | u64::from(u32_at(7));
        Ok(Self {
            stock_locate: u16_at(1),
            tracking_number: u16_at(3),
            timestamp: Timestamp(nanos),
            body,
        })
    }
}
