//! Market data feeds for the order book in `lob-core` (RFC 0002, section 1).
//!
//! * [`itch`]: zero-copy NASDAQ TotalView-ITCH 5.0 parser, and the stateful
//!   [`ItchNormalizer`] that turns it into book commands.
//! * [`tape`]: the `.lob` binary tape, a header plus fixed 48-byte records that
//!   replay without any state.
//! * [`MmapTapeReader`]: memory-mapped access to a tape file.
//! * [`SyntheticFeed`]: seeded, reproducible L3 order flow.
//!
//! [`convert_itch_to_tape`] ties the first two together.
//!
//! ```
//! use lob_core::OrderBook;
//! use lob_feed::{SyntheticConfig, SyntheticFeed, TapeEvent, TapeMeta, TapeView, TapeWriter};
//! use std::io::Cursor;
//!
//! let config = SyntheticConfig { seed: 7, count: 1_000, ..SyntheticConfig::default() };
//! let meta = TapeMeta { seed: config.seed, ..TapeMeta::default() };
//! let mut writer = TapeWriter::new(Cursor::new(Vec::new()), meta)?;
//! for record in SyntheticFeed::new(config)? {
//!     writer.write_record(&record)?;
//! }
//! let bytes = writer.finish()?.into_inner();
//!
//! let mut book = OrderBook::new();
//! let mut events = Vec::new();
//! for event in TapeView::from_bytes(&bytes)?.iter() {
//!     if let TapeEvent::Command { command, .. } = event? {
//!         book.process(command, &mut events)?;
//!     }
//! }
//! assert!(book.order_count() > 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

// The only exception is the mapping call in `mmap`.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod bytes;
mod convert;
mod feeder;
pub mod itch;
#[allow(unsafe_code)]
mod mmap;
mod normalize;
mod synthetic;
pub mod tape;

pub use convert::{convert_itch_to_tape, ConvertError};
pub use feeder::TapeFeeder;
pub use itch::{Frames, ItchBody, ItchMessage, ParseError, Symbol, SystemEventCode};
pub use mmap::MmapTapeReader;
pub use normalize::{ItchConfig, ItchNormalizer, Normalized, ParseStats, SymbolFilter};
pub use synthetic::{SyntheticConfig, SyntheticConfigError, SyntheticFeed};
pub use tape::{
    LobRecord, TapeError, TapeEvent, TapeHeader, TapeIter, TapeMeta, TapeView, TapeWriter,
    TradeMark,
};
