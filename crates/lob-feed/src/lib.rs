//! Market data feeds for the order book in `lob-core` (RFC 0002, section 1).
//!
//! * [`itch`]: zero-copy NASDAQ TotalView-ITCH 5.0 parser, and the stateful
//!   [`ItchNormalizer`] that turns it into book commands.
//! * [`tape`]: the `.lob` binary tape, a header plus fixed 48-byte records that
//!   replay without any state.
//! * [`OwnedTapeReader`]: a tape file read into memory. The default choice.
//! * [`MmapTapeReader`]: a tape file mapped into memory, for files that are known
//!   not to change.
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
//! // Synthetic tapes hold orders to be matched. Tapes converted from ITCH hold
//! // venue deltas instead, which go to `apply_delta`; see `TapeFlow` and
//! // `TapeEvent::Replaced`.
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
mod owned;
mod synthetic;
pub mod tape;

pub use convert::{convert_itch_to_tape, ConvertError};
pub use feeder::TapeFeeder;
pub use itch::{Frames, ItchBody, ItchMessage, ParseError, Security, Symbol, SystemEventCode};
pub use mmap::MmapTapeReader;
pub use normalize::{ItchConfig, ItchNormalizer, Normalized, ParseStats, SymbolFilter};
pub use owned::{read_regular_file, OwnedTapeReader};
pub use synthetic::{SyntheticConfig, SyntheticConfigError, SyntheticFeed};
pub use tape::{
    LobRecord, TapeError, TapeEvent, TapeFlow, TapeHeader, TapeIter, TapeMeta, TapeView,
    TapeWriter, TradeMark,
};
