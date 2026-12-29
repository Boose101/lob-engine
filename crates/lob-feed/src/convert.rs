//! ITCH session to `.lob` tape.

#![forbid(unsafe_code)]

use std::fmt;
use std::io::{Seek, Write};

use crate::itch::{Frames, ParseError, Symbol};
use crate::normalize::{ItchConfig, ItchNormalizer, ParseStats};
use crate::tape::{TapeError, TapeMeta, TapeWriter, FLAG_VENUE_DELTAS};

/// One ITCH price unit, $0.0001, in units of 10⁻⁹ dollars.
const PRICE4_NANOS: u64 = 100_000;

/// Why [`convert_itch_to_tape`] failed.
#[derive(Debug)]
pub enum ConvertError {
    /// The configuration is invalid; nothing was written.
    Config(ParseError),
    /// The input is invalid.
    Parse {
        /// Offset in the input of the length prefix of the offending message.
        offset: usize,
        /// What is wrong with it.
        error: ParseError,
    },
    /// The input ended without a Stock Directory entry for the configured
    /// ticker, so nothing in it could be selected.
    SymbolNotFound(Symbol),
    /// The output could not be written.
    Tape(TapeError),
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "invalid configuration: {error}"),
            Self::Parse {
                offset,
                error:
                    error @ (ParseError::MultipleSymbols { .. } | ParseError::SymbolMismatch { .. }),
            } => write!(f, "unsuitable ITCH input at byte {offset}: {error}"),
            Self::Parse { offset, error } => {
                write!(f, "invalid ITCH message at byte {offset}: {error}")
            }
            Self::SymbolNotFound(symbol) => {
                write!(f, "symbol {symbol} is not in the input's stock directory")
            }
            Self::Tape(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ConvertError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) | Self::Parse { error, .. } => Some(error),
            Self::Tape(error) => Some(error),
            Self::SymbolNotFound(_) => None,
        }
    }
}

impl From<TapeError> for ConvertError {
    fn from(error: TapeError) -> Self {
        Self::Tape(error)
    }
}

/// Converts length-prefixed ITCH 5.0 messages (see [`Frames`]) to a tape.
///
/// The tape starts at the current position of `out`, which should be buffered:
/// for a file, pass a [`BufWriter`](std::io::BufWriter). It is flushed at the
/// end. The header records the tick size, the symbol, and that the commands are
/// [`TapeFlow::VenueDeltas`](crate::TapeFlow::VenueDeltas).
///
/// With a configured symbol, its orders are kept and all others filtered out.
/// Without one, the input must be about a single security. The tape is then the
/// same as if that had been configured, provided that its Stock Directory entry
/// precedes its orders, as in every complete session. If there is no entry at
/// all, the tape has no symbol, even if the orders name one.
///
/// # Errors
/// Stops at the first problem, among them a second security if no symbol is
/// configured ([`ParseError::MultipleSymbols`]), or another ticker under the
/// configured one's locate code ([`ParseError::SymbolMismatch`]). A configured symbol that the
/// Stock Directory never mentions is an error at the end, instead of an empty
/// tape: most likely it is misspelt. Whatever was written by then is an
/// unfinished tape that readers refuse.
pub fn convert_itch_to_tape<W: Write + Seek>(
    itch: &[u8],
    config: &ItchConfig,
    out: W,
) -> Result<ParseStats, ConvertError> {
    let mut normalizer = ItchNormalizer::new(*config).map_err(ConvertError::Config)?;
    let meta = TapeMeta {
        flags: FLAG_VENUE_DELTAS,
        tick_size_nanos: PRICE4_NANOS * u64::from(config.tick_divisor),
        symbol: config.symbol.unwrap_or_default(),
        ..TapeMeta::default()
    };
    let mut writer = TapeWriter::new(out, meta)?;
    let mut frames = Frames::new(itch);
    loop {
        let offset = frames.offset();
        let Some(frame) = frames.next() else { break };
        let events = frame
            .and_then(|payload| normalizer.process(payload))
            .map_err(|error| ConvertError::Parse { offset, error })?;
        for event in events {
            writer.write_event(event)?;
        }
    }
    match (config.symbol, normalizer.security()) {
        (Some(symbol), None) => return Err(ConvertError::SymbolNotFound(symbol)),
        (None, Some(security)) => writer.set_symbol(security.symbol),
        _ => {}
    }
    writer.finish()?;
    Ok(normalizer.stats())
}
