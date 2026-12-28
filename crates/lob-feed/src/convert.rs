//! ITCH session to `.lob` tape.

#![forbid(unsafe_code)]

use std::fmt;
use std::io::{Seek, Write};

use crate::itch::{Frames, ParseError};
use crate::normalize::{ItchConfig, ItchNormalizer, ParseStats};
use crate::tape::{TapeError, TapeMeta, TapeWriter};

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
    /// The output could not be written.
    Tape(TapeError),
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "invalid configuration: {error}"),
            Self::Parse { offset, error } => {
                write!(f, "invalid ITCH message at byte {offset}: {error}")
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
/// end. The header records the tick size and the configured symbol.
///
/// # Errors
/// Stops at the first problem. Whatever was written by then is an unfinished
/// tape that readers refuse.
pub fn convert_itch_to_tape<W: Write + Seek>(
    itch: &[u8],
    config: &ItchConfig,
    out: W,
) -> Result<ParseStats, ConvertError> {
    let mut normalizer = ItchNormalizer::new(*config).map_err(ConvertError::Config)?;
    let meta = TapeMeta {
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
    writer.finish()?;
    Ok(normalizer.stats())
}
