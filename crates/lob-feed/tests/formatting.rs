//! Display and Debug text of the feed types, and the sources of wrapped errors.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use lob_core::*;
use lob_feed::*;

/// A path in a private temporary directory of its own, which is deleted on drop.
struct TempPath(PathBuf);

impl TempPath {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let unique = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("lob-feed-formatting-{}-{unique}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(&dir).unwrap();
        Self(dir.join("tape.lob"))
    }
}

impl AsRef<Path> for TempPath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_dir(self.0.parent().unwrap());
    }
}

fn write_tape(path: &TempPath) {
    let mut writer = TapeWriter::create(path, TapeMeta::default()).unwrap();
    writer
        .write_event(TapeEvent::Command {
            timestamp: Timestamp(1),
            command: Command::Add(NewOrder {
                order_id: OrderId(1),
                trader_id: TraderId(1),
                side: Side::Bid,
                price: Price(100),
                qty: Qty(1),
                tif: TimeInForce::Gtc,
                stp: StpMode::None,
                timestamp: Timestamp(1),
            }),
        })
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn synthetic_config_errors_have_display_text() {
    use SyntheticConfigError::*;
    for error in [
        ZeroSpread,
        BasePriceOutOfRange,
        TargetRestingOutOfRange,
        InvalidWeights,
    ] {
        assert!(!error.to_string().is_empty(), "{error:?}");
    }
}

#[test]
fn synthetic_feed_has_debug_text() {
    let feed = SyntheticFeed::new(SyntheticConfig {
        count: 10,
        ..SyntheticConfig::default()
    })
    .unwrap();
    let text = format!("{feed:?}");
    assert!(text.starts_with("SyntheticFeed"), "{text}");
}

#[test]
fn tape_readers_have_debug_text() {
    let path = TempPath::new();
    write_tape(&path);
    let owned = OwnedTapeReader::open(&path).unwrap();
    let text = format!("{owned:?}");
    assert!(text.starts_with("OwnedTapeReader"), "{text}");
    // SAFETY: the file belongs to this test, is in a directory only this test
    // can enter, and is not written while it is mapped.
    let mapped = unsafe { MmapTapeReader::open(&path) }.unwrap();
    let text = format!("{mapped:?}");
    assert!(text.starts_with("MmapTapeReader"), "{text}");
}

#[test]
fn wrapped_errors_report_their_source() {
    let io_error = TapeError::Io(std::io::Error::other("disk"));
    assert!(io_error.source().is_some());

    let converted = ConvertError::from(TapeError::Io(std::io::Error::other("disk")));
    assert!(converted.source().is_some());
    let parsed = ConvertError::Config(ParseError::InvalidTickDivisor);
    assert!(parsed.source().is_some());
}
