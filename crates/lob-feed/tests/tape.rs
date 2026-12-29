//! `.lob` tapes, the readers of tape files and the ring feeder.

use std::io::{self, Cursor, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use lob_core::*;
use lob_feed::tape::{
    AUX_PRINTABLE, AUX_REPLACED, FLAG_VENUE_DELTAS, HEADER_SIZE, KIND_ADD, KIND_CANCEL, RECORD_SIZE,
};
use lob_feed::*;
use proptest::prelude::*;

/// A path in a private temporary directory of its own, which is deleted on drop.
struct TempPath(PathBuf);

impl TempPath {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let unique = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("lob-feed-test-{}-{unique}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        // Fails if it exists, so whatever is inside was put there by this test.
        builder.create(&dir).unwrap();
        Self(dir.join("tape.lob"))
    }

    fn with(bytes: &[u8]) -> Self {
        let path = Self::new();
        std::fs::write(&path.0, bytes).unwrap();
        path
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

fn command(ts: u64, command: Command) -> TapeEvent {
    TapeEvent::Command {
        timestamp: Timestamp(ts),
        command,
    }
}

/// One event of every kind.
fn sample() -> Vec<TapeEvent> {
    vec![
        TapeEvent::SystemEvent {
            timestamp: Timestamp(1),
            code: SystemEventCode::StartOfMessages,
        },
        command(
            2,
            Command::Add(NewOrder {
                order_id: OrderId(u64::MAX),
                trader_id: TraderId(0xDEAD_BEEF),
                side: Side::Ask,
                price: Price(-5),
                qty: Qty(1 << 40),
                tif: TimeInForce::PostOnly,
                stp: StpMode::CancelBoth,
                timestamp: Timestamp(2),
            }),
        ),
        TapeEvent::TradeMark(TradeMark {
            timestamp: Timestamp(3),
            order_id: OrderId(u64::MAX),
            maker_side: Side::Ask,
            price: Price(-6),
            qty: Qty(7),
            printable: true,
        }),
        command(
            3,
            Command::Modify {
                order_id: OrderId(u64::MAX),
                new_price: Price(-5),
                new_qty: Qty(9),
                timestamp: Timestamp(3),
            },
        ),
        command(
            4,
            Command::Cancel {
                order_id: OrderId(u64::MAX),
            },
        ),
    ]
}

const META: TapeMeta = TapeMeta {
    flags: 0x0102,
    tick_size_nanos: 10_000_000,
    symbol: Symbol(*b"AAPL    "),
    seed: 42,
};

fn write(events: &[TapeEvent]) -> Vec<u8> {
    let mut writer = TapeWriter::new(Cursor::new(Vec::new()), META).unwrap();
    for &event in events {
        writer.write_event(event).unwrap();
    }
    assert_eq!(writer.records_written(), events.len() as u64);
    writer.finish().unwrap().into_inner()
}

/// Maps a file of this test.
fn map(path: impl AsRef<Path>) -> Result<MmapTapeReader, TapeError> {
    // SAFETY: only paths of a `TempPath` are passed in. Those files are in a
    // directory that a single test has created and only its user can enter, and
    // the test is done writing by now and at most unlinks them.
    unsafe { MmapTapeReader::open(path) }
}

/// The error for opening `bytes`, checked to be the same from memory and disk.
fn open_error(bytes: &[u8]) -> TapeError {
    let error = TapeView::from_bytes(bytes).unwrap_err();
    let mapped = map(TempPath::with(bytes)).unwrap_err();
    assert_eq!(format!("{error:?}"), format!("{mapped:?}"));
    let owned = OwnedTapeReader::open(TempPath::with(bytes)).unwrap_err();
    assert_eq!(format!("{error:?}"), format!("{owned:?}"));
    error
}

#[test]
fn golden_bytes() {
    let bytes = write(&sample()[1..2]);
    #[rustfmt::skip]
    let expected = [
        // Header
        b'L', b'O', b'B', b'T', b'A', b'P', b'E', 0,
        2, 0, 2, 1, 48, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
        0x80, 0x96, 0x98, 0, 0, 0, 0, 0,
        b'A', b'A', b'P', b'L', b' ', b' ', b' ', b' ',
        42, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        // Record
        2, 0, 0, 0, 0, 0, 0, 0,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFB, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0, 0, 0, 0, 0, 1, 0, 0,
        0xEF, 0xBE, 0xAD, 0xDE, 0, 1, 3, 3,
        0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(bytes, expected);
}

#[test]
fn round_trip_through_a_mapped_file() {
    let path = TempPath::new();
    let mut writer = TapeWriter::create(&path, META).unwrap();
    for event in sample() {
        writer.write_event(event).unwrap();
    }
    writer.finish().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), write(&sample()));

    let reader = map(&path).unwrap();
    assert_eq!((reader.len(), reader.is_empty()), (5, false));
    assert_eq!(reader.header().meta(), META);
    assert_eq!(reader.header().record_count(), 5);
    let events: Vec<_> = reader.iter().map(Result::unwrap).collect();
    assert_eq!(events, sample());
    assert_eq!(reader.iter().len(), 5);
    assert_eq!((&reader).into_iter().count(), 5);
    for (i, event) in sample().into_iter().enumerate() {
        assert_eq!(reader.get(i).unwrap().unwrap(), event);
    }
    for past_end in [5, 6, usize::MAX] {
        assert!(reader.get(past_end).is_none());
    }
    let commands = events.iter().filter_map(TapeEvent::command).count();
    assert_eq!(commands, 3);
}

#[test]
fn empty_tape_is_valid() {
    let reader = map(TempPath::with(&write(&[]))).unwrap();
    assert!(reader.is_empty());
    assert!(reader.iter().next().is_none());
    assert!(reader.get(0).is_none());
}

#[test]
fn missing_file_is_an_io_error() {
    let result = map(TempPath::new());
    assert!(matches!(result, Err(TapeError::Io(_))));
    let result = OwnedTapeReader::open(TempPath::new());
    assert!(matches!(result, Err(TapeError::Io(_))));
}

#[test]
fn owned_reader_has_the_interface_of_the_mapped_one() {
    let path = TempPath::with(&write(&sample()));
    let (owned, mapped) = (OwnedTapeReader::open(&path).unwrap(), map(&path).unwrap());
    assert_eq!(owned.header(), mapped.header());
    assert_eq!((owned.len(), owned.is_empty()), (5, false));
    assert_eq!(owned.view().len(), 5);
    let events: Vec<_> = owned.iter().map(Result::unwrap).collect();
    assert_eq!(events, sample());
    assert_eq!((&owned).into_iter().count(), 5);
    for (i, event) in sample().into_iter().enumerate() {
        assert_eq!(owned.get(i).unwrap().unwrap(), event);
    }
    assert!(owned.get(5).is_none() && owned.get(usize::MAX).is_none());
    let empty = OwnedTapeReader::from_bytes(write(&[])).unwrap();
    assert!(empty.is_empty() && empty.iter().next().is_none());
}

#[test]
fn owned_reader_survives_changes_to_the_file() {
    let path = TempPath::with(&write(&sample()));
    let reader = OwnedTapeReader::open(&path).unwrap();
    // In place, so that a mapping would see it.
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    file.set_len(0).unwrap();
    let events: Vec<_> = reader.iter().map(Result::unwrap).collect();
    assert_eq!(events, sample());
    file.set_len(4096).unwrap();
    assert_eq!(reader.len(), 5);
    assert_eq!(reader.get(4).unwrap().unwrap(), sample()[4]);
}

#[test]
fn owned_reader_checks_the_header_before_it_allocates() {
    let sparse = |head: &[u8]| {
        let path = TempPath::with(head);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        // More than can be allocated. Not all file systems have such files.
        file.set_len(1 << 43).ok().map(|()| path)
    };
    if let Some(path) = sparse(b"not a tape") {
        let error = OwnedTapeReader::open(&path).unwrap_err();
        assert!(matches!(error, TapeError::BadMagic(_)));
    }
    if let Some(path) = sparse(&write(&sample())) {
        let error = OwnedTapeReader::open(&path).unwrap_err();
        assert!(matches!(
            error,
            TapeError::LengthMismatch { expected: 304, .. }
        ));
    }
}

#[test]
fn only_regular_files_are_read() {
    use std::io::ErrorKind;
    let path = TempPath::with(b"content");
    assert_eq!(read_regular_file(&path).unwrap(), b"content");
    let mut others = vec![(path.0.parent().unwrap(), ErrorKind::IsADirectory)];
    let endless = Path::new("/dev/zero");
    if endless.exists() {
        others.push((endless, ErrorKind::InvalidInput));
    }
    for (path, kind) in others {
        assert_eq!(read_regular_file(path).unwrap_err().kind(), kind);
        let error = OwnedTapeReader::open(path).unwrap_err();
        assert!(matches!(error, TapeError::Io(e) if e.kind() == kind));
    }
}

#[test]
fn owned_reader_takes_over_a_vector_without_copying() {
    let mut bytes = write(&sample());
    bytes.reserve(4096);
    let start = bytes.as_ptr();
    let reader = OwnedTapeReader::from_bytes(bytes).unwrap();
    // `TapeView` borrows the same bytes; the header comes first.
    let first = reader.view();
    assert_eq!(first.as_bytes().as_ptr(), start.wrapping_add(HEADER_SIZE));
}

#[test]
fn flow_is_recorded_in_the_header() {
    for (flags, flow) in [
        (0, TapeFlow::Orders),
        (0x0102, TapeFlow::Orders), // Reserved bits do not matter.
        (FLAG_VENUE_DELTAS, TapeFlow::VenueDeltas),
        (0x0103, TapeFlow::VenueDeltas),
    ] {
        let meta = TapeMeta { flags, ..META };
        let writer = TapeWriter::new(Cursor::new(Vec::new()), meta).unwrap();
        let bytes = writer.finish().unwrap().into_inner();
        let view = TapeView::from_bytes(&bytes).unwrap();
        assert_eq!((meta.flow(), view.flow()), (flow, flow));
        assert_eq!(view.iter().flow(), flow);
        assert_eq!(TapeFeeder::new(view).flow(), flow);
        assert_eq!(view.header().meta(), meta);
    }
}

#[test]
fn version_1_is_refused_with_advice() {
    // Neither value of the flag makes the version acceptable.
    for flags in [0, FLAG_VENUE_DELTAS] {
        let meta = TapeMeta { flags, ..META };
        let mut bytes = TapeHeader::new(meta, 0).to_bytes();
        assert_eq!(bytes[8..10], [2, 0]);
        bytes[8] = 1;
        let error = open_error(&bytes);
        assert!(matches!(error, TapeError::UnsupportedVersion(1)));
        let text = error.to_string();
        assert!(text.contains("predates the flow flag"), "{text}");
        assert!(text.contains("convert it again from ITCH"), "{text}");
    }
}

#[test]
fn replacements_are_marked_cancels() {
    let replaced = TapeEvent::Replaced {
        timestamp: Timestamp(5),
        order_id: OrderId(7),
    };
    let record = LobRecord::from(replaced);
    assert_eq!((record.kind, record.aux_flags), (KIND_CANCEL, AUX_REPLACED));
    assert_eq!(record.event().unwrap(), replaced);
    assert_eq!(replaced.timestamp(), Timestamp(5));
    let order_id = OrderId(7);
    assert_eq!(replaced.command(), Some(Command::Cancel { order_id }));
    // Reserved bits do not make a replacement.
    let mut plain = record;
    plain.aux_flags = !AUX_REPLACED;
    assert_eq!(
        plain.event().unwrap(),
        command(5, Command::Cancel { order_id })
    );
}

/// Passes on one byte per write, and fails for good after `left` operations.
struct Failing {
    out: Cursor<Vec<u8>>,
    left: usize,
}

impl Failing {
    fn operate(&mut self) -> io::Result<()> {
        self.left = self
            .left
            .checked_sub(1)
            .ok_or(io::Error::other("injected"))?;
        Ok(())
    }
}

impl Write for Failing {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.operate()?;
        self.out.write(&buf[..buf.len().min(1)])
    }

    fn flush(&mut self) -> io::Result<()> {
        self.operate()
    }
}

impl Seek for Failing {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.operate()?;
        self.out.seek(to)
    }
}

/// Wherever writing fails, the output is not a tape until the count is complete.
#[test]
fn a_failed_finish_leaves_no_valid_tape() {
    let run = |left| {
        let mut bytes = Vec::new();
        let mut out = Failing {
            out: Cursor::new(Vec::new()),
            left,
        };
        let result = (|| {
            let mut writer = TapeWriter::new(&mut out, TapeMeta::default())?;
            for event in sample() {
                writer.write_event(event)?;
            }
            writer.set_symbol(META.symbol);
            writer.finish().map(|_| ())
        })();
        bytes.append(out.out.get_mut());
        (result.is_ok(), out.left, bytes)
    };
    let (finished, left, _) = run(10_000);
    assert!(finished);
    let operations = 10_000 - left;
    // What comes after the last byte of the count: a flush and a seek.
    let committed = operations - 2;
    for limit in 0..=operations {
        let (finished, _, bytes) = run(limit);
        assert_eq!(finished, limit == operations);
        let view = TapeView::from_bytes(&bytes);
        assert_eq!(view.is_ok(), limit >= committed, "{limit} of {operations}");
        if let Ok(view) = view {
            // If it can be read, it is complete.
            assert_eq!(view.header().meta().symbol, META.symbol);
            assert_eq!(view.len(), sample().len());
        }
    }
}

#[test]
fn symbol_can_be_set_late() {
    let mut writer = TapeWriter::new(Cursor::new(Vec::new()), TapeMeta::default()).unwrap();
    writer.write_event(sample()[1]).unwrap();
    writer.set_symbol(META.symbol);
    let bytes = writer.finish().unwrap().into_inner();
    let view = TapeView::from_bytes(&bytes).unwrap();
    assert_eq!(view.header().meta().symbol, META.symbol);
    assert_eq!(view.get(0).unwrap().unwrap(), sample()[1]);
}

#[test]
fn corrupted_headers_are_refused() {
    let good = write(&sample());
    let with = |at: usize, patch: &[u8]| {
        let mut bytes = good.clone();
        bytes[at..at + patch.len()].copy_from_slice(patch);
        open_error(&bytes)
    };
    assert!(matches!(with(7, b"!"), TapeError::BadMagic(m) if &m == b"LOBTAPE!"));
    for version in [0u16, 1, 3] {
        let error = with(8, &version.to_le_bytes());
        assert!(matches!(error, TapeError::UnsupportedVersion(v) if v == version));
    }
    for size in [0u32, 47, 64] {
        let error = with(12, &size.to_le_bytes());
        assert!(matches!(error, TapeError::BadRecordSize(s) if s == size));
    }
    for count in [0u64, 4, 6] {
        let error = with(16, &count.to_le_bytes());
        assert!(matches!(
            error,
            TapeError::LengthMismatch { expected, actual: 304 } if expected == 64 + 48 * count
        ));
    }
}

#[test]
fn record_counts_cannot_wrap_around() {
    let mut bytes = write(&sample());
    let max_mul = u64::MAX / 48;
    // 48 * 2^60 is 0 modulo 2^64, so with wrapping arithmetic the second count
    // would pass for 5 records.
    let mul_overflows = [max_mul + 1, (1 << 60) + 5, u64::MAX];
    // 48 * max_mul is u64::MAX - 15: only adding the header overflows.
    for count in mul_overflows.into_iter().chain([max_mul, max_mul - 1]) {
        bytes[16..24].copy_from_slice(&count.to_le_bytes());
        let error = open_error(&bytes);
        assert!(matches!(error, TapeError::RecordCountOverflow(c) if c == count));
    }
    bytes[16..24].copy_from_slice(&(max_mul - 2).to_le_bytes());
    assert!(matches!(
        open_error(&bytes),
        TapeError::LengthMismatch { .. }
    ));
}

#[test]
fn any_change_of_length_is_refused() {
    let good = write(&sample()[..2]);
    for len in 0..good.len() {
        match TapeView::from_bytes(&good[..len]).unwrap_err() {
            TapeError::TruncatedHeader { len: l } => assert!(l == len && len < HEADER_SIZE),
            TapeError::LengthMismatch { expected, actual } => {
                assert!(len >= HEADER_SIZE);
                assert_eq!((expected, actual), (good.len() as u64, len as u64));
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    for len in [0, 63, 64, good.len() - 1] {
        open_error(&good[..len]);
    }
    let longer = [&good[..], &[0]].concat();
    assert!(matches!(
        open_error(&longer),
        TapeError::LengthMismatch { .. }
    ));
}

#[test]
fn unfinished_tapes_are_refused() {
    let path = TempPath::new();
    let mut writer = TapeWriter::create(&path, META).unwrap();
    writer.write_event(sample()[0]).unwrap();
    drop(writer);
    let result = map(&path);
    assert!(matches!(result, Err(TapeError::RecordCountOverflow(_))));
}

#[test]
fn invalid_discriminants_are_refused_individually() {
    let good = write(&sample());
    let check = |record: usize, field: usize, value: u8| {
        let mut bytes = good.clone();
        bytes[HEADER_SIZE + record * RECORD_SIZE + field] = value;
        let reader = map(TempPath::with(&bytes)).unwrap();
        let mut results: Vec<_> = reader.iter().collect();
        assert_eq!(results.len(), 5);
        let error = results.remove(record).unwrap_err();
        // The records around the bad one are still readable.
        assert!(results.iter().all(Result::is_ok));
        error
    };
    for record in 0..5 {
        for value in [5, 255] {
            assert!(matches!(check(record, 36, value), TapeError::InvalidKind(v) if v == value));
        }
        for value in [2, 255] {
            assert!(matches!(check(record, 37, value), TapeError::InvalidSide(v) if v == value));
        }
        for value in [4, 255] {
            assert!(matches!(check(record, 38, value), TapeError::InvalidTif(v) if v == value));
            assert!(matches!(check(record, 39, value), TapeError::InvalidStp(v) if v == value));
        }
    }
    assert!(matches!(check(0, 40, 0), TapeError::InvalidEventCode(0)));
}

#[test]
fn feeder_resumes_after_a_full_ring() {
    let cancel = |id| {
        command(
            id,
            Command::Cancel {
                order_id: OrderId(id),
            },
        )
    };
    let mark = sample()[2];
    let events = [mark, cancel(1), cancel(2), mark, cancel(3), mark];
    let bytes = write(&events);
    let (mut tx, mut rx) = lob_ring::channel(2);
    let mut feeder = TapeFeeder::new(TapeView::from_bytes(&bytes).unwrap());

    assert_eq!(feeder.feed(&mut tx).unwrap(), 2);
    // Passed the mark, waiting at the third command.
    assert_eq!((feeder.position(), feeder.is_done()), (4, false));
    assert_eq!(feeder.feed(&mut tx).unwrap(), 0);
    let id = |id| {
        Some(Command::Cancel {
            order_id: OrderId(id),
        })
    };
    assert_eq!(rx.try_pop(), id(1));
    assert_eq!(feeder.feed(&mut tx).unwrap(), 1);
    assert!(feeder.is_done());
    assert_eq!(feeder.feed(&mut tx).unwrap(), 0);
    assert_eq!(
        [rx.try_pop(), rx.try_pop(), rx.try_pop()],
        [id(2), id(3), None]
    );
}

#[test]
fn feeder_stops_at_an_invalid_record() {
    let mut bytes = write(&sample());
    bytes[HEADER_SIZE + 3 * RECORD_SIZE + 36] = 9;
    let (mut tx, mut rx) = lob_ring::channel(8);
    let mut feeder = TapeFeeder::new(TapeView::from_bytes(&bytes).unwrap());
    for _ in 0..2 {
        assert!(matches!(
            feeder.feed(&mut tx),
            Err(TapeError::InvalidKind(9))
        ));
        assert_eq!(feeder.position(), 3);
    }
    assert!(matches!(rx.try_pop(), Some(Command::Add(_))));
    assert_eq!(rx.try_pop(), None);
}

#[test]
fn feeder_delivers_across_threads() {
    let config = SyntheticConfig {
        target_resting: 100,
        count: 20_000,
        ..SyntheticConfig::default()
    };
    let path = TempPath::new();
    let mut writer = TapeWriter::create(&path, TapeMeta::default()).unwrap();
    for record in SyntheticFeed::new(config).unwrap() {
        writer.write_record(&record).unwrap();
    }
    writer.finish().unwrap();
    let reader = map(&path).unwrap();
    let (mut tx, mut rx) = lob_ring::channel(64);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut feeder = TapeFeeder::new(reader.view());
            while !feeder.is_done() {
                if feeder.feed(&mut tx).unwrap() == 0 {
                    std::thread::yield_now();
                }
            }
        });
        for expected in &reader {
            let received = loop {
                match rx.try_pop() {
                    Some(command) => break command,
                    None => std::thread::yield_now(),
                }
            };
            assert_eq!(Some(received), expected.unwrap().command());
        }
    });
    assert_eq!(rx.try_pop(), None);
}

proptest! {
    #[test]
    fn records_decode_exactly_or_not_at_all(
        raw in prop::array::uniform32(any::<u8>()),
        trader: u32,
        (kind, side, tif, stp) in (0u8..7, 0u8..3, 0u8..5, 0u8..5),
        aux: u8,
        pad: [u8; 7],
    ) {
        let mut bytes = [0; RECORD_SIZE];
        bytes[..32].copy_from_slice(&raw);
        bytes[32..36].copy_from_slice(&trader.to_le_bytes());
        bytes[36..41].copy_from_slice(&[kind, side, tif, stp, aux]);
        bytes[41..].copy_from_slice(&pad);
        let record = LobRecord::from_bytes(&bytes);
        prop_assert_eq!(&record.to_bytes()[..41], &bytes[..41]);
        prop_assert_eq!(&record.to_bytes()[41..], &[0; 7]);

        match record.event() {
            Ok(event) => {
                prop_assert!(kind <= 4 && side <= 1 && tif <= 3 && stp <= 3);
                let encoded = LobRecord::from(event);
                prop_assert_eq!(encoded.event().unwrap(), event);
                prop_assert_eq!((encoded.kind, encoded.timestamp_ns), (kind, record.timestamp_ns));
                if kind == KIND_ADD {
                    prop_assert_eq!(&encoded.to_bytes()[..40], &bytes[..40]);
                }
                if let TapeEvent::TradeMark(mark) = event {
                    prop_assert_eq!(mark.printable, aux & AUX_PRINTABLE != 0);
                }
            }
            Err(TapeError::InvalidKind(v)) => prop_assert!(v == kind && kind > 4),
            Err(TapeError::InvalidSide(v)) => prop_assert!(v == side && side > 1),
            Err(TapeError::InvalidTif(v)) => prop_assert!(v == tif && tif > 3),
            Err(TapeError::InvalidStp(v)) => prop_assert!(v == stp && stp > 3),
            Err(TapeError::InvalidEventCode(v)) => {
                prop_assert!(v == aux && kind == 4 && !b"OSQMEC".contains(&aux));
            }
            Err(other) => prop_assert!(false, "unexpected {:?}", other),
        }
    }

    #[test]
    fn arbitrary_tapes_never_panic(
        mut bytes in prop::collection::vec(any::<u8>(), 0..400),
        plausible: bool,
    ) {
        if plausible && bytes.len() >= HEADER_SIZE {
            let records = (bytes.len() - HEADER_SIZE) / RECORD_SIZE;
            bytes.truncate(HEADER_SIZE + records * RECORD_SIZE);
            let header = TapeHeader::new(META, records as u64);
            bytes[..HEADER_SIZE].copy_from_slice(&header.to_bytes());
            prop_assert_eq!(TapeView::from_bytes(&bytes).unwrap().iter().count(), records);
        } else {
            let _ = TapeView::from_bytes(&bytes);
        }
    }
}
