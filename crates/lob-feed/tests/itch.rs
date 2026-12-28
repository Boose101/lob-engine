//! ITCH 5.0 parsing, normalization and conversion, through the public API only.

use std::io::Cursor;

use lob_core::*;
use lob_feed::*;
use proptest::prelude::*;

/// 0x1F1A_CED6_3C2A ns after midnight; every byte is different.
const TS_BYTES: [u8; 6] = [0x1F, 0x1A, 0xCE, 0xD6, 0x3C, 0x2A];
const TS: Timestamp = Timestamp(0x1F1A_CED6_3C2A);
const LOCATE: u16 = 0x1234;

/// Every message type outside the parser's scope, with its specified length.
const SKIPPED: [(u8, usize); 14] = [
    (b'H', 25),
    (b'Y', 20),
    (b'L', 26),
    (b'V', 35),
    (b'W', 12),
    (b'K', 28),
    (b'J', 35),
    (b'h', 21),
    (b'P', 44),
    (b'Q', 40),
    (b'B', 19),
    (b'I', 50),
    (b'N', 20),
    (b'O', 48),
];
const IN_SCOPE: [(u8, usize); 9] = [
    (b'S', 12),
    (b'R', 39),
    (b'A', 36),
    (b'F', 40),
    (b'E', 31),
    (b'C', 36),
    (b'X', 23),
    (b'D', 19),
    (b'U', 35),
];

fn spec_len(msg_type: u8) -> Option<usize> {
    let mut all = IN_SCOPE.iter().chain(&SKIPPED);
    all.find(|(t, _)| *t == msg_type).map(|&(_, len)| len)
}

/// Common 11-byte prefix, then the given fields.
fn message(msg_type: u8, locate: u16, fields: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![msg_type];
    out.extend(locate.to_be_bytes());
    out.extend([0xAB, 0xCD]);
    out.extend(TS_BYTES);
    out.extend(fields.concat());
    out
}

fn add(order_ref: u64, side: u8, shares: u32, price4: u32) -> Vec<u8> {
    let (r, s, p) = (
        order_ref.to_be_bytes(),
        shares.to_be_bytes(),
        price4.to_be_bytes(),
    );
    message(b'A', LOCATE, &[&r, &[side], &s, b"AAPL    ", &p])
}

fn executed(order_ref: u64, shares: u32) -> Vec<u8> {
    let (r, s) = (order_ref.to_be_bytes(), shares.to_be_bytes());
    message(b'E', LOCATE, &[&r, &s, &99u64.to_be_bytes()])
}

fn executed_at(order_ref: u64, shares: u32, printable: u8, price4: u32) -> Vec<u8> {
    let (r, s, p) = (
        order_ref.to_be_bytes(),
        shares.to_be_bytes(),
        price4.to_be_bytes(),
    );
    let fields: [&[u8]; 5] = [&r, &s, &99u64.to_be_bytes(), &[printable], &p];
    message(b'C', LOCATE, &fields)
}

fn reduce(order_ref: u64, shares: u32) -> Vec<u8> {
    let (r, s) = (order_ref.to_be_bytes(), shares.to_be_bytes());
    message(b'X', LOCATE, &[&r, &s])
}

fn delete(order_ref: u64) -> Vec<u8> {
    message(b'D', LOCATE, &[&order_ref.to_be_bytes()])
}

fn replace(orig: u64, new: u64, shares: u32, price4: u32) -> Vec<u8> {
    let (o, n) = (orig.to_be_bytes(), new.to_be_bytes());
    let (s, p) = (shares.to_be_bytes(), price4.to_be_bytes());
    message(b'U', LOCATE, &[&o, &n, &s, &p])
}

fn directory(locate: u16, symbol: &[u8; 8]) -> Vec<u8> {
    let rest: [&[u8]; 3] = [symbol, b"QN", &100u32.to_be_bytes()];
    let tail: &[u8] = b"NCZ PNN1N\0\0\0\0N";
    let mut out = message(b'R', locate, &rest);
    out.extend(tail);
    out
}

fn system(code: u8) -> Vec<u8> {
    message(b'S', 0, &[&[code]])
}

fn skipped(msg_type: u8, len: usize) -> Vec<u8> {
    let mut out = message(msg_type, LOCATE, &[]);
    out.resize(len, 0xFF);
    out
}

fn framed(messages: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for message in messages {
        out.extend((message.len() as u16).to_be_bytes());
        out.extend(message);
    }
    out
}

fn normalizer(config: ItchConfig) -> ItchNormalizer {
    ItchNormalizer::new(config).unwrap()
}

fn events(n: &mut ItchNormalizer, message: &[u8]) -> Vec<TapeEvent> {
    n.process(message).unwrap().into_iter().collect()
}

fn add_event(id: u64, side: Side, qty: u64, price: i64) -> TapeEvent {
    TapeEvent::Command {
        timestamp: TS,
        command: Command::Add(NewOrder {
            order_id: OrderId(id),
            trader_id: TraderId(0),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp: TS,
        }),
    }
}

fn cancel_event(id: u64) -> TapeEvent {
    TapeEvent::Command {
        timestamp: TS,
        command: Command::Cancel {
            order_id: OrderId(id),
        },
    }
}

fn modify_event(id: u64, qty: u64, price: i64) -> TapeEvent {
    TapeEvent::Command {
        timestamp: TS,
        command: Command::Modify {
            order_id: OrderId(id),
            new_price: Price(price),
            new_qty: Qty(qty),
            timestamp: TS,
        },
    }
}

fn mark_event(id: u64, maker_side: Side, qty: u64, price: i64, printable: bool) -> TapeEvent {
    TapeEvent::TradeMark(TradeMark {
        timestamp: TS,
        order_id: OrderId(id),
        maker_side,
        price: Price(price),
        qty: Qty(qty),
        printable,
    })
}

// Decoding

#[test]
fn golden_add_order_from_literal_bytes() {
    #[rustfmt::skip]
    let raw = [
        b'A', 0x12, 0x34, 0xAB, 0xCD,
        0x1F, 0x1A, 0xCE, 0xD6, 0x3C, 0x2A,
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        b'S',
        0x00, 0x00, 0x01, 0x2C,
        b'M', b'S', b'F', b'T', b' ', b' ', b' ', b' ',
        0x00, 0x16, 0xE3, 0x60,
    ];
    assert_eq!(
        ItchMessage::parse(&raw),
        Ok(ItchMessage {
            stock_locate: 0x1234,
            tracking_number: 0xABCD,
            timestamp: TS,
            body: ItchBody::AddOrder {
                order_ref: 0x0102_0304_0506_0708,
                side: Side::Ask,
                shares: 300,
                symbol: Symbol::new("MSFT").unwrap(),
                price4: 1_500_000,
                mpid: None,
            },
        })
    );
}

#[test]
fn every_in_scope_type_decodes() {
    let aapl = Symbol(*b"AAPL    ");
    let mut attributed = add(7, b'B', 100, 1_000_000);
    attributed[0] = b'F';
    attributed.extend(b"GSCO");
    let cases = [
        (
            system(b'Q'),
            ItchBody::SystemEvent {
                code: SystemEventCode::StartOfMarketHours,
            },
        ),
        (
            directory(LOCATE, b"AAPL    "),
            ItchBody::StockDirectory { symbol: aapl },
        ),
        (
            add(7, b'B', 100, 1_000_000),
            ItchBody::AddOrder {
                order_ref: 7,
                side: Side::Bid,
                shares: 100,
                symbol: aapl,
                price4: 1_000_000,
                mpid: None,
            },
        ),
        (
            attributed,
            ItchBody::AddOrder {
                order_ref: 7,
                side: Side::Bid,
                shares: 100,
                symbol: aapl,
                price4: 1_000_000,
                mpid: Some(*b"GSCO"),
            },
        ),
        (
            executed(7, 30),
            ItchBody::OrderExecuted {
                order_ref: 7,
                shares: 30,
                match_number: 99,
            },
        ),
        (
            executed_at(7, 30, b'N', 999_900),
            ItchBody::OrderExecutedWithPrice {
                order_ref: 7,
                shares: 30,
                match_number: 99,
                printable: false,
                price4: 999_900,
            },
        ),
        (
            reduce(7, 5),
            ItchBody::OrderCancel {
                order_ref: 7,
                shares: 5,
            },
        ),
        (delete(7), ItchBody::OrderDelete { order_ref: 7 }),
        (
            replace(7, 8, 50, 1_000_100),
            ItchBody::OrderReplace {
                orig_order_ref: 7,
                new_order_ref: 8,
                shares: 50,
                price4: 1_000_100,
            },
        ),
    ];
    for ((raw, body), (msg_type, len)) in cases.into_iter().zip(IN_SCOPE) {
        assert_eq!((raw[0], raw.len()), (msg_type, len));
        let message = ItchMessage::parse(&raw).unwrap();
        assert_eq!(message.body, body);
        assert_eq!(message.timestamp, TS);
        assert_eq!(message.tracking_number, 0xABCD);
    }
}

#[test]
fn every_other_type_is_skipped() {
    let mut n = normalizer(ItchConfig::default());
    for (msg_type, len) in SKIPPED {
        let raw = skipped(msg_type, len);
        let message = ItchMessage::parse(&raw).unwrap();
        assert_eq!(message.body, ItchBody::Skipped { msg_type });
        assert_eq!(events(&mut n, &raw), []);
    }
    let expected = ParseStats {
        messages: 14,
        skipped: 14,
        ..ParseStats::default()
    };
    assert_eq!(n.stats(), expected);
}

#[test]
fn timestamp_uses_all_48_bits() {
    let mut raw = delete(1);
    raw[5..11].fill(0xFF);
    let message = ItchMessage::parse(&raw).unwrap();
    assert_eq!(message.timestamp, Timestamp((1 << 48) - 1));
}

#[test]
fn undefined_field_values_are_errors() {
    let parse = |raw: Vec<u8>| ItchMessage::parse(&raw).unwrap_err();
    assert_eq!(parse(add(1, b'X', 1, 1)), ParseError::InvalidSide(b'X'));
    assert_eq!(
        parse(executed_at(1, 1, 0, 1)),
        ParseError::InvalidPrintable(0)
    );
    assert_eq!(parse(system(b'Z')), ParseError::InvalidEventCode(b'Z'));
    assert_eq!(parse(Vec::new()), ParseError::EmptyMessage);
}

#[test]
fn symbols() {
    let symbol: Symbol = "BRK.A".parse().unwrap();
    assert_eq!(symbol, Symbol(*b"BRK.A   "));
    assert_eq!(symbol.to_string(), "BRK.A");
    assert_eq!(Symbol::NONE.to_string(), "");
    for bad in ["", "NINECHARS", "A B", "É"] {
        assert_eq!(Symbol::new(bad), Err(ParseError::InvalidSymbol));
    }
}

// Framing

#[test]
fn frames_end_with_the_buffer_or_a_zero_length() {
    let mut buf = framed(&[delete(1), system(b'O')]);
    let expected = [Ok(&buf[2..21]), Ok(&buf[23..35])];
    assert_eq!(Frames::new(&buf).collect::<Vec<_>>(), expected);

    let end = buf.len();
    buf.extend([0, 0, 0xFF]);
    let mut frames = Frames::new(&buf);
    assert_eq!(frames.by_ref().count(), 2);
    assert_eq!(frames.offset(), end + 2);
    assert_eq!(frames.next(), None);
    assert_eq!(Frames::new(&[]).next(), None);
}

#[test]
fn truncated_frames_are_reported_once() {
    let buf = framed(&[delete(1), delete(2)]);
    for (cut, error) in [
        (22, ParseError::TruncatedLength { available: 1 }),
        (
            23,
            ParseError::TruncatedPayload {
                expected: 19,
                available: 0,
            },
        ),
        (
            41,
            ParseError::TruncatedPayload {
                expected: 19,
                available: 18,
            },
        ),
    ] {
        let mut frames = Frames::new(&buf[..cut]);
        assert!(frames.next().unwrap().is_ok());
        assert_eq!(frames.next(), Some(Err(error)));
        assert_eq!(frames.offset(), 21);
        assert_eq!(frames.next(), None);
    }
}

// Normalization

#[test]
fn life_of_an_order() {
    let mut n = normalizer(ItchConfig::default());
    assert_eq!(
        events(&mut n, &add(1, b'B', 100, 5_000)),
        [add_event(1, Side::Bid, 100, 5_000)]
    );
    assert_eq!(events(&mut n, &reduce(1, 10)), [modify_event(1, 90, 5_000)]);
    assert_eq!(
        events(&mut n, &executed(1, 20)),
        [
            mark_event(1, Side::Bid, 20, 5_000, true),
            modify_event(1, 70, 5_000)
        ]
    );
    assert_eq!(
        events(&mut n, &executed_at(1, 30, b'N', 4_900)),
        [
            mark_event(1, Side::Bid, 30, 4_900, false),
            modify_event(1, 40, 5_000)
        ]
    );
    assert_eq!(
        events(&mut n, &replace(1, 2, 60, 5_100)),
        [cancel_event(1), add_event(2, Side::Bid, 60, 5_100)]
    );
    assert_eq!(events(&mut n, &delete(2)), [cancel_event(2)]);
    assert_eq!(n.live_orders(), 0);
    let expected = ParseStats {
        messages: 6,
        commands: 7,
        trade_marks: 2,
        ..ParseStats::default()
    };
    assert_eq!(n.stats(), expected);
}

#[test]
fn taking_all_or_more_cancels() {
    for shares in [100, 101, u32::MAX] {
        let mut n = normalizer(ItchConfig::default());
        for id in 1..=3 {
            n.process(&add(id, b'S', 100, 7)).unwrap();
        }
        let mark = |id| mark_event(id, Side::Ask, u64::from(shares), 7, true);
        assert_eq!(events(&mut n, &reduce(1, shares)), [cancel_event(1)]);
        assert_eq!(
            events(&mut n, &executed(2, shares)),
            [mark(2), cancel_event(2)]
        );
        assert_eq!(
            events(&mut n, &executed_at(3, shares, b'Y', 7)),
            [mark(3), cancel_event(3)]
        );
        assert_eq!(n.live_orders(), 0);
    }
}

#[test]
fn trade_marks_can_be_disabled() {
    let mut n = normalizer(ItchConfig {
        trade_marks: false,
        tick_divisor: 100,
        ..ItchConfig::default()
    });
    n.process(&add(1, b'B', 100, 5_000)).unwrap();
    assert_eq!(events(&mut n, &executed(1, 20)), [modify_event(1, 80, 50)]);
    // The off-tick execution price is not needed, hence not an error.
    assert_eq!(
        events(&mut n, &executed_at(1, 20, b'Y', 4_999)),
        [modify_event(1, 60, 50)]
    );
    assert_eq!(n.stats().trade_marks, 0);
}

#[test]
fn unknown_order_refs_are_counted() {
    let mut n = normalizer(ItchConfig::default());
    for raw in [
        reduce(9, 1),
        executed(9, 1),
        executed_at(9, 1, b'Y', 1),
        delete(9),
        replace(9, 10, 1, 1),
    ] {
        assert_eq!(events(&mut n, &raw), []);
    }
    assert_eq!((n.stats().unknown_order_ref, n.stats().messages), (5, 5));
    assert_eq!(n.live_orders(), 0);
}

#[test]
fn errors_leave_the_state_alone() {
    let mut n = normalizer(ItchConfig {
        tick_divisor: 100,
        ..ItchConfig::default()
    });
    n.process(&add(1, b'B', 100, 5_000)).unwrap();
    n.process(&add(2, b'B', 100, 5_000)).unwrap();
    let before = n.stats();
    let off_tick = |price4| ParseError::PriceNotOnTick {
        price4,
        tick_divisor: 100,
    };
    for (raw, error) in [
        (add(3, b'B', 1, 5_001), off_tick(5_001)),
        (add(0, b'B', 1, 5_000), ParseError::InvalidOrderRef),
        (
            add(3, b'B', 0, 5_000),
            ParseError::ZeroShares { order_ref: 3 },
        ),
        (add(1, b'B', 1, 5_000), ParseError::DuplicateOrderRef(1)),
        (replace(1, 3, 1, 5_099), off_tick(5_099)),
        (replace(1, 0, 1, 5_000), ParseError::InvalidOrderRef),
        (
            replace(1, 3, 0, 5_000),
            ParseError::ZeroShares { order_ref: 3 },
        ),
        (replace(1, 2, 1, 5_000), ParseError::DuplicateOrderRef(2)),
        (executed_at(1, 100, b'Y', 4_950), off_tick(4_950)),
    ] {
        assert_eq!(n.process(&raw), Err(error));
        assert_eq!(n.stats(), before);
    }
    assert_eq!(events(&mut n, &reduce(1, 1)), [modify_event(1, 99, 50)]);
    // Reusing the replaced reference is unambiguous.
    assert_eq!(
        events(&mut n, &replace(1, 1, 5, 5_100)),
        [cancel_event(1), add_event(1, Side::Bid, 5, 51)]
    );
}

#[test]
fn zero_tick_divisor_is_refused() {
    let config = ItchConfig {
        tick_divisor: 0,
        ..ItchConfig::default()
    };
    assert_eq!(
        ItchNormalizer::new(config).err(),
        Some(ParseError::InvalidTickDivisor)
    );
    let mut out = Cursor::new(Vec::new());
    let result = convert_itch_to_tape(&[], &config, &mut out);
    assert!(matches!(
        result,
        Err(ConvertError::Config(ParseError::InvalidTickDivisor))
    ));
    assert!(out.into_inner().is_empty());
}

#[test]
fn symbol_filter_follows_the_directory() {
    let aapl = Symbol::new("AAPL").unwrap();
    let mut n = normalizer(ItchConfig {
        symbol: Some(aapl),
        ..ItchConfig::default()
    });
    assert_eq!(events(&mut n, &add(1, b'B', 1, 1)), []);
    n.process(&directory(LOCATE + 1, b"MSFT    ")).unwrap();
    n.process(&directory(LOCATE, b"AAPL    ")).unwrap();
    assert_eq!(events(&mut n, &add(2, b'B', 1, 1)).len(), 1);
    let mut other = add(3, b'B', 1, 1);
    other[1..3].copy_from_slice(&(LOCATE + 1).to_be_bytes());
    assert_eq!(events(&mut n, &other), []);
    // System events belong to no security and always pass.
    assert_eq!(events(&mut n, &system(b'C')).len(), 1);
    let expected = ParseStats {
        messages: 6,
        filtered: 2,
        directory_matches: 1,
        commands: 1,
        system_events: 1,
        ..ParseStats::default()
    };
    assert_eq!(n.stats(), expected);

    let mut filter = SymbolFilter::symbol(aapl);
    for locate in [0, 63, 64, u16::MAX] {
        assert!(!filter.is_selected(locate));
        assert!(filter.observe(locate, aapl));
        assert!(filter.is_selected(locate));
    }
    assert!(!filter.is_selected(1));
    assert!(!filter.observe(64, Symbol::new("MSFT").unwrap()));
    assert!(!filter.is_selected(64) && filter.is_selected(63));
    assert!(SymbolFilter::all().is_selected(u16::MAX));
}

// Conversion

#[test]
fn converted_session_replays_into_a_book() {
    let mut session = framed(&[
        system(b'O'),
        directory(LOCATE, b"AAPL    "),
        skipped(b'H', 25),
        add(1, b'B', 100, 1_000_000),
        add(2, b'B', 200, 1_000_000),
        add(3, b'S', 300, 1_000_200),
        add(4, b'S', 50, 1_000_300),
        executed(1, 40),
        reduce(2, 50),
        executed_at(3, 100, b'Y', 1_000_100),
        replace(4, 5, 75, 1_000_200),
        delete(404),
        executed(1, 60),
        system(b'C'),
    ]);
    session.extend([0, 0]);

    let config = ItchConfig {
        symbol: Some(Symbol::new("AAPL").unwrap()),
        tick_divisor: 100,
        trade_marks: true,
    };
    // The tape need not start at the beginning of the output.
    let mut out = Cursor::new(b"junk".to_vec());
    out.set_position(4);
    let stats = convert_itch_to_tape(&session, &config, &mut out).unwrap();
    let expected = ParseStats {
        messages: 14,
        skipped: 1,
        filtered: 0,
        unknown_order_ref: 1,
        directory_matches: 1,
        commands: 10,
        trade_marks: 3,
        system_events: 2,
    };
    assert_eq!(stats, expected);

    assert_eq!(out.position(), out.get_ref().len() as u64);
    let tape = TapeView::from_bytes(&out.get_ref()[4..]).unwrap();
    assert_eq!(tape.len(), 15);
    let meta = tape.header().meta();
    assert_eq!(meta.tick_size_nanos, 10_000_000);
    assert_eq!(meta.symbol.to_string(), "AAPL");
    assert_eq!(meta.seed, 0);

    let mut book = OrderBook::with_base_price(CapacityPolicy::default(), Price(9_000)).unwrap();
    let mut log = Vec::new();
    for event in tape.iter() {
        if let Some(command) = event.unwrap().command() {
            book.process(command, &mut log).unwrap();
        }
    }
    assert!(!log.iter().any(|e| matches!(e, Event::Trade { .. })));
    let level = |price, qty, order_count| L2Level {
        price: Price(price),
        qty: Qty(qty),
        order_count,
    };
    assert_eq!(book.l2_snapshot(Side::Bid, 9), [level(10_000, 150, 1)]);
    assert_eq!(book.l2_snapshot(Side::Ask, 9), [level(10_002, 275, 2)]);
    let asks: Vec<_> = book.orders_at(Side::Ask, Price(10_002)).collect();
    assert_eq!(
        [asks[0].order_id, asks[1].order_id],
        [OrderId(3), OrderId(5)]
    );
}

#[test]
fn conversion_errors_carry_the_offset_and_spoil_the_tape() {
    let mut input = framed(&[delete(1), vec![b'z', 0]]);
    let mut out = Cursor::new(Vec::new());
    let result = convert_itch_to_tape(&input, &ItchConfig::default(), &mut out);
    assert!(matches!(
        result,
        Err(ConvertError::Parse {
            offset: 21,
            error: ParseError::UnknownType { msg_type: b'z' },
        })
    ));
    assert!(matches!(
        TapeView::from_bytes(out.get_ref()),
        Err(TapeError::RecordCountOverflow(u64::MAX))
    ));

    input.truncate(22);
    let result = convert_itch_to_tape(&input, &ItchConfig::default(), &mut out);
    assert!(matches!(
        result,
        Err(ConvertError::Parse {
            offset: 21,
            error: ParseError::TruncatedLength { available: 1 },
        })
    ));
}

// Fuzzing

/// A well-formed message of any type; field values may still be invalid.
fn any_message() -> impl Strategy<Value = Vec<u8>> {
    let types: Vec<_> = IN_SCOPE.into_iter().chain(SKIPPED).collect();
    (
        prop::sample::select(types),
        prop::collection::vec(any::<u8>(), 50),
        1u8..6,
        any::<bool>(),
    )
        .prop_map(|((msg_type, len), mut raw, id, valid)| {
            raw.truncate(len);
            raw[0] = msg_type;
            if valid {
                // Small ids and valid enums, to get deep into the normalizer.
                match msg_type {
                    b'S' => raw[11] = b'O',
                    b'A' | b'F' => raw[19] = if raw[19] & 1 == 0 { b'B' } else { b'S' },
                    b'C' => raw[31] = b'Y',
                    _ => {}
                }
                if matches!(msg_type, b'A' | b'F' | b'E' | b'C' | b'X' | b'D' | b'U') {
                    raw[11..19].copy_from_slice(&u64::from(id).to_be_bytes());
                }
                if msg_type == b'U' {
                    let new = u64::from(raw[26] % 6);
                    raw[19..27].copy_from_slice(&new.to_be_bytes());
                }
            }
            raw
        })
}

proptest! {
    #[test]
    fn arbitrary_bytes_never_panic(buf in prop::collection::vec(any::<u8>(), 0..400)) {
        let mut n = normalizer(ItchConfig::default());
        for payload in Frames::new(&buf).flatten() {
            prop_assert!(!payload.is_empty());
            let _ = n.process(payload);
        }
        let mut out = Cursor::new(Vec::new());
        let _ = convert_itch_to_tape(&buf, &ItchConfig::default(), &mut out);
    }

    #[test]
    fn type_and_length_errors_are_exact(
        msg_type: u8,
        rest in prop::collection::vec(any::<u8>(), 0..60),
    ) {
        let raw = [vec![msg_type], rest].concat();
        let result = ItchMessage::parse(&raw);
        match spec_len(msg_type) {
            None => prop_assert_eq!(result, Err(ParseError::UnknownType { msg_type })),
            Some(expected) if expected != raw.len() => prop_assert_eq!(
                result,
                Err(ParseError::BadLength { msg_type, expected, actual: raw.len() })
            ),
            Some(_) => {
                let refused = matches!(
                    result,
                    Err(ParseError::UnknownType { .. } | ParseError::BadLength { .. })
                );
                prop_assert!(!refused);
            }
        }
    }

    #[test]
    fn wrong_lengths_of_known_types_are_exact(raw in any_message(), len in 1usize..60) {
        let mut resized = raw.clone();
        resized.resize(len, 0);
        prop_assume!(len != raw.len());
        prop_assert_eq!(
            ItchMessage::parse(&resized),
            Err(ParseError::BadLength { msg_type: raw[0], expected: raw.len(), actual: len })
        );
    }

    #[test]
    fn truncation_errors_are_exact(
        messages in prop::collection::vec(any_message(), 1..8),
        cut: prop::sample::Index,
    ) {
        let buf = framed(&messages);
        let cut = cut.index(buf.len());
        // Walk the known boundaries to find where the cut falls.
        let (mut start, mut whole) = (0, 0);
        while start + 2 + messages[whole].len() <= cut {
            start += 2 + messages[whole].len();
            whole += 1;
        }
        let expected = match cut - start {
            0 => None,
            1 => Some(ParseError::TruncatedLength { available: 1 }),
            n => Some(ParseError::TruncatedPayload {
                expected: messages[whole].len(),
                available: n - 2,
            }),
        };
        let mut frames = Frames::new(&buf[..cut]);
        for message in &messages[..whole] {
            prop_assert_eq!(frames.next(), Some(Ok(&message[..])));
        }
        prop_assert_eq!(frames.next(), expected.map(Err));
        prop_assert_eq!(frames.next(), None);
    }

    /// Whatever the messages, the commands that come out are ones a book can
    /// accept: ids are known or fresh, and quantities are never zero.
    #[test]
    fn normalized_commands_are_consistent(
        messages in prop::collection::vec(any_message(), 0..200),
    ) {
        let mut n = normalizer(ItchConfig::default());
        let mut live = std::collections::HashMap::new();
        let mut produced = 0;
        for raw in &messages {
            let Ok(out) = n.process(raw) else { continue };
            for command in out.into_iter().filter_map(|e| e.command()) {
                produced += 1;
                match command {
                    Command::Add(order) => {
                        prop_assert!(order.order_id.0 != 0 && order.qty.0 != 0);
                        let previous = live.insert(order.order_id, (order.price, order.qty));
                        prop_assert_eq!(previous, None);
                    }
                    Command::Cancel { order_id } => {
                        prop_assert!(live.remove(&order_id).is_some());
                    }
                    Command::Modify { order_id, new_price, new_qty, .. } => {
                        let (price, qty) = live.get_mut(&order_id).unwrap();
                        prop_assert_eq!(new_price, *price);
                        prop_assert!(new_qty.0 != 0 && new_qty <= *qty);
                        *qty = new_qty;
                    }
                }
            }
        }
        prop_assert_eq!(n.live_orders(), live.len());
        prop_assert_eq!(n.stats().commands, produced);
    }
}
