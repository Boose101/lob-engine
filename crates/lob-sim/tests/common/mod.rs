//! Order flow turned into what a venue would have reported about it.

use lob_core::{Command, Event, EventSink, NewOrder, OrderBook, OrderId, Price, Side, Timestamp};
use lob_feed::{TapeEvent, TradeMark};

struct Discard;

impl EventSink for Discard {
    fn on_event(&mut self, _: Event) {}
}

/// Matches the commands and passes the venue's reports to `emit`: executions as a
/// trade mark followed by a reduction, orders only once they rest, and an order
/// that moves without trading as a replacement. `base_price` only affects speed.
pub fn venue_reports(
    orders: impl IntoIterator<Item = TapeEvent>,
    base_price: Price,
    mut emit: impl FnMut(TapeEvent),
) {
    let mut book = OrderBook::new();
    book.recenter(base_price);
    let mut mirror = OrderBook::new();
    mirror.recenter(base_price);
    let mut events = Vec::new();
    for event in orders {
        let TapeEvent::Command { timestamp, command } = event else {
            emit(event);
            continue;
        };
        events.clear();
        if book.process(command, &mut events).is_err() {
            continue;
        }
        let traded = events.iter().any(|e| matches!(e, Event::Trade { .. }));
        let mut report = |event: TapeEvent| {
            let command = event.command().expect("only commands are reported here");
            mirror.apply_delta(command, &mut Discard).unwrap();
            emit(event);
        };
        let canceled = |order_id| event_of(timestamp, Command::Cancel { order_id });
        let mut incoming = None;
        for event in &events {
            match *event {
                Event::Accepted { order_id } => incoming = Some(order_id),
                Event::Trade { .. } => {}
                Event::Canceled { order_id, .. } if incoming == Some(order_id) => incoming = None,
                Event::Canceled { order_id, .. } => report(canceled(order_id)),
                Event::Modified {
                    order_id,
                    lost_priority: true,
                    ..
                } => {
                    report(if traded {
                        canceled(order_id)
                    } else {
                        // The add that completes it follows below.
                        TapeEvent::Replaced {
                            timestamp,
                            order_id,
                        }
                    });
                    incoming = Some(order_id);
                }
                Event::Modified { .. } => report(event_of(timestamp, command)),
            }
        }
        for event in &events {
            if let Event::Trade {
                maker_id,
                price,
                qty,
                aggressor_side,
                ..
            } = *event
            {
                let maker_side = aggressor_side.opposite();
                let mark = execution(timestamp, maker_id, maker_side, price, qty.0);
                let left = mirror.reduce(maker_id, qty).unwrap();
                emit(TapeEvent::TradeMark(mark));
                let command = if left.0 == 0 {
                    Command::Cancel { order_id: maker_id }
                } else {
                    Command::Modify {
                        order_id: maker_id,
                        new_price: price,
                        new_qty: left,
                        timestamp,
                    }
                };
                emit(event_of(timestamp, command));
            }
        }
        if let Some(order) = incoming.and_then(|id| book.order(id)) {
            let order = NewOrder { timestamp, ..order };
            mirror.insert(&order).unwrap();
            let command = Command::Add(order);
            emit(event_of(timestamp, command));
        }
    }
    assert_eq!(mirror.order_count(), book.order_count());
}

fn event_of(timestamp: Timestamp, command: Command) -> TapeEvent {
    TapeEvent::Command { timestamp, command }
}

/// A printable trade mark.
pub fn execution(
    timestamp: Timestamp,
    order_id: OrderId,
    maker_side: Side,
    price: Price,
    qty: u64,
) -> TradeMark {
    TradeMark {
        timestamp,
        order_id,
        maker_side,
        price,
        qty: lob_core::Qty(qty),
        printable: true,
    }
}
