//! ITCH messages to book commands (RFC 0002 §1.1).

#![forbid(unsafe_code)]

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use lob_core::{
    Command, NewOrder, OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp, TraderId,
};

use crate::itch::{ItchBody, ItchMessage, ParseError, Symbol};
use crate::tape::{TapeEvent, TradeMark};

/// Settings of an [`ItchNormalizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItchConfig {
    /// Keep only this ticker. `None` keeps every security; their orders then
    /// share one stream, which is rarely what a single book wants.
    pub symbol: Option<Symbol>,
    /// Tick size in units of $0.0001: 1 keeps full ITCH precision, 100 makes a
    /// tick one cent. Must not be 0.
    pub tick_divisor: u32,
    /// Whether executions also produce a [`TradeMark`].
    pub trade_marks: bool,
}

impl Default for ItchConfig {
    /// Every security, full precision, with trade marks.
    fn default() -> Self {
        Self {
            symbol: None,
            tick_divisor: 1,
            trade_marks: true,
        }
    }
}

/// Counters of an [`ItchNormalizer`].
///
/// Every message increments `messages`, and at most one of `skipped`,
/// `filtered` and `unknown_order_ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParseStats {
    /// Messages normalized without an error.
    pub messages: u64,
    /// Valid messages of a type that does not affect the book.
    pub skipped: u64,
    /// Order messages for a security that is not selected.
    pub filtered: u64,
    /// `E`, `C`, `X`, `D` and `U` messages for an order that is not live.
    pub unknown_order_ref: u64,
    /// Stock Directory messages that selected a security. If this is 0 after a
    /// whole session, the configured ticker was not listed.
    pub directory_matches: u64,
    /// Book commands produced.
    pub commands: u64,
    /// Trade marks produced.
    pub trade_marks: u64,
    /// System events produced.
    pub system_events: u64,
}

/// Selects securities by `stock_locate`, in constant time.
///
/// Locate codes are assigned daily, so a ticker is resolved through the Stock
/// Directory messages at the start of the session.
#[derive(Debug, Clone)]
pub struct SymbolFilter {
    symbol: Option<Symbol>,
    /// One bit per locate code: 8 KiB.
    selected: Box<[u64; 1024]>,
}

impl SymbolFilter {
    /// Selects every locate code.
    #[must_use]
    pub fn all() -> Self {
        Self {
            symbol: None,
            selected: Box::new([!0; 1024]),
        }
    }

    /// Selects nothing until [`observe`](Self::observe) sees `symbol`.
    #[must_use]
    pub fn symbol(symbol: Symbol) -> Self {
        Self {
            symbol: Some(symbol),
            selected: Box::new([0; 1024]),
        }
    }

    /// Learns from a Stock Directory entry and returns whether `stock_locate`
    /// is now selected.
    pub fn observe(&mut self, stock_locate: u16, symbol: Symbol) -> bool {
        let matches = self.symbol.is_none_or(|wanted| wanted == symbol);
        let word = &mut self.selected[usize::from(stock_locate >> 6)];
        let bit = 1 << (stock_locate & 63);
        if matches {
            *word |= bit;
        } else {
            *word &= !bit;
        }
        matches
    }

    /// Whether messages with this locate code should be kept.
    #[inline]
    #[must_use]
    pub fn is_selected(&self, stock_locate: u16) -> bool {
        self.selected[usize::from(stock_locate >> 6)] >> (stock_locate & 63) & 1 == 1
    }
}

/// The zero, one or two events produced by one message, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Normalized {
    events: [Option<TapeEvent>; 2],
}

impl Normalized {
    fn one(event: TapeEvent) -> Self {
        Self {
            events: [Some(event), None],
        }
    }
}

impl IntoIterator for Normalized {
    type Item = TapeEvent;
    type IntoIter = std::iter::Flatten<std::array::IntoIter<Option<TapeEvent>, 2>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.events.into_iter().flatten()
    }
}

/// Multiplicative hash for order reference numbers, which are nearly
/// sequential. Not resistant to crafted collisions; the input is an exchange
/// recording.
#[derive(Default)]
struct OrderRefHasher(u64);

impl Hasher for OrderRefHasher {
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys are hashed");
    }

    #[inline]
    fn write_u64(&mut self, key: u64) {
        let product = u128::from(key) * 0x9E37_79B9_7F4A_7C15;
        self.0 = product as u64 ^ (product >> 64) as u64;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// What must be remembered about a live order.
#[derive(Debug, Clone, Copy)]
struct Live {
    price: Price,
    shares: u32,
    side: Side,
}

/// Turns a session's ITCH messages into commands that replay without state.
///
/// ITCH describes changes relative to live orders, so those are tracked here:
///
/// | Message | Events |
/// |---------|--------|
/// | `A` `F` | `Add`, good-til-canceled, trader 0, no self-trade prevention |
/// | `X`     | `Modify` to the shares left, or `Cancel` if none are |
/// | `E` `C` | [`TradeMark`] if enabled, then as for `X` |
/// | `D`     | `Cancel` |
/// | `U`     | `Cancel` of the original, then `Add` of the replacement |
/// | `S`     | [`TapeEvent::SystemEvent`] |
///
/// A `Modify` keeps the order's price and never increases its quantity, so the
/// book preserves its priority. Taking more shares than are left counts as
/// taking all of them; the trade mark still reports the shares in the message.
#[derive(Debug, Clone)]
pub struct ItchNormalizer {
    tick_divisor: u32,
    trade_marks: bool,
    filter: SymbolFilter,
    live: HashMap<u64, Live, BuildHasherDefault<OrderRefHasher>>,
    stats: ParseStats,
}

impl ItchNormalizer {
    /// Creates a normalizer with no live orders.
    ///
    /// # Errors
    /// [`ParseError::InvalidTickDivisor`] if the tick divisor is 0.
    pub fn new(config: ItchConfig) -> Result<Self, ParseError> {
        if config.tick_divisor == 0 {
            return Err(ParseError::InvalidTickDivisor);
        }
        Ok(Self {
            tick_divisor: config.tick_divisor,
            trade_marks: config.trade_marks,
            filter: config
                .symbol
                .map_or_else(SymbolFilter::all, SymbolFilter::symbol),
            live: HashMap::default(),
            stats: ParseStats::default(),
        })
    }

    /// Counters so far.
    #[must_use]
    pub fn stats(&self) -> ParseStats {
        self.stats
    }

    /// Number of orders currently live.
    #[must_use]
    pub fn live_orders(&self) -> usize {
        self.live.len()
    }

    /// Decodes and normalizes one message, as yielded by
    /// [`Frames`](crate::Frames).
    ///
    /// # Errors
    /// As for [`ItchMessage::parse`] and [`normalize`](Self::normalize).
    #[inline]
    pub fn process(&mut self, payload: &[u8]) -> Result<Normalized, ParseError> {
        self.normalize(&ItchMessage::parse(payload)?)
    }

    /// Normalizes one message.
    ///
    /// # Errors
    /// On `Err` neither the live orders nor the counters have changed.
    ///
    /// * [`ParseError::PriceNotOnTick`] if a price is not a multiple of the
    ///   tick divisor. Prices are never rounded. The execution price of a `C`
    ///   only matters, and is only checked, with trade marks enabled.
    /// * [`ParseError::InvalidOrderRef`], [`ParseError::DuplicateOrderRef`] or
    ///   [`ParseError::ZeroShares`] if `A`, `F` or `U` would add an order that
    ///   the book must reject. A `U` may reuse the reference it replaces.
    ///
    /// Messages that are filtered out, or refer to an unknown order, are
    /// counted without looking at their other fields.
    #[inline]
    pub fn normalize(&mut self, message: &ItchMessage) -> Result<Normalized, ParseError> {
        let at = message.timestamp;
        let out = match message.body {
            ItchBody::Skipped { .. } => {
                self.stats.skipped += 1;
                Normalized::default()
            }
            ItchBody::SystemEvent { code } => {
                self.stats.system_events += 1;
                Normalized::one(TapeEvent::SystemEvent {
                    timestamp: at,
                    code,
                })
            }
            ItchBody::StockDirectory { symbol } => {
                let selected = self.filter.observe(message.stock_locate, symbol);
                self.stats.directory_matches += u64::from(selected);
                Normalized::default()
            }
            _ if !self.filter.is_selected(message.stock_locate) => {
                self.stats.filtered += 1;
                Normalized::default()
            }
            ItchBody::AddOrder {
                order_ref,
                side,
                shares,
                price4,
                ..
            } => {
                let live = self.new_order(order_ref, side, shares, price4)?;
                match self.live.entry(order_ref) {
                    Entry::Occupied(_) => return Err(ParseError::DuplicateOrderRef(order_ref)),
                    Entry::Vacant(entry) => entry.insert(live),
                };
                self.stats.commands += 1;
                Normalized::one(add(at, order_ref, live))
            }
            ItchBody::OrderExecuted {
                order_ref, shares, ..
            } => self.reduce(at, order_ref, shares, Some((None, true)))?,
            ItchBody::OrderExecutedWithPrice {
                order_ref,
                shares,
                printable,
                price4,
                ..
            } => self.reduce(at, order_ref, shares, Some((Some(price4), printable)))?,
            ItchBody::OrderCancel { order_ref, shares } => {
                self.reduce(at, order_ref, shares, None)?
            }
            ItchBody::OrderDelete { order_ref } => {
                if self.live.remove(&order_ref).is_some() {
                    self.stats.commands += 1;
                    Normalized::one(cancel(at, order_ref))
                } else {
                    self.unknown()
                }
            }
            ItchBody::OrderReplace {
                orig_order_ref,
                new_order_ref,
                shares,
                price4,
            } => match self.live.get(&orig_order_ref) {
                None => self.unknown(),
                Some(&Live { side, .. }) => {
                    let live = self.new_order(new_order_ref, side, shares, price4)?;
                    if new_order_ref != orig_order_ref && self.live.contains_key(&new_order_ref) {
                        return Err(ParseError::DuplicateOrderRef(new_order_ref));
                    }
                    self.live.remove(&orig_order_ref);
                    self.live.insert(new_order_ref, live);
                    self.stats.commands += 2;
                    Normalized {
                        events: [
                            Some(cancel(at, orig_order_ref)),
                            Some(add(at, new_order_ref, live)),
                        ],
                    }
                }
            },
        };
        self.stats.messages += 1;
        Ok(out)
    }

    /// Takes `shares` off a live order. `execution` holds the price, if it is
    /// not the order's own, and the printable flag.
    #[inline]
    fn reduce(
        &mut self,
        at: Timestamp,
        order_ref: u64,
        shares: u32,
        execution: Option<(Option<u32>, bool)>,
    ) -> Result<Normalized, ParseError> {
        let tick_divisor = self.tick_divisor;
        let Entry::Occupied(mut entry) = self.live.entry(order_ref) else {
            return Ok(self.unknown());
        };
        let live = entry.get_mut();
        let mark = match execution {
            Some((price4, printable)) if self.trade_marks => {
                Some(TapeEvent::TradeMark(TradeMark {
                    timestamp: at,
                    order_id: OrderId(order_ref),
                    maker_side: live.side,
                    price: match price4 {
                        Some(price4) => to_ticks(price4, tick_divisor)?,
                        None => live.price,
                    },
                    qty: Qty(u64::from(shares)),
                    printable,
                }))
            }
            _ => None,
        };
        let command = if shares < live.shares {
            live.shares -= shares;
            TapeEvent::Command {
                timestamp: at,
                command: Command::Modify {
                    order_id: OrderId(order_ref),
                    new_price: live.price,
                    new_qty: Qty(u64::from(live.shares)),
                    timestamp: at,
                },
            }
        } else {
            entry.remove();
            cancel(at, order_ref)
        };
        self.stats.commands += 1;
        self.stats.trade_marks += u64::from(mark.is_some());
        Ok(Normalized {
            events: [mark, Some(command)],
        })
    }

    fn unknown(&mut self) -> Normalized {
        self.stats.unknown_order_ref += 1;
        Normalized::default()
    }

    /// Checks everything about a new order except whether its id is in use.
    #[inline]
    fn new_order(
        &self,
        order_ref: u64,
        side: Side,
        shares: u32,
        price4: u32,
    ) -> Result<Live, ParseError> {
        if order_ref == 0 {
            return Err(ParseError::InvalidOrderRef);
        }
        if shares == 0 {
            return Err(ParseError::ZeroShares { order_ref });
        }
        let price = to_ticks(price4, self.tick_divisor)?;
        Ok(Live {
            price,
            shares,
            side,
        })
    }
}

#[inline]
fn to_ticks(price4: u32, tick_divisor: u32) -> Result<Price, ParseError> {
    if price4 % tick_divisor != 0 {
        return Err(ParseError::PriceNotOnTick {
            price4,
            tick_divisor,
        });
    }
    Ok(Price(i64::from(price4 / tick_divisor)))
}

fn add(timestamp: Timestamp, order_ref: u64, live: Live) -> TapeEvent {
    TapeEvent::Command {
        timestamp,
        command: Command::Add(NewOrder {
            order_id: OrderId(order_ref),
            trader_id: TraderId(0),
            side: live.side,
            price: live.price,
            qty: Qty(u64::from(live.shares)),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp,
        }),
    }
}

fn cancel(timestamp: Timestamp, order_ref: u64) -> TapeEvent {
    TapeEvent::Command {
        timestamp,
        command: Command::Cancel {
            order_id: OrderId(order_ref),
        },
    }
}
