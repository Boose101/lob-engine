//! The strategy interface and the built-in strategies (RFC 0002 §2.3).

use lob_core::{L2Level, OrderBook, OrderId, Price, Qty, RejectReason, Side, TimeInForce};

use crate::error::SimError;
use crate::queue::Liquidity;

/// Strategy orders are numbered upwards from this id plus 1, far away from the
/// ids of exchange feeds.
pub const STRATEGY_ID_BASE: u64 = 1 << 63;

/// A trading strategy, driven by what reaches it over the feed link.
pub trait Strategy {
    /// The book changed.
    fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer);

    /// One of the strategy's orders traded. `ctx` already includes the fill.
    fn on_fill(&mut self, fill: &FillEvent, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {
        let _ = (fill, ctx, actions);
    }

    /// An order was refused, or a cancel came too late
    /// ([`RejectReason::OrderNotFound`]).
    fn on_reject(&mut self, order_id: OrderId, reason: RejectReason, ctx: &SimContext<'_>) {
        let _ = (order_id, reason, ctx);
    }
}

/// What the strategy knows at the moment it is called.
///
/// Everything in here has travelled over the feed link: with feed latency, the
/// book, the position and the open orders are those of the past.
#[derive(Debug, Clone, Copy)]
pub struct SimContext<'a> {
    /// Current simulation time in nanoseconds.
    pub timestamp: u64,
    /// The historical book, without the strategy's own orders.
    pub book: &'a OrderBook,
    /// Best bid levels, best first; at most [`SimConfig::depth`] of them.
    ///
    /// [`SimConfig::depth`]: crate::SimConfig::depth
    pub bids: &'a [L2Level],
    /// Best ask levels, best first.
    pub asks: &'a [L2Level],
    /// Net quantity held; negative if short.
    pub position: i64,
    /// Cash in ticks times quantity.
    pub cash: i128,
    /// Orders sent and not known to be finished, oldest first.
    pub open_orders: &'a [OpenOrder],
}

/// A strategy order as the strategy knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenOrder {
    /// Id returned by [`ActionBuffer::submit`].
    pub order_id: OrderId,
    /// Buy or sell.
    pub side: Side,
    /// Limit price.
    pub price: Price,
    /// Quantity not known to be filled.
    pub open_qty: Qty,
    /// Whether the exchange has confirmed the order.
    pub acknowledged: bool,
}

/// An execution, as reported to the strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillEvent {
    /// When it happened at the exchange.
    pub timestamp: u64,
    /// The strategy's order.
    pub order_id: OrderId,
    /// Side of that order.
    pub side: Side,
    /// Execution price.
    pub price: Price,
    /// Executed quantity.
    pub qty: Qty,
    /// Quantity of the order still open.
    pub remaining: Qty,
    /// Whether the order was resting or incoming.
    pub liquidity: Liquidity,
}

/// A new order from the strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrategyOrder {
    /// Unique per run.
    pub order_id: OrderId,
    /// Buy or sell.
    pub side: Side,
    /// Limit price.
    pub price: Price,
    /// Quantity.
    pub qty: Qty,
    /// Time in force.
    pub tif: TimeInForce,
}

/// A message from the strategy to the exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyAction {
    /// Submit an order.
    Submit(StrategyOrder),
    /// Cancel an order.
    Cancel {
        /// The order.
        order_id: OrderId,
    },
}

/// Collects what a strategy wants to do during one callback.
#[derive(Debug)]
pub struct ActionBuffer {
    pub(crate) actions: Vec<StrategyAction>,
    last_id: u64,
}

impl ActionBuffer {
    /// An empty buffer that can hold `capacity` actions without allocating.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            actions: Vec::with_capacity(capacity),
            last_id: STRATEGY_ID_BASE,
        }
    }

    /// Sends an order and returns its id.
    pub fn submit(&mut self, side: Side, price: Price, qty: Qty, tif: TimeInForce) -> OrderId {
        self.last_id += 1;
        let order_id = OrderId(self.last_id);
        self.actions.push(StrategyAction::Submit(StrategyOrder {
            order_id,
            side,
            price,
            qty,
            tif,
        }));
        order_id
    }

    /// Asks for an order to be canceled.
    pub fn cancel(&mut self, order_id: OrderId) {
        self.actions.push(StrategyAction::Cancel { order_id });
    }

    /// Actions collected so far.
    #[must_use]
    pub fn actions(&self) -> &[StrategyAction] {
        &self.actions
    }
}

/// Does nothing. Measures the cost of the engine itself.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoOpStrategy;

impl Strategy for NoOpStrategy {
    #[inline]
    fn on_book_update(&mut self, _: &SimContext<'_>, _: &mut ActionBuffer) {}
}

/// Parameters of a [`FixedSpreadMarketMaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarketMakerParams {
    /// Distance of both quotes from the midprice; at least 0. A midprice between
    /// two ticks is rounded away from the quote.
    pub half_spread_ticks: i64,
    /// Size of each quote; at least 1.
    pub qty: u64,
    /// No quote is sent whose complete fill would take the known position
    /// beyond this many units, long or short.
    pub max_position: u64,
    /// Whether quotes are post-only. Otherwise they are good-til-canceled and
    /// trade at once if the market has moved through them.
    pub post_only: bool,
}

impl Default for MarketMakerParams {
    /// One tick around the midprice, 10 units a side, at most 100 units held.
    fn default() -> Self {
        Self {
            half_spread_ticks: 1,
            qty: 10,
            max_position: 100,
            post_only: true,
        }
    }
}

/// Keeps one bid and one ask at a fixed distance from the midprice.
///
/// On every update of a two-sided book, a quote whose price is not the target
/// price is canceled and replaced. A quote is left alone, even if partially
/// filled, while its price is right. In a one-sided or empty book nothing
/// changes. Meant for verification, not for making money.
#[derive(Debug, Clone)]
pub struct FixedSpreadMarketMaker {
    params: MarketMakerParams,
    /// Latest quote per side, indexed by `Side as usize`.
    quotes: [Option<(OrderId, Price)>; 2],
}

impl FixedSpreadMarketMaker {
    /// Creates the strategy with no quotes.
    ///
    /// # Errors
    /// [`SimError::InvalidConfig`] if a parameter is out of range.
    pub fn new(params: MarketMakerParams) -> Result<Self, SimError> {
        if params.half_spread_ticks < 0 {
            return Err(SimError::InvalidConfig(
                "half_spread_ticks must not be negative",
            ));
        }
        if params.qty == 0 || i64::try_from(params.qty).is_err() {
            return Err(SimError::InvalidConfig(
                "qty must be positive and fit in 63 bits",
            ));
        }
        if i64::try_from(params.max_position).is_err() {
            return Err(SimError::InvalidConfig("max_position must fit in 63 bits"));
        }
        Ok(Self {
            params,
            quotes: [None; 2],
        })
    }

    fn requote(
        &mut self,
        side: Side,
        target: Price,
        ctx: &SimContext<'_>,
        actions: &mut ActionBuffer,
    ) {
        let quote = &mut self.quotes[side as usize];
        if quote.is_some_and(|(_, price)| price == target) {
            return;
        }
        if let Some((order_id, _)) = quote.take() {
            actions.cancel(order_id);
        }
        let held = match side {
            Side::Bid => i128::from(ctx.position),
            Side::Ask => -i128::from(ctx.position),
        };
        if held + i128::from(self.params.qty) > i128::from(self.params.max_position) {
            return;
        }
        let tif = if self.params.post_only {
            TimeInForce::PostOnly
        } else {
            TimeInForce::Gtc
        };
        let order_id = actions.submit(side, target, Qty(self.params.qty), tif);
        *quote = Some((order_id, target));
    }

    fn forget(&mut self, finished: OrderId) {
        for quote in &mut self.quotes {
            if quote.is_some_and(|(order_id, _)| order_id == finished) {
                *quote = None;
            }
        }
    }
}

impl Strategy for FixedSpreadMarketMaker {
    fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {
        let (Some(bid), Some(ask)) = (ctx.bids.first(), ctx.asks.first()) else {
            return;
        };
        let twice_mid = i128::from(bid.price.0) + i128::from(ask.price.0);
        let half_spread = i128::from(self.params.half_spread_ticks);
        let below = twice_mid.div_euclid(2) - half_spread;
        let above = (twice_mid + 1).div_euclid(2) + half_spread;
        for (side, target) in [(Side::Bid, below), (Side::Ask, above)] {
            // A target beyond the price range cannot be quoted.
            if let Ok(target) = i64::try_from(target) {
                self.requote(side, Price(target), ctx, actions);
            }
        }
    }

    fn on_fill(&mut self, fill: &FillEvent, _: &SimContext<'_>, _: &mut ActionBuffer) {
        if fill.remaining.0 == 0 {
            self.forget(fill.order_id);
        }
    }

    fn on_reject(&mut self, order_id: OrderId, _: RejectReason, _: &SimContext<'_>) {
        self.forget(order_id);
    }
}
