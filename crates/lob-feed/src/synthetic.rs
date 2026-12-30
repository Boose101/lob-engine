//! Seeded synthetic L3 order flow (RFC 0002 §1.3).

#![forbid(unsafe_code)]

use std::fmt;

use lob_core::{
    CapacityPolicy, Command, Event, EventSink, NewOrder, OrderBook, OrderId, Price, Qty, Side,
    StpMode, TimeInForce, Timestamp, TraderId, LADDER_TICKS,
};

use crate::tape::{LobRecord, TapeEvent};

/// Passive orders are placed at most this many ticks behind their side's best
/// possible price.
const DEPTH_TICKS: i64 = 64;
/// Orders have 1 to this many units.
const MAX_QTY: u64 = 100;
/// Orders belong to traders 1 to this one.
const TRADERS: u64 = 64;
/// Timestamps advance by 1 to this many nanoseconds per record.
const MAX_GAP_NS: u64 = 1_000;

/// Parameters of a [`SyntheticFeed`].
///
/// The four `p_*` fields are relative weights in `0.0..=1.0`; they are
/// normalized by their sum and need not add up to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticConfig {
    /// Seed of the random number generator; any value.
    pub seed: u64,
    /// Center of the generated prices.
    pub base_price: Price,
    /// Smallest possible bid-ask spread; at least 1.
    pub spread_ticks: u32,
    /// Resting orders to build up first and then hover around; in
    /// `1..=`[`MAX_TARGET_RESTING`](Self::MAX_TARGET_RESTING).
    pub target_resting: usize,
    /// Weight of new passive orders.
    pub p_add: f64,
    /// Weight of cancels.
    pub p_cancel: f64,
    /// Weight of modifies.
    pub p_modify: f64,
    /// Weight of aggressive orders.
    pub p_cross: f64,
    /// Number of records to generate.
    pub count: u64,
}

impl SyntheticConfig {
    /// Largest accepted `target_resting`.
    pub const MAX_TARGET_RESTING: usize = 1 << 24;

    /// Highest bid price ever quoted; the lowest ask is `spread_ticks` above.
    fn top_bid(&self) -> Option<i64> {
        let below = i64::from(self.spread_ticks / 2);
        self.base_price.0.checked_sub(below)
    }

    fn validate(&self) -> Result<(), SyntheticConfigError> {
        if self.spread_ticks == 0 {
            return Err(SyntheticConfigError::ZeroSpread);
        }
        let highest = self
            .base_price
            .0
            .checked_add(i64::from(self.spread_ticks) + DEPTH_TICKS);
        if self.top_bid().is_none_or(|bid| bid < 1) || highest.is_none() {
            return Err(SyntheticConfigError::BasePriceOutOfRange);
        }
        if !(1..=Self::MAX_TARGET_RESTING).contains(&self.target_resting) {
            return Err(SyntheticConfigError::TargetRestingOutOfRange);
        }
        let weights = [self.p_add, self.p_cancel, self.p_modify, self.p_cross];
        if !weights.iter().all(|w| (0.0..=1.0).contains(w)) || weights.iter().sum::<f64>() <= 0.0 {
            return Err(SyntheticConfigError::InvalidWeights);
        }
        Ok(())
    }
}

impl Default for SyntheticConfig {
    /// A million records around price 100 000 with 1 000 resting orders.
    fn default() -> Self {
        Self {
            seed: 0,
            base_price: Price(100_000),
            spread_ticks: 2,
            target_resting: 1_000,
            p_add: 0.45,
            p_cancel: 0.35,
            p_modify: 0.15,
            p_cross: 0.05,
            count: 1_000_000,
        }
    }
}

/// Why a [`SyntheticConfig`] was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticConfigError {
    /// `spread_ticks` is 0, which would lock the book.
    ZeroSpread,
    /// `base_price` leaves no room for positive bids, or for asks.
    BasePriceOutOfRange,
    /// `target_resting` is 0 or too large.
    TargetRestingOutOfRange,
    /// A weight is outside `0.0..=1.0` or not a number, or all are 0.
    InvalidWeights,
}

impl fmt::Display for SyntheticConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroSpread => "spread must be at least 1 tick",
            Self::BasePriceOutOfRange => "base price leaves no room for the quoted prices",
            Self::TargetRestingOutOfRange => "target number of resting orders is out of range",
            Self::InvalidWeights => "weights must be between 0 and 1 and not all 0",
        })
    }
}

impl std::error::Error for SyntheticConfigError {}

/// SplitMix64: tiny, and identical on every platform. Not cryptographic.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Value in `0..bound`; `bound` must not be 0. The bias is negligible for
    /// the small bounds used here.
    fn below(&mut self, bound: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(bound)) >> 64) as u64
    }

    /// Value in `1..=max`.
    fn up_to(&mut self, max: u64) -> u64 {
        1 + self.below(max)
    }

    /// Value in `0.0..1.0` with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct Discard;

impl EventSink for Discard {
    fn on_event(&mut self, _: Event) {}
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
enum Action {
    Add,
    Cancel,
    Modify,
    Cross,
}

/// The action whose share of the summed weights contains `x`. The weights are
/// those of adds, cancels, modifies and aggressive orders, in this order.
fn choose_action(x: f64, weights: [f64; 4]) -> Action {
    // Zero weights must stay impossible even if rounding makes `x` reach
    // the sum, hence the fallback to the last positive one.
    let mut action = Action::Add;
    let mut bound = 0.0;
    let candidates = [Action::Add, Action::Cancel, Action::Modify, Action::Cross];
    for (weight, candidate) in weights.into_iter().zip(candidates) {
        if weight > 0.0 {
            action = candidate;
            bound += weight;
            if x < bound {
                break;
            }
        }
    }
    action
}

/// Generates a reproducible stream of `Add`, `Cancel` and `Modify` records.
///
/// The same configuration always yields the same records, bit for bit.
/// Replayed from the start into an empty [`OrderBook`], none is rejected:
/// every generated command is applied to an internal book, so cancels and
/// modifies always name an order that is resting at that point.
///
/// * The feed starts with passive orders until `target_resting` of them rest.
///   After that each record's type is drawn by weight, except that cancels and
///   aggressive orders turn into adds while half the target or fewer orders
///   rest, and adds turn into cancels at twice the target.
/// * Passive bids and asks stay on their own side of a fixed gap of
///   `spread_ticks` around `base_price`, so they never cross. Prices are always
///   positive and quantities never 0.
/// * Half of the modifies reduce the quantity and keep priority. The others
///   pick a new passive price and quantity.
/// * Aggressive orders are immediate-or-cancel orders that reach the opposite
///   best price, so they always trade and never rest.
pub struct SyntheticFeed {
    config: SyntheticConfig,
    rng: SplitMix64,
    /// What a consumer's book looks like after the records so far.
    book: OrderBook,
    /// Every resting order, plus some that were filled in the meantime. Those
    /// are dropped when drawn, or when the pool is full.
    pool: Vec<OrderId>,
    warmed_up: bool,
    clock: u64,
    last_id: u64,
    remaining: u64,
}

impl SyntheticFeed {
    /// Creates the feed and allocates its order pool.
    ///
    /// # Errors
    /// [`SyntheticConfigError`] names the parameter that is out of range.
    pub fn new(config: SyntheticConfig) -> Result<Self, SyntheticConfigError> {
        config.validate()?;
        let policy = CapacityPolicy::Growable {
            initial_capacity: 2 * config.target_resting,
        };
        let window = Price(config.base_price.0.saturating_sub(LADDER_TICKS as i64 / 2));
        let book = OrderBook::with_base_price(policy, window)
            .expect("the largest target is a valid capacity");
        Ok(Self {
            config,
            rng: SplitMix64(config.seed),
            book,
            pool: Vec::with_capacity(4 * config.target_resting),
            warmed_up: false,
            clock: 0,
            last_id: 0,
            remaining: config.count,
        })
    }

    /// The configuration this feed was created with.
    #[must_use]
    pub fn config(&self) -> &SyntheticConfig {
        &self.config
    }

    /// The book that results from the records generated so far.
    #[must_use]
    pub fn book(&self) -> &OrderBook {
        &self.book
    }

    fn next_action(&mut self) -> Action {
        let resting = self.book.order_count();
        let target = self.config.target_resting;
        self.warmed_up |= resting >= target;
        if !self.warmed_up || resting == 0 {
            return Action::Add;
        }
        let SyntheticConfig {
            p_add,
            p_cancel,
            p_modify,
            p_cross,
            ..
        } = self.config;
        let x = self.rng.unit() * (p_add + p_cancel + p_modify + p_cross);
        match choose_action(x, [p_add, p_cancel, p_modify, p_cross]) {
            Action::Add if resting >= 2 * target => Action::Cancel,
            Action::Cancel | Action::Cross if resting <= target / 2 => Action::Add,
            other => other,
        }
    }

    /// A price on `side` that cannot cross; more likely near the spread.
    fn passive_price(&mut self, side: Side) -> Price {
        let top_bid = self.config.top_bid().expect("validated");
        // Bids stop at 1.
        let depth = match side {
            Side::Bid => top_bid.min(DEPTH_TICKS),
            Side::Ask => DEPTH_TICKS,
        } as u64;
        let behind = self.rng.below(depth).min(self.rng.below(depth)) as i64;
        Price(match side {
            Side::Bid => top_bid - behind,
            Side::Ask => top_bid + i64::from(self.config.spread_ticks) + behind,
        })
    }

    fn random_side(&mut self) -> Side {
        if self.rng.below(2) == 0 {
            Side::Bid
        } else {
            Side::Ask
        }
    }

    fn new_order(&mut self, side: Side, price: Price, tif: TimeInForce) -> Command {
        self.last_id += 1;
        Command::Add(NewOrder {
            order_id: OrderId(self.last_id),
            trader_id: TraderId(self.rng.up_to(TRADERS) as u32),
            side,
            price,
            qty: Qty(self.rng.up_to(MAX_QTY)),
            tif,
            stp: StpMode::None,
            timestamp: Timestamp(self.clock),
        })
    }

    fn passive_order(&mut self) -> Command {
        let side = self.random_side();
        let price = self.passive_price(side);
        let command = self.new_order(side, price, TimeInForce::Gtc);
        if self.pool.len() == 4 * self.config.target_resting {
            // At most half of the pool is resting, so this always makes room.
            let book = &self.book;
            self.pool.retain(|&id| book.order(id).is_some());
        }
        self.pool.push(OrderId(self.last_id));
        command
    }

    /// An order that trades at once. Some order must be resting.
    fn aggressive_order(&mut self) -> Command {
        let opposite_best = |book: &OrderBook, side| match side {
            Side::Bid => book.best_ask(),
            Side::Ask => book.best_bid(),
        };
        let mut side = self.random_side();
        // If nothing rests on the opposite side, there is something on this one.
        if opposite_best(&self.book, side).is_none() {
            side = side.opposite();
        }
        let price = opposite_best(&self.book, side).expect("the book is not empty");
        self.new_order(side, price, TimeInForce::Ioc)
    }

    /// Draws a resting order and its index in the pool. One must exist.
    fn random_resting(&mut self) -> (usize, NewOrder) {
        loop {
            let at = self.rng.below(self.pool.len() as u64) as usize;
            if let Some(order) = self.book.order(self.pool[at]) {
                return (at, order);
            }
            self.pool.swap_remove(at);
        }
    }

    fn cancel(&mut self) -> Command {
        let (at, order) = self.random_resting();
        self.pool.swap_remove(at);
        Command::Cancel {
            order_id: order.order_id,
        }
    }

    fn modify(&mut self) -> Command {
        let (_, order) = self.random_resting();
        let reduce = self.rng.below(2) == 0;
        let (new_price, new_qty) = if reduce && order.qty.0 > 1 {
            (order.price, self.rng.up_to(order.qty.0 - 1))
        } else {
            let price = self.passive_price(order.side);
            (price, self.rng.up_to(MAX_QTY))
        };
        Command::Modify {
            order_id: order.order_id,
            new_price,
            new_qty: Qty(new_qty),
            timestamp: Timestamp(self.clock),
        }
    }
}

impl Iterator for SyntheticFeed {
    type Item = LobRecord;

    fn next(&mut self) -> Option<LobRecord> {
        self.remaining = self.remaining.checked_sub(1)?;
        self.clock = self.clock.saturating_add(self.rng.up_to(MAX_GAP_NS));
        let command = match self.next_action() {
            Action::Add => self.passive_order(),
            Action::Cancel => self.cancel(),
            Action::Modify => self.modify(),
            Action::Cross => self.aggressive_order(),
        };
        self.book
            .process(command, &mut Discard)
            .expect("generated commands are valid");
        Some(LobRecord::from(TapeEvent::Command {
            timestamp: Timestamp(self.clock),
            command,
        }))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let exact = usize::try_from(self.remaining).ok();
        (exact.unwrap_or(usize::MAX), exact)
    }
}

impl std::iter::FusedIterator for SyntheticFeed {}

impl fmt::Debug for SyntheticFeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SyntheticFeed")
            .field("config", &self.config)
            .field("book", &self.book)
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::{KIND_ADD, KIND_CANCEL, KIND_MODIFY};

    #[test]
    fn split_mix_matches_the_reference_sequence() {
        let mut rng = SplitMix64(1_234_567);
        let expected = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
        ];
        assert_eq!([(); 3].map(|()| rng.next_u64()), expected);
    }

    #[test]
    fn pool_never_outgrows_its_allocation() {
        let config = SyntheticConfig {
            target_resting: 20,
            p_cancel: 0.0,
            p_cross: 0.5,
            count: 50_000,
            ..SyntheticConfig::default()
        };
        let mut feed = SyntheticFeed::new(config).unwrap();
        let allocated = feed.pool.capacity();
        while feed.next().is_some() {
            assert!(feed.pool.len() <= 4 * config.target_resting);
            assert!(feed.book.order_count() <= 2 * config.target_resting);
        }
        assert_eq!(feed.pool.capacity(), allocated);
    }

    /// The largest number below a positive `x`.
    fn just_below(x: f64) -> f64 {
        f64::from_bits(x.to_bits() - 1)
    }

    #[test]
    fn actions_are_chosen_by_cumulative_weight() {
        use Action::*;
        // Sums of these weights are exact.
        for (weights, bounds) in [
            (
                [0.5, 0.25, 0.125, 0.125],
                &[(0.5, Add), (0.75, Cancel), (0.875, Modify), (1.0, Cross)][..],
            ),
            // The sum need not be 1.
            (
                [1.0, 0.5, 0.25, 0.25],
                &[(1.0, Add), (1.5, Cancel), (1.75, Modify), (2.0, Cross)],
            ),
            // Zero weights are never chosen, wherever they are.
            ([0.5, 0.25, 0.0, 0.0], &[(0.5, Add), (0.75, Cancel)]),
            ([1.0, 0.0, 0.0, 0.0], &[(1.0, Add)]),
            (
                [0.5, 0.0, 0.25, 0.25],
                &[(0.5, Add), (0.75, Modify), (1.0, Cross)],
            ),
            ([0.0, 0.5, 0.0, 0.5], &[(0.5, Cancel), (1.0, Cross)]),
            ([0.0, 0.0, 0.5, 0.0], &[(0.5, Modify)]),
        ] {
            let mut lower = 0.0;
            for &(bound, action) in bounds {
                // A bound itself already belongs to the next action.
                for x in [lower, just_below(bound)] {
                    assert_eq!(choose_action(x, weights), action, "{x} in {weights:?}");
                }
                lower = bound;
            }
            // Rounding can make a draw reach the sum.
            let &(sum, last) = bounds.last().unwrap();
            assert_eq!(choose_action(sum, weights), last, "{sum} in {weights:?}");
        }
    }

    /// A warmed-up feed with exactly `resting` orders in its book.
    fn warm_feed(config: SyntheticConfig, resting: usize) -> SyntheticFeed {
        let mut feed = SyntheticFeed::new(config).unwrap();
        for _ in 0..resting {
            let command = feed.passive_order();
            feed.book.process(command, &mut Discard).unwrap();
        }
        assert_eq!(feed.book.order_count(), resting);
        feed.warmed_up = true;
        feed
    }

    /// A configuration that draws nothing but `action`.
    fn only(action: Action, target_resting: usize) -> SyntheticConfig {
        let weight = |candidate| f64::from(u8::from(action == candidate));
        SyntheticConfig {
            target_resting,
            p_add: weight(Action::Add),
            p_cancel: weight(Action::Cancel),
            p_modify: weight(Action::Modify),
            p_cross: weight(Action::Cross),
            ..SyntheticConfig::default()
        }
    }

    #[test]
    fn removals_turn_into_adds_at_half_the_target() {
        // Half of an odd target is rounded down.
        for (target, half) in [(10, 5), (11, 5)] {
            for action in [Action::Cancel, Action::Cross] {
                for (resting, expected) in [
                    (half - 1, Action::Add),
                    (half, Action::Add),
                    (half + 1, action),
                ] {
                    let mut feed = warm_feed(only(action, target), resting);
                    assert_eq!(
                        feed.next_action(),
                        expected,
                        "{action:?} with {resting} of {target} resting"
                    );
                }
            }
            let mut feed = warm_feed(only(Action::Modify, target), half);
            assert_eq!(feed.next_action(), Action::Modify);
        }
    }

    #[test]
    fn adds_turn_into_cancels_at_twice_the_target() {
        for target in [10, 11] {
            for (resting, expected) in [
                (2 * target - 1, Action::Add),
                (2 * target, Action::Cancel),
                (2 * target + 1, Action::Cancel),
            ] {
                let mut feed = warm_feed(only(Action::Add, target), resting);
                assert_eq!(feed.next_action(), expected, "{resting} of {target}");
            }
        }
    }

    /// Records counted by [`action_counts`].
    const COUNTED: u32 = 100_000;

    /// Passive orders, cancels, modifies and aggressive orders among the
    /// [`COUNTED`] records that follow the warm-up of a feed. Its book must
    /// never get near the limits, so that every action is the one drawn.
    fn action_counts(config: SyntheticConfig) -> [u32; 4] {
        let target = config.target_resting;
        let mut feed = SyntheticFeed::new(config).unwrap();
        // The compulsory adds, and the first draw, which ends the warm-up.
        while !feed.warmed_up {
            feed.next().expect("the feed outlasts its warm-up");
        }
        let mut counts = [0; 4];
        for _ in 0..COUNTED {
            let resting = feed.book.order_count();
            assert!(target / 2 < resting && resting < 2 * target, "{resting}");
            let record = feed.next().expect("the feed outlasts the count");
            let ioc = record.tif == TimeInForce::Ioc as u8;
            counts[match record.kind {
                KIND_ADD if ioc => 3,
                KIND_ADD => 0,
                KIND_CANCEL => 1,
                KIND_MODIFY => 2,
                kind => panic!("unexpected kind {kind}"),
            }] += 1;
        }
        counts
    }

    /// Pins how often each action is drawn, also for weights whose sum is not 1.
    #[test]
    fn action_counts_are_pinned() {
        let balanced = SyntheticConfig {
            target_resting: 5_000,
            p_add: 0.4,
            p_cancel: 0.35,
            p_modify: 0.2,
            p_cross: 0.05,
            // More than the warm-up and the counted records.
            count: 110_000,
            ..SyntheticConfig::default()
        };
        let sum_of_two = SyntheticConfig {
            p_add: 0.8,
            p_cancel: 0.7,
            p_modify: 0.4,
            p_cross: 0.1,
            ..balanced
        };
        let sum_of_a_half = SyntheticConfig {
            p_add: 0.2,
            p_cancel: 0.175,
            p_modify: 0.1,
            p_cross: 0.025,
            ..balanced
        };
        for (config, seed, expected) in [
            (balanced, 1, [39_908, 34_996, 20_094, 5_002]),
            (balanced, 2, [39_946, 35_191, 19_961, 4_902]),
            (balanced, 3, [39_919, 35_113, 19_966, 5_002]),
            (sum_of_two, 4, [39_962, 35_007, 20_003, 5_028]),
            (sum_of_a_half, 5, [40_126, 35_009, 19_893, 4_972]),
        ] {
            let counts = action_counts(SyntheticConfig { seed, ..config });
            assert_eq!(counts.iter().sum::<u32>(), COUNTED);
            assert_eq!(counts, expected, "seed {seed}");
        }
    }

    #[test]
    fn config_is_the_one_given() {
        let config = SyntheticConfig {
            seed: 9,
            base_price: Price(5_000),
            spread_ticks: 7,
            target_resting: 33,
            p_add: 0.9,
            p_cancel: 0.8,
            p_modify: 0.7,
            p_cross: 0.6,
            count: 12,
        };
        let mut feed = SyntheticFeed::new(config).unwrap();
        assert_eq!(*feed.config(), config);
        assert_eq!(feed.by_ref().count(), 12);
        assert_eq!(*feed.config(), config);
    }

    #[test]
    fn base_price_is_accepted_down_to_the_lowest_positive_bid() {
        // The lowest accepted base price puts the highest bid at exactly 1, which
        // tells the strict comparison apart from the non-strict one.
        for spread_ticks in [1, 2, 3, 4, 1_000, 1_001] {
            let lowest = 1 + i64::from(spread_ticks / 2);
            let config = |base_price| SyntheticConfig {
                base_price: Price(base_price),
                spread_ticks,
                target_resting: 100,
                ..SyntheticConfig::default()
            };
            assert_eq!(config(lowest).validate(), Ok(()), "spread {spread_ticks}");
            assert_eq!(
                config(lowest - 1).validate(),
                Err(SyntheticConfigError::BasePriceOutOfRange),
                "spread {spread_ticks}"
            );
        }
    }

    #[test]
    fn base_price_is_accepted_up_to_the_validation_limit() {
        for spread_ticks in [1, 2, 3, 1_000] {
            let highest = i64::MAX - i64::from(spread_ticks) - DEPTH_TICKS;
            let config = |base_price| SyntheticConfig {
                base_price: Price(base_price),
                spread_ticks,
                target_resting: 100,
                ..SyntheticConfig::default()
            };
            assert_eq!(config(highest).validate(), Ok(()));
            // The feed works there, warm-up and all kinds of draws included.
            let feed = SyntheticFeed::new(config(highest)).unwrap();
            assert_eq!(feed.take(1_000).count(), 1_000);
            assert_eq!(
                config(highest + 1).validate(),
                Err(SyntheticConfigError::BasePriceOutOfRange)
            );
        }
    }
}
