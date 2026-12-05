//! Volatility-gated maker grid: the pure rule, its paper fill model and the
//! trial statistics. No I/O; `trading::maker_grid` connects it to candles,
//! OctoBot and the status API.
//!
//! The rule, per coin, on closed one-minute bars:
//!
//! * limit buys rest only while the realised volatility of the last
//!   `vol_window_minutes` one-minute returns is at least `vol_gate_bps`;
//! * the buys sit `levels` spacings below an anchor, where one spacing is
//!   `max(spacing_floor_bps, spacing_sigma_multiple x volatility)`;
//! * each filled buy gets a limit sell one spacing above its price;
//! * a lot older than `lot_max_age_minutes`, or a close more than
//!   `stop_spacings` spacings below the deepest level, sells everything at
//!   market on the next bar;
//! * while flat, the anchor follows the price up (and resets whenever the gate
//!   is closed), so the levels always sit below the market.
//!
//! Paper fills are strict: a resting limit fills only when the bar trades
//! THROUGH it by at least one price tick (or `trade_through_bps`, if larger),
//! at the limit price; a touch is not a fill. A level cannot buy and sell in
//! the same bar. A limit that would already cross the market when placed is
//! treated as a market order at the next open.
//!
//! Research behind the defaults (5 Dec 2026; 14 coins; 1-minute bars
//! Jun 2025 - Dec 2026; expanding-window walk-forward): +35 bps per round trip
//! net of a 0.1 % fee, +23 at 0.2 %, 95 % CI about [-5, +71], about 0.3
//! round trips per coin per day, with a deep loss in the 1-4 Dec 2026 crash.
//! That is not proof, which is why this runs as a paper trial first and why
//! live mode never switches itself on.

use std::collections::BTreeMap;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

pub const MINUTE_SECONDS: f64 = 60.0;
pub const DAY_SECONDS: f64 = 86_400.0;
/// Most levels one coin may rest.
pub const MAX_LEVELS: usize = 5;
/// Upper bound on one spacing, whatever the volatility (20 %).
const MAX_SPACING_FRACTION: f64 = 0.20;
/// Trade-through used when a venue's price tick is unknown.
const UNKNOWN_TICK_BPS: f64 = 1.0;
/// Trades needed before a bootstrap interval is reported.
pub const MIN_TRADES_FOR_CI: usize = 30;
const BOOTSTRAP_REPLICATES: usize = 2_000;
const BOOTSTRAP_SEED: u64 = 0x6d61_6b65_725f_6772; // "maker_gr"

/// One completed one-minute bar. Times are Unix seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MinuteBar {
    pub open_time: f64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

impl MinuteBar {
    pub fn is_valid(&self) -> bool {
        [self.open_time, self.open, self.high, self.low, self.close]
            .iter()
            .all(|value| value.is_finite())
            && self.open > 0.0
            && self.low > 0.0
            && self.high >= self.low
            && self.high >= self.open.max(self.close) - 1e-12
            && self.low <= self.open.min(self.close) + 1e-12
    }

    pub fn close_time(&self) -> f64 {
        self.open_time + MINUTE_SECONDS
    }
}

/// Realised volatility in bps of the last `window` one-minute log returns
/// ending at `bars[end]` (inclusive), or `None` without enough history.
pub fn realised_vol_bps(bars: &[MinuteBar], end: usize, window: usize) -> Option<f64> {
    if window == 0 || end >= bars.len() || end < window {
        return None;
    }
    let mut sum = 0.0;
    for index in end + 1 - window..=end {
        let (previous, current) = (bars[index - 1].close, bars[index].close);
        if !(previous > 0.0 && current > 0.0) {
            return None;
        }
        let ret = (current / previous).ln();
        sum += ret * ret;
    }
    Some(sum.sqrt() * 1e4)
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MakerGridMode {
    /// Simulate fills against live public candles; never place an order.
    #[default]
    Paper,
    /// Rest real limit orders. Only by explicit configuration, and only while
    /// every live gate passes (see `MakerGridConfig::live_requires_readiness`).
    Live,
}

impl MakerGridMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Paper => "paper",
            Self::Live => "live",
        }
    }
}

/// `trading.maker_grid`. Off by default; paper by default when on.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MakerGridConfig {
    pub enabled: bool,
    pub mode: MakerGridMode,
    /// Venue whose public candles drive the rule and, in live mode, where
    /// orders go (`bitget` or `binance`).
    pub exchange: String,
    /// Base assets traded against USDT, e.g. `["BTC", "SOL"]`.
    pub assets: Vec<String>,
    /// Seconds between cycles; each cycle reads the newly closed bars.
    pub loop_interval_seconds: u64,
    pub vol_window_minutes: usize,
    /// Buys rest only while one-hour realised volatility is at least this.
    pub vol_gate_bps: f64,
    pub spacing_sigma_multiple: f64,
    pub spacing_floor_bps: f64,
    pub levels: usize,
    /// Notional of one level. Clamped into the micro-trade limits.
    pub level_usd: f64,
    /// Cost of all lots of one coin. `levels` is reduced to fit.
    pub inventory_cap_usd: f64,
    /// Cost of all lots across coins.
    pub max_total_inventory_usd: f64,
    /// A lot older than this sells at market. 0 disables.
    pub lot_max_age_minutes: u64,
    /// Sell everything when a close is this many spacings below the deepest
    /// level. 0 disables.
    pub stop_spacings: f64,
    /// Paper fills need the price to trade through a limit by at least one
    /// tick or this many bps, whichever is larger. 0 means one tick.
    pub trade_through_bps: f64,
    /// A second paper book with this stricter trade-through, reported
    /// alongside. 0 disables it.
    pub shadow_trade_through_bps: f64,
    /// Fee per side the trial is scored with (0.2 % = 20).
    pub fee_bps: f64,
    /// Fee per side when paid in BGB (20 % off: 16).
    pub bgb_fee_bps: f64,
    /// Slippage per side on market (taker) legs.
    pub taker_slippage_bps: f64,
    /// No new buys for the rest of the UTC day once that day's realised
    /// result is at or below minus this. Applies to paper books as well, so
    /// the trial measures the strategy as it would run live.
    pub daily_loss_limit_usd: f64,
    /// Paper round trips the readiness verdict requires.
    pub readiness_min_trades: usize,
    /// Mean net bps per round trip (at `fee_bps`) the verdict requires.
    pub readiness_min_net_bps: f64,
    /// Live mode places no order until the paper verdict meets the bar.
    pub live_requires_readiness: bool,
    /// Where the trial is persisted. Empty: `maker_grid_state.json` next to
    /// `trading.data_path`.
    pub data_path: String,
    /// Closed paper and live trades kept in the ledger.
    pub max_trade_log: usize,
    /// Problems found by [`Self::normalise`]. Read-only.
    #[serde(skip_deserializing)]
    pub config_errors: Vec<String>,
}

impl Default for MakerGridConfig {
    fn default() -> Self {
        // The best expanding-window configuration of the research: spacing
        // 3 x one-hour volatility, gate 100 bps, three levels, a stop five
        // spacings below the deepest level, 24 h lot expiry.
        Self {
            enabled: false,
            mode: MakerGridMode::Paper,
            exchange: "bitget".to_string(),
            assets: Vec::new(),
            loop_interval_seconds: 60,
            vol_window_minutes: 60,
            vol_gate_bps: 100.0,
            spacing_sigma_multiple: 3.0,
            spacing_floor_bps: 40.0,
            levels: 3,
            level_usd: 8.0,
            inventory_cap_usd: 25.0,
            max_total_inventory_usd: 100.0,
            lot_max_age_minutes: 1_440,
            stop_spacings: 5.0,
            trade_through_bps: 0.0,
            shadow_trade_through_bps: 5.0,
            fee_bps: 20.0,
            bgb_fee_bps: 16.0,
            taker_slippage_bps: 5.0,
            daily_loss_limit_usd: 2.0,
            readiness_min_trades: 300,
            readiness_min_net_bps: 10.0,
            live_requires_readiness: true,
            data_path: String::new(),
            max_trade_log: 5_000,
            config_errors: Vec::new(),
        }
    }
}

/// Most assets one grid may trade.
pub const MAX_ASSETS: usize = 30;

impl MakerGridConfig {
    /// Clamp values into safe ranges. `micro_min`/`micro_max` are the bridge's
    /// micro-trade limits; a level never leaves them. Anything that cannot be
    /// repaired is reported in `config_errors` and forces paper mode.
    pub fn normalise(&mut self, micro_min_usd: f64, micro_max_usd: f64) {
        let mut errors = Vec::new();
        self.exchange = self.exchange.trim().to_ascii_lowercase();
        if !matches!(self.exchange.as_str(), "bitget" | "binance") {
            errors.push(format!(
                "exchange {:?} has no public one-minute candles; use bitget or binance",
                self.exchange
            ));
        }
        let mut assets = Vec::new();
        for raw in &self.assets {
            let asset = raw.trim().to_ascii_uppercase();
            let valid = !asset.is_empty()
                && asset.len() <= 20
                && asset.chars().all(|ch| ch.is_ascii_alphanumeric())
                && asset != "USDT";
            if !valid {
                errors.push(format!("asset {raw:?} is not a plain base asset code"));
            } else if !assets.contains(&asset) {
                assets.push(asset);
            }
        }
        if assets.len() > MAX_ASSETS {
            errors.push(format!("more than {MAX_ASSETS} assets; extra ones dropped"));
            assets.truncate(MAX_ASSETS);
        }
        self.assets = assets;
        self.loop_interval_seconds = self.loop_interval_seconds.clamp(30, 900);
        self.vol_window_minutes = self.vol_window_minutes.clamp(10, 240);
        self.vol_gate_bps = finite_or(self.vol_gate_bps, 100.0).clamp(0.0, 5_000.0);
        self.spacing_sigma_multiple = finite_or(self.spacing_sigma_multiple, 3.0).clamp(0.1, 20.0);
        // The floor must leave room for two maker fees at the worst tier.
        self.spacing_floor_bps = finite_or(self.spacing_floor_bps, 40.0).clamp(25.0, 2_000.0);
        let micro_min = finite_or(micro_min_usd, 1.0).max(0.01);
        let micro_max = finite_or(micro_max_usd, 25.0).max(micro_min);
        self.level_usd = finite_or(self.level_usd, 8.0).clamp(micro_min, micro_max);
        self.inventory_cap_usd =
            finite_or(self.inventory_cap_usd, 25.0).clamp(self.level_usd, 1_000.0);
        self.levels = self.levels.clamp(1, MAX_LEVELS);
        let fit = (self.inventory_cap_usd / self.level_usd + 1e-9).floor() as usize;
        self.levels = self.levels.min(fit.max(1));
        self.max_total_inventory_usd =
            finite_or(self.max_total_inventory_usd, 100.0).clamp(self.level_usd, 10_000.0);
        self.lot_max_age_minutes = self.lot_max_age_minutes.min(10_080);
        self.stop_spacings = finite_or(self.stop_spacings, 5.0).clamp(0.0, 50.0);
        self.trade_through_bps = finite_or(self.trade_through_bps, 0.0).clamp(0.0, 100.0);
        self.shadow_trade_through_bps =
            finite_or(self.shadow_trade_through_bps, 5.0).clamp(0.0, 100.0);
        self.fee_bps = finite_or(self.fee_bps, 20.0).clamp(0.0, 200.0);
        self.bgb_fee_bps = finite_or(self.bgb_fee_bps, 16.0).clamp(0.0, 200.0);
        self.taker_slippage_bps = finite_or(self.taker_slippage_bps, 5.0).clamp(0.0, 500.0);
        self.daily_loss_limit_usd = finite_or(self.daily_loss_limit_usd, 2.0).clamp(0.01, 1_000.0);
        self.readiness_min_trades = self.readiness_min_trades.max(MIN_TRADES_FOR_CI);
        self.readiness_min_net_bps =
            finite_or(self.readiness_min_net_bps, 10.0).clamp(-1_000.0, 1_000.0);
        self.max_trade_log = self.max_trade_log.clamp(100, 100_000);
        if self.enabled && self.assets.is_empty() {
            errors.push("enabled with no assets: nothing to trade".to_string());
        }
        if !errors.is_empty() && self.mode == MakerGridMode::Live {
            errors.push("falling back to paper mode because of the errors above".to_string());
            self.mode = MakerGridMode::Paper;
        }
        self.config_errors = errors;
    }

    pub fn is_live(&self) -> bool {
        self.enabled && self.mode == MakerGridMode::Live
    }

    /// One spacing as a fraction of price for a volatility in bps.
    pub fn spacing_fraction(&self, vol_bps: f64) -> f64 {
        let bps = self
            .spacing_floor_bps
            .max(self.spacing_sigma_multiple * vol_bps.max(0.0));
        (bps / 1e4).clamp(1e-4, MAX_SPACING_FRACTION)
    }

    pub fn gate_open(&self, vol_bps: Option<f64>) -> bool {
        vol_bps.is_some_and(|vol| vol.is_finite() && vol >= self.vol_gate_bps)
    }

    pub fn levels_now(&self) -> usize {
        self.levels.clamp(1, MAX_LEVELS)
    }
}

fn finite_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() { value } else { fallback }
}

// ---------------------------------------------------------------------------
// Fill rule and costs
// ---------------------------------------------------------------------------

/// How far through a limit price a bar must trade to fill it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillRule {
    pub trade_through_bps: f64,
}

impl FillRule {
    pub fn threshold(&self, price: f64, tick: f64) -> f64 {
        let tick = if tick.is_finite() && tick > 0.0 {
            tick
        } else {
            price * UNKNOWN_TICK_BPS / 1e4
        };
        tick.max(price * self.trade_through_bps.max(0.0) / 1e4)
    }
}

/// Net result in bps of a round trip: `ce`/`cx` are the entry and exit
/// costs per side in bps (fee, plus slippage on a taker leg).
pub fn round_trip_net_bps(
    buy_price: f64,
    sell_price: f64,
    entry_cost_bps: f64,
    exit_cost_bps: f64,
) -> f64 {
    if !(buy_price > 0.0 && sell_price > 0.0) {
        return 0.0;
    }
    ((sell_price / buy_price) * (1.0 - exit_cost_bps / 1e4) / (1.0 + entry_cost_bps / 1e4) - 1.0)
        * 1e4
}

pub fn leg_cost_bps(maker: bool, fee_bps: f64, taker_slippage_bps: f64) -> f64 {
    if maker {
        fee_bps
    } else {
        fee_bps + taker_slippage_bps
    }
}

// ---------------------------------------------------------------------------
// The book
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitReason {
    /// The limit sell one spacing above the buy filled.
    Target,
    /// A close fell far enough below the deepest level.
    Stop,
    /// The oldest lot reached `lot_max_age_minutes`.
    Age,
    /// The daily loss switch or an operator stopped the book.
    Halt,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridLot {
    pub level: usize,
    pub buy_price: f64,
    pub qty: f64,
    pub cost_usd: f64,
    /// Open time of the bar the buy filled in.
    pub opened_at: f64,
    pub entry_maker: bool,
    pub target: f64,
}

/// A lot that has been sold.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedLot {
    pub lot: GridLot,
    pub exit_price: f64,
    pub exit_maker: bool,
    pub closed_at: f64,
    pub reason: ExitReason,
}

/// What a step may still buy.
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub allow_new_buys: bool,
    /// Cost the book may still add (shared across coins by the caller).
    pub capacity_usd: f64,
}

/// One coin's grid. Paper books simulate fills from bars; the live executor
/// keeps its own order state but takes anchor, spacing and gate from here.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GridBook {
    pub anchor: f64,
    /// One spacing as a fraction of price.
    pub spacing: f64,
    /// Decided at the last close: may limit buys rest during the next bar.
    pub buys_on: bool,
    pub lots: Vec<Option<GridLot>>,
    pub last_bar_open: f64,
    pub last_close: f64,
    pub last_vol_bps: Option<f64>,
    /// Market sale of every lot, decided at the last close.
    pub pending_liquidation: Option<ExitReason>,
    /// Lots whose limit sell would cross the market: sold at the next open.
    pub pending_sells: Vec<usize>,
    pub bars_seen: u64,
    pub gaps: u64,
}

impl GridBook {
    pub fn new(levels: usize) -> Self {
        Self {
            lots: vec![None; levels.clamp(1, MAX_LEVELS)],
            ..Self::default()
        }
    }

    pub fn is_initialised(&self) -> bool {
        self.anchor > 0.0 && self.spacing > 0.0
    }

    pub fn is_flat(&self) -> bool {
        self.lots.iter().all(Option::is_none)
    }

    pub fn inventory_usd(&self) -> f64 {
        self.lots.iter().flatten().map(|lot| lot.cost_usd).sum()
    }

    pub fn level_price(&self, level: usize) -> f64 {
        self.anchor * (1.0 - self.spacing).powi(level as i32 + 1)
    }

    /// Start from a bar without trading on it.
    pub fn initialise(&mut self, bar: &MinuteBar, vol_bps: Option<f64>, config: &MakerGridConfig) {
        self.lots.resize(config.levels_now(), None);
        self.anchor = bar.close;
        self.spacing = config.spacing_fraction(vol_bps.unwrap_or(0.0));
        self.buys_on = config.gate_open(vol_bps);
        self.last_bar_open = bar.open_time;
        self.last_close = bar.close;
        self.last_vol_bps = vol_bps;
        self.pending_liquidation = None;
        self.pending_sells.clear();
    }

    /// Sell everything at the next bar's open (operator halt, shutdown).
    pub fn request_liquidation(&mut self, reason: ExitReason) {
        if !self.is_flat() {
            self.pending_liquidation = Some(reason);
        }
    }

    /// Advance one closed bar. `vol_bps` is the volatility at this bar's
    /// close. Returns the lots sold during the bar.
    pub fn step(
        &mut self,
        bar: &MinuteBar,
        vol_bps: Option<f64>,
        config: &MakerGridConfig,
        rule: FillRule,
        tick: f64,
        limits: &mut StepLimits,
    ) -> Vec<ClosedLot> {
        let mut closed = Vec::new();
        if !bar.is_valid() || bar.open_time <= self.last_bar_open {
            return closed;
        }
        if !self.is_initialised() {
            self.initialise(bar, vol_bps, config);
            return closed;
        }
        if bar.open_time - self.last_bar_open > MINUTE_SECONDS + 1.0 {
            self.gaps += 1;
        }
        self.bars_seen += 1;
        let levels = self.lots.len();
        // 1. Market orders decided at the previous close fill at this open.
        if let Some(reason) = self.pending_liquidation.take() {
            for slot in self.lots.iter_mut() {
                if let Some(lot) = slot.take() {
                    closed.push(ClosedLot {
                        lot,
                        exit_price: bar.open,
                        exit_maker: false,
                        closed_at: bar.open_time,
                        reason,
                    });
                }
            }
            self.pending_sells.clear();
            self.anchor = bar.open;
            if let Some(vol) = self.last_vol_bps {
                self.spacing = config.spacing_fraction(vol);
            }
        }
        for level in std::mem::take(&mut self.pending_sells) {
            if let Some(lot) = self.lots.get_mut(level).and_then(Option::take) {
                closed.push(ClosedLot {
                    lot,
                    exit_price: bar.open,
                    exit_maker: false,
                    closed_at: bar.open_time,
                    reason: ExitReason::Target,
                });
            }
        }
        // 2. Limits resting since the previous close fill inside this bar,
        // only when the bar trades through them.
        let mut touched = [false; MAX_LEVELS];
        for (level, slot) in self.lots.iter_mut().enumerate() {
            let sells = slot.as_ref().is_some_and(|lot| {
                lot.opened_at < bar.open_time
                    && bar.high > lot.target + rule.threshold(lot.target, tick)
            });
            if sells && let Some(lot) = slot.take() {
                let exit_price = lot.target;
                closed.push(ClosedLot {
                    lot,
                    exit_price,
                    exit_maker: true,
                    closed_at: bar.open_time,
                    reason: ExitReason::Target,
                });
                touched[level] = true;
            }
        }
        if self.buys_on && limits.allow_new_buys {
            for (level, touched_level) in touched.iter_mut().enumerate().take(levels) {
                if self.lots[level].is_some() || *touched_level {
                    continue;
                }
                let price = self.level_price(level);
                // A buy limit is only placed below the last close.
                if !(price > 0.0 && price < self.last_close) {
                    continue;
                }
                if limits.capacity_usd + 1e-9 < config.level_usd {
                    break;
                }
                if bar.low < price - rule.threshold(price, tick) {
                    self.lots[level] = Some(GridLot {
                        level,
                        buy_price: price,
                        qty: config.level_usd / price,
                        cost_usd: config.level_usd,
                        opened_at: bar.open_time,
                        entry_maker: true,
                        target: price * (1.0 + self.spacing),
                    });
                    limits.capacity_usd -= config.level_usd;
                    *touched_level = true;
                }
            }
        }
        // 3. Decisions at the close.
        self.buys_on = config.gate_open(vol_bps);
        if !self.is_flat() {
            let deepest = self.level_price(levels - 1);
            let oldest = self
                .lots
                .iter()
                .flatten()
                .map(|lot| lot.opened_at)
                .fold(f64::INFINITY, f64::min);
            let stop_hit = config.stop_spacings > 0.0
                && bar.close < deepest * (1.0 - config.stop_spacings * self.spacing);
            let age_hit = config.lot_max_age_minutes > 0
                && bar.close_time() - oldest >= config.lot_max_age_minutes as f64 * MINUTE_SECONDS;
            if stop_hit {
                self.pending_liquidation = Some(ExitReason::Stop);
            } else if age_hit {
                self.pending_liquidation = Some(ExitReason::Age);
            }
        }
        if self.pending_liquidation.is_none() {
            if self.is_flat() && (!self.buys_on || bar.close > self.anchor) {
                self.anchor = bar.close;
                if let Some(vol) = vol_bps {
                    self.spacing = config.spacing_fraction(vol);
                }
            }
            for (level, slot) in self.lots.iter().enumerate() {
                if slot
                    .as_ref()
                    .is_some_and(|lot| lot.opened_at <= bar.open_time && lot.target <= bar.close)
                {
                    self.pending_sells.push(level);
                }
            }
        }
        self.last_bar_open = bar.open_time;
        self.last_close = bar.close;
        self.last_vol_bps = vol_bps;
        closed
    }
}

// ---------------------------------------------------------------------------
// Trades, the loss switch and statistics
// ---------------------------------------------------------------------------

/// A closed round trip, scored at both fee levels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridTrade {
    pub asset: String,
    /// `strict`, `shadow` (stricter trade-through) or `live`.
    pub book: String,
    pub level: usize,
    pub opened_at: f64,
    pub closed_at: f64,
    pub buy_price: f64,
    pub sell_price: f64,
    pub qty: f64,
    pub cost_usd: f64,
    pub entry_maker: bool,
    pub exit_maker: bool,
    pub reason: ExitReason,
    pub gross_bps: f64,
    /// Net at `fee_bps` per side.
    pub net_bps: f64,
    /// Net at `bgb_fee_bps` per side.
    pub net_bps_bgb: f64,
    pub pnl_usd: f64,
    pub pnl_usd_bgb: f64,
}

pub fn score_trade(
    closed: &ClosedLot,
    asset: &str,
    book: &str,
    config: &MakerGridConfig,
) -> GridTrade {
    let lot = &closed.lot;
    let net_at = |fee: f64| {
        round_trip_net_bps(
            lot.buy_price,
            closed.exit_price,
            leg_cost_bps(lot.entry_maker, fee, config.taker_slippage_bps),
            leg_cost_bps(closed.exit_maker, fee, config.taker_slippage_bps),
        )
    };
    let net_bps = net_at(config.fee_bps);
    let net_bps_bgb = net_at(config.bgb_fee_bps);
    GridTrade {
        asset: asset.to_string(),
        book: book.to_string(),
        level: lot.level,
        opened_at: lot.opened_at,
        closed_at: closed.closed_at,
        buy_price: lot.buy_price,
        sell_price: closed.exit_price,
        qty: lot.qty,
        cost_usd: lot.cost_usd,
        entry_maker: lot.entry_maker,
        exit_maker: closed.exit_maker,
        reason: closed.reason,
        gross_bps: (closed.exit_price / lot.buy_price - 1.0) * 1e4,
        net_bps,
        net_bps_bgb,
        pnl_usd: lot.cost_usd * net_bps / 1e4,
        pnl_usd_bgb: lot.cost_usd * net_bps_bgb / 1e4,
    }
}

pub fn utc_day(ts: f64) -> i64 {
    (ts / DAY_SECONDS).floor() as i64
}

/// Stops new buys for the rest of a UTC day once that day's realised result
/// reaches minus the limit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DailyLossSwitch {
    pub day: i64,
    pub realised_usd: f64,
    pub tripped_at: Option<f64>,
    pub trips: u64,
}

impl DailyLossSwitch {
    fn roll(&mut self, now: f64) {
        let day = utc_day(now);
        if day != self.day {
            self.day = day;
            self.realised_usd = 0.0;
            self.tripped_at = None;
        }
    }

    pub fn record(&mut self, pnl_usd: f64, now: f64, limit_usd: f64) {
        self.roll(now);
        if pnl_usd.is_finite() {
            self.realised_usd += pnl_usd;
        }
        if self.tripped_at.is_none() && self.realised_usd <= -limit_usd.abs() {
            self.tripped_at = Some(now);
            self.trips += 1;
        }
    }

    pub fn allows_buys(&mut self, now: f64) -> bool {
        self.roll(now);
        self.tripped_at.is_none()
    }
}

/// Trial statistics of one book.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TrialStats {
    pub trades: usize,
    pub mean_net_bps: Option<f64>,
    pub mean_net_bps_bgb: Option<f64>,
    pub mean_gross_bps: Option<f64>,
    pub win_rate: Option<f64>,
    pub pnl_usd: f64,
    pub pnl_usd_bgb: f64,
    pub days_observed: f64,
    pub trades_per_day: Option<f64>,
    pub trades_per_asset_day: Option<f64>,
    /// 95 % bootstrap interval of the mean net bps (fee model), by UTC-day
    /// blocks; reported once there are at least 30 trades.
    pub ci95_net_bps: Option<(f64, f64)>,
    pub ci95_net_bps_bgb: Option<(f64, f64)>,
    pub exits: BTreeMap<String, usize>,
}

pub fn trial_stats<'a>(
    trades: impl IntoIterator<Item = &'a GridTrade>,
    started_at: f64,
    now: f64,
    assets: usize,
) -> TrialStats {
    let trades: Vec<&GridTrade> = trades.into_iter().collect();
    let n = trades.len();
    let days = ((now - started_at) / DAY_SECONDS).max(0.0);
    let mut stats = TrialStats {
        trades: n,
        days_observed: days,
        ..TrialStats::default()
    };
    for trade in &trades {
        *stats
            .exits
            .entry(exit_label(trade.reason).to_string())
            .or_default() += 1;
    }
    if n == 0 {
        return stats;
    }
    let mean = |pick: fn(&GridTrade) -> f64| {
        trades.iter().map(|trade| pick(trade)).sum::<f64>() / n as f64
    };
    stats.mean_net_bps = Some(mean(|trade| trade.net_bps));
    stats.mean_net_bps_bgb = Some(mean(|trade| trade.net_bps_bgb));
    stats.mean_gross_bps = Some(mean(|trade| trade.gross_bps));
    stats.win_rate =
        Some(trades.iter().filter(|trade| trade.net_bps > 0.0).count() as f64 / n as f64);
    stats.pnl_usd = trades.iter().map(|trade| trade.pnl_usd).sum();
    stats.pnl_usd_bgb = trades.iter().map(|trade| trade.pnl_usd_bgb).sum();
    if days >= 1.0 / 24.0 {
        stats.trades_per_day = Some(n as f64 / days);
        if assets > 0 {
            stats.trades_per_asset_day = Some(n as f64 / days / assets as f64);
        }
    }
    if n >= MIN_TRADES_FOR_CI {
        stats.ci95_net_bps = bootstrap_mean_ci(&trades, |trade| trade.net_bps);
        stats.ci95_net_bps_bgb = bootstrap_mean_ci(&trades, |trade| trade.net_bps_bgb);
    }
    stats
}

fn exit_label(reason: ExitReason) -> &'static str {
    match reason {
        ExitReason::Target => "target",
        ExitReason::Stop => "stop",
        ExitReason::Age => "age",
        ExitReason::Halt => "halt",
    }
}

/// 95 % percentile interval of the mean, resampling whole UTC days of exits
/// (trades on one day are not independent); single trades when fewer than
/// five days have trades. Deterministic.
pub fn bootstrap_mean_ci(trades: &[&GridTrade], pick: fn(&GridTrade) -> f64) -> Option<(f64, f64)> {
    if trades.len() < MIN_TRADES_FOR_CI {
        return None;
    }
    let mut by_day: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for trade in trades {
        let entry = by_day.entry(utc_day(trade.closed_at)).or_default();
        entry.0 += pick(trade);
        entry.1 += 1.0;
    }
    let blocks: Vec<(f64, f64)> = if by_day.len() >= 5 {
        by_day.into_values().collect()
    } else {
        trades.iter().map(|trade| (pick(trade), 1.0)).collect()
    };
    let mut rng = StdRng::seed_from_u64(BOOTSTRAP_SEED);
    let mut means = Vec::with_capacity(BOOTSTRAP_REPLICATES);
    for _ in 0..BOOTSTRAP_REPLICATES {
        let (mut sum, mut count) = (0.0, 0.0);
        for _ in 0..blocks.len() {
            let (block_sum, block_count) = blocks[rng.random_range(0..blocks.len())];
            sum += block_sum;
            count += block_count;
        }
        if count > 0.0 {
            means.push(sum / count);
        }
    }
    if means.is_empty() {
        return None;
    }
    means.sort_by(f64::total_cmp);
    let at = |q: f64| means[((means.len() - 1) as f64 * q).round() as usize];
    Some((at(0.025), at(0.975)))
}

/// The live-readiness verdict. Advisory: nothing reads it to switch modes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Readiness {
    /// `collecting`, `meets_bar` or `below_bar`.
    pub status: &'static str,
    pub trades: usize,
    pub required_trades: usize,
    pub mean_net_bps: Option<f64>,
    pub required_net_bps: f64,
    pub ci95_low_bps: Option<f64>,
    pub note: &'static str,
}

pub fn readiness(stats: &TrialStats, config: &MakerGridConfig) -> Readiness {
    let status = match stats.mean_net_bps {
        _ if stats.trades < config.readiness_min_trades => "collecting",
        Some(mean) if mean > config.readiness_min_net_bps => "meets_bar",
        _ => "below_bar",
    };
    Readiness {
        status,
        trades: stats.trades,
        required_trades: config.readiness_min_trades,
        mean_net_bps: stats.mean_net_bps,
        required_net_bps: config.readiness_min_net_bps,
        ci95_low_bps: stats.ci95_net_bps.map(|ci| ci.0),
        note: "advisory: live mode needs an explicit configuration change and never switches on by itself",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> MakerGridConfig {
        let mut config = MakerGridConfig {
            enabled: true,
            assets: vec!["SOL".into()],
            vol_gate_bps: 100.0,
            spacing_floor_bps: 100.0,
            spacing_sigma_multiple: 1.0,
            levels: 3,
            level_usd: 8.0,
            lot_max_age_minutes: 0,
            stop_spacings: 0.0,
            ..MakerGridConfig::default()
        };
        config.normalise(1.0, 25.0);
        config
    }

    fn bar(minute: u64, open: f64, high: f64, low: f64, close: f64) -> MinuteBar {
        MinuteBar {
            open_time: 1_800_000_000.0 + minute as f64 * 60.0,
            open,
            high,
            low,
            close,
        }
    }

    fn limits() -> StepLimits {
        StepLimits {
            allow_new_buys: true,
            capacity_usd: 1_000.0,
        }
    }

    const STRICT: FillRule = FillRule {
        trade_through_bps: 0.0,
    };
    const TICK: f64 = 0.01;

    /// A book anchored at 100 with a 1 % spacing and the gate open.
    fn open_book(config: &MakerGridConfig) -> GridBook {
        let mut book = GridBook::new(config.levels);
        book.initialise(&bar(0, 100.0, 100.0, 100.0, 100.0), Some(150.0), config);
        assert!((book.spacing - 0.015).abs() < 1e-12, "1 x 150 bps vol");
        book.spacing = 0.01;
        book
    }

    #[test]
    fn defaults_are_off_paper_and_the_research_configuration() {
        let config = MakerGridConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.mode, MakerGridMode::Paper);
        assert_eq!(config.vol_gate_bps, 100.0);
        assert_eq!(config.spacing_sigma_multiple, 3.0);
        assert_eq!(config.levels, 3);
        assert_eq!(config.lot_max_age_minutes, 1_440);
        assert_eq!(config.stop_spacings, 5.0);
        assert_eq!(config.fee_bps, 20.0);
        assert_eq!(config.bgb_fee_bps, 16.0);
        assert_eq!(config.daily_loss_limit_usd, 2.0);
        assert!(config.live_requires_readiness);
        assert!(config.levels as f64 * config.level_usd <= config.inventory_cap_usd);
    }

    #[test]
    fn normalise_keeps_levels_inside_micro_limits_and_the_coin_cap() {
        let mut config = MakerGridConfig {
            enabled: true,
            assets: vec![
                " sol".into(),
                "SOL".into(),
                "bad-asset".into(),
                "usdt".into(),
            ],
            levels: 9,
            level_usd: 40.0,
            inventory_cap_usd: 25.0,
            mode: MakerGridMode::Live,
            ..MakerGridConfig::default()
        };
        config.normalise(1.0, 25.0);
        assert_eq!(config.assets, vec!["SOL".to_string()]);
        assert_eq!(config.level_usd, 25.0, "clamped to the micro-trade maximum");
        assert_eq!(config.levels, 1, "one 25 USD level fits a 25 USD cap");
        assert_eq!(
            config.mode,
            MakerGridMode::Paper,
            "bad config never stays live"
        );
        assert!(!config.config_errors.is_empty());

        let mut config = MakerGridConfig {
            enabled: true,
            assets: vec!["BTC".into()],
            mode: MakerGridMode::Live,
            ..MakerGridConfig::default()
        };
        config.normalise(1.0, 25.0);
        assert!(config.config_errors.is_empty());
        assert!(config.is_live());
    }

    #[test]
    fn realised_vol_needs_a_full_window() {
        let bars: Vec<MinuteBar> = (0..5)
            .map(|minute| {
                let price = 100.0 * (1.0f64 + 0.01).powi(minute as i32);
                bar(minute, price, price, price, price)
            })
            .collect();
        assert!(realised_vol_bps(&bars, 3, 4).is_none());
        let vol = realised_vol_bps(&bars, 4, 4).unwrap();
        let one = (1.01f64).ln() * 1e4;
        assert!((vol - one * 2.0).abs() < 1e-6, "sqrt(4) x one return");
    }

    #[test]
    fn touching_a_buy_limit_is_not_a_fill_trading_through_is() {
        let config = config();
        let mut book = open_book(&config);
        let level0 = book.level_price(0);
        assert!((level0 - 99.0).abs() < 1e-9);
        // Low exactly at the limit: a touch, no fill.
        let closed = book.step(
            &bar(1, 100.0, 100.0, 99.0, 99.5),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(closed.is_empty() && book.is_flat());
        // One tick through: fills at the limit price.
        book.step(
            &bar(2, 99.5, 99.6, 98.985, 99.2),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        let lot = book.lots[0].clone().expect("level 0 filled");
        assert_eq!(lot.buy_price, level0);
        assert!(lot.entry_maker);
        assert!((lot.target - 99.0 * 1.01).abs() < 1e-9);
        // A stricter rule needs 5 bps through.
        let mut strict = open_book(&config);
        strict.step(
            &bar(1, 100.0, 100.0, 98.985, 99.2),
            Some(150.0),
            &config,
            FillRule {
                trade_through_bps: 5.0,
            },
            TICK,
            &mut limits(),
        );
        assert!(strict.is_flat(), "1.5 bps through is not 5 bps");
    }

    #[test]
    fn a_filled_buy_sells_at_its_target_in_a_later_bar_only() {
        let config = config();
        let mut book = open_book(&config);
        // Fills level 0 and, in the same bar, trades above the target: no sale yet.
        let closed = book.step(
            &bar(1, 100.0, 100.5, 98.9, 99.5),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(closed.is_empty());
        assert!(book.lots[0].is_some());
        let closed = book.step(
            &bar(2, 99.5, 100.1, 99.4, 99.8),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(closed.len(), 1);
        let sale = &closed[0];
        assert!(sale.exit_maker);
        assert_eq!(sale.reason, ExitReason::Target);
        assert!((sale.exit_price - 99.99).abs() < 1e-9);
        let trade = score_trade(sale, "SOL", "strict", &config);
        // +100 bps gross, two maker fees of 20 bps.
        assert!((trade.gross_bps - 100.0).abs() < 1e-6);
        assert!((trade.net_bps - (1.01 * (1.0 - 0.002) / 1.002 - 1.0) * 1e4).abs() < 1e-6);
        assert!(trade.net_bps_bgb > trade.net_bps);
    }

    #[test]
    fn the_gate_stops_new_buys_and_resets_a_flat_anchor() {
        let config = config();
        let mut book = open_book(&config);
        // Gate closes at this close (vol 50 < 100).
        book.step(
            &bar(1, 100.0, 100.0, 99.5, 99.6),
            Some(50.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(!book.buys_on);
        assert_eq!(
            book.anchor, 99.6,
            "flat book with a closed gate follows the price"
        );
        // The next bar crashes through every level: nothing fills.
        book.step(
            &bar(2, 99.6, 99.6, 90.0, 91.0),
            Some(50.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(book.is_flat());
    }

    #[test]
    fn the_anchor_trails_up_only_while_flat() {
        let config = config();
        let mut book = open_book(&config);
        book.step(
            &bar(1, 100.0, 101.0, 99.8, 101.0),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(book.anchor, 101.0);
        // Price dips between the anchor and level 0: anchor stays.
        book.step(
            &bar(2, 101.0, 101.0, 100.5, 100.6),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(book.anchor, 101.0);
    }

    #[test]
    fn a_buy_limit_above_the_last_close_is_never_placed() {
        let config = config();
        let mut book = open_book(&config);
        book.buys_on = false;
        // Not flat-reset because buys are off: emulate a stale anchor.
        book.last_close = 98.0; // below level 0 (99) and level 1 (98.01)
        book.buys_on = true;
        book.step(
            &bar(1, 98.0, 98.0, 97.0, 97.5),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(
            book.lots[0].is_none() && book.lots[1].is_none(),
            "limits above the market"
        );
        assert!(
            book.lots[2].is_some(),
            "level 2 (97.03) was below the last close"
        );
    }

    #[test]
    fn expiry_and_stop_sell_everything_at_the_next_open() {
        let mut config = config();
        config.lot_max_age_minutes = 3;
        let mut book = open_book(&config);
        book.step(
            &bar(1, 100.0, 100.0, 98.9, 99.0),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(book.lots[0].is_some());
        book.step(
            &bar(2, 99.0, 99.2, 98.995, 99.1),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        book.step(
            &bar(3, 99.1, 99.2, 99.0, 99.1),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(
            book.pending_liquidation,
            Some(ExitReason::Age),
            "3 minutes old at this close"
        );
        let closed = book.step(
            &bar(4, 98.7, 99.0, 98.6, 98.8),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].reason, ExitReason::Age);
        assert!(!closed[0].exit_maker);
        assert_eq!(closed[0].exit_price, 98.7);
        // Re-anchored at the liquidation price, then (flat) trailed up to the close.
        assert_eq!(book.anchor, 98.8);

        let mut config = self::config();
        config.stop_spacings = 1.0;
        let mut book = open_book(&config);
        book.step(
            &bar(1, 100.0, 100.0, 98.9, 99.0),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        // Deepest level 97.0299; stop one spacing below: 96.06.
        book.step(
            &bar(2, 99.0, 99.0, 95.0, 95.5),
            Some(50.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(book.pending_liquidation, Some(ExitReason::Stop));
        let closed = book.step(
            &bar(3, 95.4, 95.6, 95.0, 95.2),
            Some(50.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert!(
            closed
                .iter()
                .all(|sale| sale.reason == ExitReason::Stop && !sale.exit_maker)
        );
        assert!(book.is_flat());
    }

    #[test]
    fn capacity_and_the_loss_switch_limit_new_buys() {
        let config = config();
        let mut book = open_book(&config);
        let mut tight = StepLimits {
            allow_new_buys: true,
            capacity_usd: 10.0,
        };
        book.step(
            &bar(1, 100.0, 100.0, 96.0, 96.5),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut tight,
        );
        assert_eq!(
            book.lots.iter().flatten().count(),
            1,
            "room for one 8 USD level"
        );
        let mut halted = StepLimits {
            allow_new_buys: false,
            capacity_usd: 1_000.0,
        };
        let mut book = open_book(&config);
        book.step(
            &bar(1, 100.0, 100.0, 96.0, 96.5),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut halted,
        );
        assert!(book.is_flat());

        let mut switch = DailyLossSwitch::default();
        let day = 1_800_000_000.0;
        assert!(switch.allows_buys(day));
        switch.record(-1.5, day, 2.0);
        assert!(switch.allows_buys(day));
        switch.record(-0.6, day + 60.0, 2.0);
        assert!(!switch.allows_buys(day + 120.0));
        assert!(
            switch.allows_buys(day + DAY_SECONDS),
            "a new UTC day resets it"
        );
        assert_eq!(switch.trips, 1);
    }

    #[test]
    fn stats_report_ci_only_from_thirty_trades_and_readiness_is_advisory() {
        let config = config();
        let trade = |index: usize, net: f64| GridTrade {
            asset: "SOL".into(),
            book: "strict".into(),
            level: 0,
            opened_at: 1_800_000_000.0 + index as f64 * 3_600.0,
            closed_at: 1_800_000_000.0 + index as f64 * 3_600.0 + 600.0,
            buy_price: 100.0,
            sell_price: 101.0,
            qty: 0.08,
            cost_usd: 8.0,
            entry_maker: true,
            exit_maker: true,
            reason: ExitReason::Target,
            gross_bps: net + 40.0,
            net_bps: net,
            net_bps_bgb: net + 8.0,
            pnl_usd: 8.0 * net / 1e4,
            pnl_usd_bgb: 8.0 * (net + 8.0) / 1e4,
        };
        let few: Vec<GridTrade> = (0..10).map(|index| trade(index, 20.0)).collect();
        let start = 1_800_000_000.0;
        let stats = trial_stats(&few, start, start + 2.0 * DAY_SECONDS, 2);
        assert_eq!(stats.trades, 10);
        assert_eq!(stats.mean_net_bps, Some(20.0));
        assert!(stats.ci95_net_bps.is_none());
        assert_eq!(stats.trades_per_day, Some(5.0));
        assert_eq!(stats.trades_per_asset_day, Some(2.5));
        assert_eq!(readiness(&stats, &config).status, "collecting");

        let many: Vec<GridTrade> = (0..400)
            .map(|index| trade(index, if (index / 24) % 3 == 0 { -20.0 } else { 40.0 }))
            .collect();
        let stats = trial_stats(&many, start, start + 20.0 * DAY_SECONDS, 2);
        let (low, high) = stats.ci95_net_bps.unwrap();
        let mean = stats.mean_net_bps.unwrap();
        assert!(low < mean && mean < high);
        assert!((mean - 18.4).abs() < 1e-9);
        assert_eq!(stats.win_rate, Some(0.64));
        assert_eq!(readiness(&stats, &config).status, "meets_bar");
        // Deterministic.
        assert_eq!(
            trial_stats(&many, start, start + 20.0 * DAY_SECONDS, 2),
            stats
        );
        let losing: Vec<GridTrade> = (0..400).map(|index| trade(index, 5.0)).collect();
        assert_eq!(
            readiness(
                &trial_stats(&losing, start, start + 20.0 * DAY_SECONDS, 2),
                &config
            )
            .status,
            "below_bar"
        );
    }

    #[test]
    fn a_sell_limit_that_would_cross_goes_to_market_next_open() {
        let config = config();
        let mut book = open_book(&config);
        // Fills level 0 at 99 and closes above its 99.99 target.
        book.step(
            &bar(1, 100.0, 100.5, 98.9, 100.2),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(book.pending_sells, vec![0]);
        let closed = book.step(
            &bar(2, 100.1, 100.3, 100.0, 100.2),
            Some(150.0),
            &config,
            STRICT,
            TICK,
            &mut limits(),
        );
        assert_eq!(closed.len(), 1);
        assert!(!closed[0].exit_maker);
        assert_eq!(closed[0].exit_price, 100.1);
    }
}
