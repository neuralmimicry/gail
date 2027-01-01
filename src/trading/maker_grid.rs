//! Bridge glue for the volatility-gated maker grid (`trading.maker_grid`).
//!
//! The rule and its paper fill model are pure and live in
//! [`super::quantitative::maker_grid`]. This module:
//!
//! * runs the grid on its own one-minute loop, independent of (and never
//!   blocking) the 180-900 s evaluation loop: it reads the venues' public
//!   one-minute candles, never OctoBot, in paper mode;
//! * keeps two paper books per coin (the strict one-tick trade-through rule
//!   and a stricter shadow rule) and a bounded ledger of their round trips,
//!   persisted next to the trading state;
//! * reports the trial on `/v1/trading/status` (`maker_grid`) and
//!   `/v1/trading/maker-grid`, with net bps per round trip at the 0.2 % fee
//!   and the 0.16 % BGB fee, trades per day, cumulative paper USDT, win rate,
//!   a bootstrap interval from 30 trades and the live-readiness verdict;
//! * in live mode only (explicit configuration, never automatic), rests real
//!   post-only limit orders through OctoBot, polls and cancels them, handles
//!   partial fills, sells expired or stopped lots at market, stops new buys
//!   for the UTC day after a 2 USD realised loss, and tags every fill
//!   `strategy: maker_grid` for the live-trial watchdog.
//!
//! Paper round trips are not fills, so they never enter the bridge's trade
//! history; only live fills do.

use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    sync::{Mutex, watch},
    task::JoinHandle,
    time::MissedTickBehavior,
};
use tracing::{info, warn};

use super::config::TradingConfig;
use super::now_ts;
use super::octobot::{
    CancelOutcome, LimitOrderError, LimitOrderRequest, OctobotClient, OctobotOrder,
    OctobotOrderResult, OrderLifecycle, OrderPlacementError, OrderStatusReport, PlacedLimitOrder,
};
use super::quantitative::maker_grid::{
    DailyLossSwitch, ExitReason, FillRule, GridBook, GridTrade, MINUTE_SECONDS, MakerGridConfig,
    MinuteBar, Readiness, StepLimits, TrialStats, leg_cost_bps, readiness, realised_vol_bps,
    round_trip_net_bps, score_trade, trial_stats,
};
use super::state::{ExecutedTrade, SharedTradingState, TradeAction, TradeRecordSource};
use super::venue_candles::VenueCandleClient;
use super::venue_order_rules::VenueOrderRules;

/// `strategy` tag on live fills.
pub const STRATEGY_TAG: &str = "maker_grid";
const STATE_FILE: &str = "maker_grid_state.json";
const STATE_VERSION: u32 = 1;
const FETCH_PARALLEL: usize = 4;
/// About three hours of bars: enough for the volatility window and to catch
/// up after a short outage.
const BARS_PER_FETCH: usize = 200;
const TICK_REFRESH_SECONDS: f64 = 86_400.0;
const CYCLE_FETCH_DEADLINE_SECONDS: u64 = 40;
const STATUS_RECENT_TRADES: usize = 20;
const ENDPOINT_RECENT_TRADES: usize = 500;
/// A placement with an unknown outcome is looked for in the open orders for
/// this long before the level is considered empty again.
const UNCERTAIN_ORDER_GRACE_SECONDS: f64 = 180.0;
/// An order OctoBot does not know yet (accepted, not synced) is kept this long.
const UNKNOWN_ORDER_GRACE_SECONDS: f64 = 600.0;
/// Resting buys are replaced after a re-anchor only when the level moved by
/// more than this share of a spacing.
const REANCHOR_REPLACE_FRACTION: f64 = 0.25;
/// Buy limits rest at least this far below the last close (post-only guard).
const BUY_BELOW_CLOSE_BPS: f64 = 1.0;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// A resting live order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveOrder {
    pub id: String,
    pub exchange_order_id: Option<String>,
    pub price: f64,
    pub qty: f64,
    /// Base quantity filled so far.
    pub filled: f64,
    pub average: Option<f64>,
    pub placed_at: f64,
    /// When OctoBot last said it had no record of the order.
    pub unknown_since: Option<f64>,
}

/// Coins held by the live grid at one level.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveLot {
    pub qty: f64,
    pub buy_price: f64,
    pub cost_usd: f64,
    pub opened_at: f64,
    pub target: f64,
    /// Below the venue's minimum: cannot rest a sell; sold with the next
    /// liquidation or left as dust.
    pub dust: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveLevel {
    pub buy: Option<LiveOrder>,
    pub lot: Option<LiveLot>,
    pub sell: Option<LiveOrder>,
    /// A placement whose outcome is unknown: (side, price, qty, since).
    pub uncertain: Option<(String, f64, f64, f64)>,
}

impl LiveLevel {
    fn is_idle(&self) -> bool {
        self.buy.is_none() && self.lot.is_none() && self.sell.is_none() && self.uncertain.is_none()
    }
}

/// One coin's live grid: its own anchor and gate (live fills differ from
/// paper fills) and per-level orders.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveGrid {
    pub anchor: f64,
    pub spacing: f64,
    pub buys_on: bool,
    pub levels: Vec<LiveLevel>,
}

impl LiveGrid {
    pub fn has_exposure(&self) -> bool {
        self.levels.iter().any(|level| !level.is_idle())
    }

    pub fn inventory_usd(&self) -> f64 {
        self.levels
            .iter()
            .map(|level| {
                level.lot.as_ref().map_or(0.0, |lot| lot.cost_usd)
                    + level
                        .buy
                        .as_ref()
                        .map_or(0.0, |order| order.price * order.qty)
            })
            .sum()
    }

    fn level_price(&self, level: usize) -> f64 {
        self.anchor * (1.0 - self.spacing).powi(level as i32 + 1)
    }

    fn holds_coins(&self) -> bool {
        self.levels.iter().any(|level| {
            level.lot.is_some() || level.buy.as_ref().is_some_and(|order| order.filled > 0.0)
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssetGrid {
    pub strict: GridBook,
    pub shadow: Option<GridBook>,
    pub live: LiveGrid,
    pub tick: f64,
    pub tick_fetched_at: f64,
    pub last_vol_bps: Option<f64>,
    pub last_close: f64,
    pub last_error: Option<String>,
}

/// The whole trial, persisted as one JSON file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MakerGridState {
    pub version: u32,
    pub started_at: f64,
    pub assets: BTreeMap<String, AssetGrid>,
    /// Closed paper round trips of the strict and shadow books (bounded).
    pub paper_trades: VecDeque<GridTrade>,
    /// Closed live round trips (bounded).
    pub live_trades: VecDeque<GridTrade>,
    pub strict_switch: DailyLossSwitch,
    pub shadow_switch: DailyLossSwitch,
    pub live_switch: DailyLossSwitch,
    pub cycles: u64,
    pub last_cycle_at: f64,
    pub last_cycle_ms: f64,
    pub last_cycle_error: Option<String>,
    pub live_blocked_reason: Option<String>,
    /// Round trips dropped from the bounded ledger (counted, not scored).
    pub trades_dropped: u64,
}

impl MakerGridState {
    fn push_trade(&mut self, trade: GridTrade, max: usize) {
        let ledger = if trade.book == "live" {
            &mut self.live_trades
        } else {
            &mut self.paper_trades
        };
        ledger.push_back(trade);
        while ledger.len() > max {
            ledger.pop_front();
            self.trades_dropped += 1;
        }
    }

    fn book_stats(&self, book: &str, now: f64, assets: usize) -> TrialStats {
        let trades = self
            .paper_trades
            .iter()
            .chain(self.live_trades.iter())
            .filter(|trade| trade.book == book);
        trial_stats(trades, self.started_at, now, assets)
    }
}

pub type SharedMakerGrid = Arc<Mutex<MakerGridState>>;

pub fn state_path(config: &TradingConfig) -> PathBuf {
    let grid = &config.maker_grid;
    if !grid.data_path.trim().is_empty() {
        return PathBuf::from(grid.data_path.trim());
    }
    let base = Path::new(&config.data_path);
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(STATE_FILE),
        _ => PathBuf::from(STATE_FILE),
    }
}

pub async fn load_state(path: &Path) -> MakerGridState {
    match tokio::fs::read(path).await {
        Ok(bytes) => match serde_json::from_slice::<MakerGridState>(&bytes) {
            Ok(state) => state,
            Err(error) => {
                // Keep the unreadable file for inspection; start afresh.
                let aside = path.with_extension(format!("unreadable-{}.json", now_ts() as u64));
                warn!(%error, path = %path.display(), aside = %aside.display(), "trading: maker grid state unreadable");
                let _ = tokio::fs::rename(path, &aside).await;
                MakerGridState::default()
            }
        },
        Err(_) => MakerGridState::default(),
    }
}

async fn save_state(path: &Path, state: &MakerGridState) -> Result<(), String> {
    let bytes = serde_json::to_vec(state).map_err(|error| error.to_string())?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| error.to_string())?;
    }
    let tmp = path.with_extension("json.tmp");
    tokio::fs::write(&tmp, bytes)
        .await
        .map_err(|error| error.to_string())?;
    tokio::fs::rename(&tmp, path)
        .await
        .map_err(|error| error.to_string())
}

// ---------------------------------------------------------------------------
// Paper processing (pure)
// ---------------------------------------------------------------------------

/// Free cost per book kind across coins.
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    pub strict: f64,
    pub shadow: f64,
}

impl Capacity {
    pub fn from_state(state: &MakerGridState, config: &MakerGridConfig) -> Self {
        let strict: f64 = state
            .assets
            .values()
            .map(|grid| grid.strict.inventory_usd())
            .sum();
        let shadow: f64 = state
            .assets
            .values()
            .filter_map(|grid| grid.shadow.as_ref())
            .map(GridBook::inventory_usd)
            .sum();
        Self {
            strict: (config.max_total_inventory_usd - strict).max(0.0),
            shadow: (config.max_total_inventory_usd - shadow).max(0.0),
        }
    }
}

/// Feed newly closed bars to one coin's paper books. On first sight only the
/// newest bar initialises the books (no replay of history).
pub fn process_paper(
    state: &mut MakerGridState,
    asset: &str,
    bars: &[MinuteBar],
    config: &MakerGridConfig,
    capacity: &mut Capacity,
) -> usize {
    let levels = config.levels_now();
    let shadow_on = config.shadow_trade_through_bps > 0.0;
    let mut produced = Vec::new();
    {
        let grid = state
            .assets
            .entry(asset.to_string())
            .or_insert_with(|| AssetGrid {
                strict: GridBook::new(levels),
                shadow: shadow_on.then(|| GridBook::new(levels)),
                ..AssetGrid::default()
            });
        if shadow_on && grid.shadow.is_none() {
            grid.shadow = Some(GridBook::new(levels));
        }
        let start = if grid.strict.is_initialised() {
            bars.iter()
                .position(|bar| bar.open_time > grid.strict.last_bar_open)
                .unwrap_or(bars.len())
        } else {
            bars.len().saturating_sub(1)
        };
        let strict_rule = FillRule {
            trade_through_bps: config.trade_through_bps,
        };
        let shadow_rule = FillRule {
            trade_through_bps: config.shadow_trade_through_bps,
        };
        for index in start..bars.len() {
            let bar = &bars[index];
            let vol = realised_vol_bps(bars, index, config.vol_window_minutes);
            let now = bar.close_time();
            let mut limits = StepLimits {
                allow_new_buys: state.strict_switch.allows_buys(now),
                capacity_usd: capacity.strict,
            };
            let closed = grid
                .strict
                .step(bar, vol, config, strict_rule, grid.tick, &mut limits);
            capacity.strict = limits.capacity_usd;
            for closed in closed {
                let trade = score_trade(&closed, asset, "strict", config);
                state
                    .strict_switch
                    .record(trade.pnl_usd, now, config.daily_loss_limit_usd);
                capacity.strict += trade.cost_usd;
                produced.push(trade);
            }
            if let Some(shadow) = grid.shadow.as_mut() {
                let mut limits = StepLimits {
                    allow_new_buys: state.shadow_switch.allows_buys(now),
                    capacity_usd: capacity.shadow,
                };
                let closed = shadow.step(bar, vol, config, shadow_rule, grid.tick, &mut limits);
                capacity.shadow = limits.capacity_usd;
                for closed in closed {
                    let trade = score_trade(&closed, asset, "shadow", config);
                    state
                        .shadow_switch
                        .record(trade.pnl_usd, now, config.daily_loss_limit_usd);
                    capacity.shadow += trade.cost_usd;
                    produced.push(trade);
                }
            }
            grid.last_vol_bps = vol;
            grid.last_close = bar.close;
        }
    }
    let count = produced.len();
    for trade in produced {
        state.push_trade(trade, config.max_trade_log);
    }
    count
}

// ---------------------------------------------------------------------------
// Live execution
// ---------------------------------------------------------------------------

/// The order operations the live grid needs; OctoBot in production, a fake
/// in tests.
pub(crate) trait GridOrderPort {
    async fn place_limit(
        &self,
        request: &LimitOrderRequest,
    ) -> Result<PlacedLimitOrder, LimitOrderError>;
    async fn order_status(&self, id: &str) -> Result<Option<OrderStatusReport>, String>;
    async fn cancel(&self, id: &str) -> Result<CancelOutcome, String>;
    async fn open_orders(&self) -> Result<Vec<OctobotOrder>, String>;
    /// Sell `amount_usd` at market; `reference_price` lets the venue order
    /// rules check the quantity it rounds down to.
    async fn market_sell(
        &self,
        exchange: &str,
        symbol: &str,
        amount_usd: f64,
        reference_price: f64,
    ) -> Result<OctobotOrderResult, OrderPlacementError>;
}

impl GridOrderPort for OctobotClient {
    async fn place_limit(
        &self,
        request: &LimitOrderRequest,
    ) -> Result<PlacedLimitOrder, LimitOrderError> {
        self.place_limit_order(request).await
    }
    async fn order_status(&self, id: &str) -> Result<Option<OrderStatusReport>, String> {
        self.get_order_status(id).await
    }
    async fn cancel(&self, id: &str) -> Result<CancelOutcome, String> {
        self.cancel_order_detailed(id).await
    }
    async fn open_orders(&self) -> Result<Vec<OctobotOrder>, String> {
        self.get_open_orders().await
    }
    async fn market_sell(
        &self,
        exchange: &str,
        symbol: &str,
        amount_usd: f64,
        reference_price: f64,
    ) -> Result<OctobotOrderResult, OrderPlacementError> {
        self.place_order_at(
            exchange,
            symbol,
            "sell",
            amount_usd,
            Some(reference_price),
            None,
        )
        .await
    }
}

/// What the live executor may do this cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LivePermit {
    /// Rest new buy limits.
    pub place_buys: bool,
    /// Free cost for new buys across coins.
    pub capacity_usd: f64,
}

/// A live fill, for the bridge's trade history.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveFill {
    pub side: TradeAction,
    pub price: f64,
    pub qty: f64,
    pub order_id: String,
    pub ts: f64,
}

#[derive(Debug, Default)]
pub struct LiveCycleReport {
    pub fills: Vec<LiveFill>,
    pub trades: Vec<GridTrade>,
    pub errors: Vec<String>,
    pub buys_placed: usize,
    pub capacity_used_usd: f64,
}

fn pair(asset: &str) -> String {
    format!("{asset}/USDT")
}

fn fill_price(report: &OrderStatusReport, order: &LiveOrder) -> f64 {
    report
        .average
        .or(report.price)
        .filter(|price| *price > 0.0)
        .unwrap_or(order.price)
}

#[allow(clippy::too_many_arguments)]
fn live_trade(
    asset: &str,
    lot: &LiveLot,
    qty: f64,
    exit_price: f64,
    exit_maker: bool,
    reason: ExitReason,
    now: f64,
    config: &MakerGridConfig,
) -> GridTrade {
    let cost_usd = lot.buy_price * qty;
    let net_at = |fee: f64| {
        round_trip_net_bps(
            lot.buy_price,
            exit_price,
            leg_cost_bps(true, fee, config.taker_slippage_bps),
            leg_cost_bps(exit_maker, fee, config.taker_slippage_bps),
        )
    };
    let (net_bps, net_bps_bgb) = (net_at(config.fee_bps), net_at(config.bgb_fee_bps));
    GridTrade {
        asset: asset.to_string(),
        book: "live".to_string(),
        level: 0,
        opened_at: lot.opened_at,
        closed_at: now,
        buy_price: lot.buy_price,
        sell_price: exit_price,
        qty,
        cost_usd,
        entry_maker: true,
        exit_maker,
        reason,
        gross_bps: (exit_price / lot.buy_price - 1.0) * 1e4,
        net_bps,
        net_bps_bgb,
        pnl_usd: cost_usd * net_bps / 1e4,
        pnl_usd_bgb: cost_usd * net_bps_bgb / 1e4,
    }
}

/// One live cycle for one coin, on the newest closed bar.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn live_cycle<P: GridOrderPort>(
    port: &P,
    grid: &mut AssetGrid,
    asset: &str,
    bar: &MinuteBar,
    vol_bps: Option<f64>,
    config: &MakerGridConfig,
    permit: LivePermit,
    now: f64,
) -> LiveCycleReport {
    let mut report = LiveCycleReport::default();
    let levels = config.levels_now();
    let live = &mut grid.live;
    if live.levels.len() < levels {
        live.levels.resize(levels, LiveLevel::default());
    }
    if live.anchor <= 0.0 {
        live.anchor = bar.close;
        live.spacing = config.spacing_fraction(vol_bps.unwrap_or(0.0));
    }
    let symbol = pair(asset);
    reconcile(port, live, asset, config, now, &mut report).await;
    set_targets(live);

    // Rule decisions at this close (mirrors `GridBook::step`).
    live.buys_on = config.gate_open(vol_bps);
    let mut liquidate: Option<ExitReason> = None;
    let lots: Vec<&LiveLot> = live
        .levels
        .iter()
        .filter_map(|level| level.lot.as_ref())
        .collect();
    if !lots.is_empty() {
        let deepest = live.level_price(live.levels.len() - 1);
        let oldest = lots
            .iter()
            .map(|lot| lot.opened_at)
            .fold(f64::INFINITY, f64::min);
        if config.stop_spacings > 0.0
            && bar.close < deepest * (1.0 - config.stop_spacings * live.spacing)
        {
            liquidate = Some(ExitReason::Stop);
        } else if config.lot_max_age_minutes > 0
            && now - oldest >= config.lot_max_age_minutes as f64 * MINUTE_SECONDS
        {
            liquidate = Some(ExitReason::Age);
        }
    }
    let buys_allowed = permit.place_buys && live.buys_on && liquidate.is_none();
    // Cancel resting buys that may no longer rest.
    if !buys_allowed {
        cancel_buys(port, &*live, &mut report).await;
    }
    if let Some(reason) = liquidate {
        liquidate_lots(port, live, asset, config, bar, reason, now, &mut report).await;
        live.anchor = bar.close;
        if let Some(vol) = vol_bps {
            live.spacing = config.spacing_fraction(vol);
        }
        return report;
    }
    // Re-anchor while holding nothing; resting buys that moved too far are
    // replaced (cancelled now, re-rested once the cancel is confirmed).
    if !live.holds_coins() && (!live.buys_on || bar.close > live.anchor) {
        let old_spacing = live.spacing;
        let old_prices: Vec<f64> = (0..live.levels.len())
            .map(|level| live.level_price(level))
            .collect();
        live.anchor = bar.close;
        if let Some(vol) = vol_bps {
            live.spacing = config.spacing_fraction(vol);
        }
        if buys_allowed {
            for (level, old) in old_prices.into_iter().enumerate() {
                let moved = (live.level_price(level) - old).abs() / old.max(f64::MIN_POSITIVE);
                if moved > REANCHOR_REPLACE_FRACTION * old_spacing.max(live.spacing)
                    && let Some(order) = live.levels[level].buy.clone()
                {
                    cancel_one_buy(port, &order, &mut report).await;
                }
            }
        }
    }
    // Rest a sell for every lot that has none.
    for level in live.levels.iter_mut() {
        let Some(lot) = level.lot.clone() else {
            continue;
        };
        if level.sell.is_some() || level.uncertain.is_some() || lot.dust {
            continue;
        }
        let request = LimitOrderRequest {
            exchange: config.exchange.clone(),
            symbol: symbol.clone(),
            side: "sell".to_string(),
            quantity: lot.qty,
            price: lot
                .target
                .max(bar.close * (1.0 + BUY_BELOW_CLOSE_BPS / 1e4)),
            post_only: true,
        };
        match port.place_limit(&request).await {
            Ok(placed) => level.sell = Some(new_order(&placed, &request, now)),
            Err(LimitOrderError::BelowVenueMinimum(_)) => {
                if let Some(lot) = level.lot.as_mut() {
                    lot.dust = true;
                }
            }
            Err(LimitOrderError::Refused(error)) => {
                report.errors.push(format!("{asset} sell refused: {error}"))
            }
            Err(LimitOrderError::Uncertain(error)) => {
                report
                    .errors
                    .push(format!("{asset} sell uncertain: {error}"));
                level.uncertain = Some(("sell".into(), request.price, request.quantity, now));
            }
        }
    }
    // Rest buys on idle levels.
    if buys_allowed {
        let mut capacity = permit.capacity_usd;
        for index in 0..live.levels.len() {
            let price = live.level_price(index);
            let level = &mut live.levels[index];
            if !level.is_idle() {
                continue;
            }
            if !(price > 0.0 && price < bar.close * (1.0 - BUY_BELOW_CLOSE_BPS / 1e4)) {
                continue;
            }
            if capacity + 1e-9 < config.level_usd {
                break;
            }
            let request = LimitOrderRequest {
                exchange: config.exchange.clone(),
                symbol: symbol.clone(),
                side: "buy".to_string(),
                quantity: config.level_usd / price,
                price,
                post_only: true,
            };
            match port.place_limit(&request).await {
                Ok(placed) => {
                    level.buy = Some(new_order(&placed, &request, now));
                    capacity -= config.level_usd;
                    report.capacity_used_usd += config.level_usd;
                    report.buys_placed += 1;
                }
                Err(LimitOrderError::Uncertain(error)) => {
                    report
                        .errors
                        .push(format!("{asset} buy uncertain: {error}"));
                    level.uncertain = Some(("buy".into(), price, request.quantity, now));
                    capacity -= config.level_usd;
                    report.capacity_used_usd += config.level_usd;
                }
                Err(error) => report
                    .errors
                    .push(format!("{asset} buy not placed: {error}")),
            }
        }
    }
    report
}

fn new_order(placed: &PlacedLimitOrder, request: &LimitOrderRequest, now: f64) -> LiveOrder {
    LiveOrder {
        id: placed.order_id.clone(),
        exchange_order_id: placed.exchange_order_id.clone(),
        price: request.price,
        qty: request.quantity,
        filled: 0.0,
        average: None,
        placed_at: now,
        unknown_since: None,
    }
}

/// Bring every tracked order up to date and turn fills into lots and trades.
async fn reconcile<P: GridOrderPort>(
    port: &P,
    live: &mut LiveGrid,
    asset: &str,
    config: &MakerGridConfig,
    now: f64,
    report: &mut LiveCycleReport,
) {
    let symbol = pair(asset);
    // Adopt or forget placements whose outcome was unknown.
    if live.levels.iter().any(|level| level.uncertain.is_some()) {
        match port.open_orders().await {
            Ok(open) => {
                for level in live.levels.iter_mut() {
                    let Some((side, price, qty, since)) = level.uncertain.clone() else {
                        continue;
                    };
                    let found = open.iter().find(|order| {
                        order.symbol.eq_ignore_ascii_case(&symbol)
                            && order.side.to_ascii_lowercase().contains(&side)
                            && order
                                .price
                                .is_some_and(|p| (p - price).abs() <= price * 1e-3)
                            && (order.amount - qty).abs() <= qty * 0.05
                    });
                    if let Some(order) = found {
                        let adopted = LiveOrder {
                            id: order.id.clone(),
                            exchange_order_id: None,
                            price,
                            qty,
                            filled: 0.0,
                            average: None,
                            placed_at: since,
                            unknown_since: None,
                        };
                        if side == "buy" {
                            level.buy = Some(adopted);
                        } else {
                            level.sell = Some(adopted);
                        }
                        level.uncertain = None;
                    } else if now - since > UNCERTAIN_ORDER_GRACE_SECONDS {
                        level.uncertain = None;
                    }
                }
            }
            Err(error) => report.errors.push(format!("{asset} open orders: {error}")),
        }
    }
    for level in live.levels.iter_mut() {
        // Buy side.
        if let Some(mut order) = level.buy.clone() {
            match port.order_status(&order.id).await {
                Ok(Some(status)) => {
                    order.unknown_since = None;
                    let price = fill_price(&status, &order);
                    order.filled = status.filled.max(order.filled);
                    order.average = Some(price);
                    if status.status.is_terminal() {
                        if order.filled > 0.0 {
                            add_to_lot(level, order.filled, price, now);
                            report.fills.push(LiveFill {
                                side: TradeAction::Buy,
                                price,
                                qty: order.filled,
                                order_id: order.id.clone(),
                                ts: now,
                            });
                        }
                        level.buy = None;
                    } else {
                        level.buy = Some(order);
                    }
                }
                Ok(None) => {
                    let since = *order.unknown_since.get_or_insert(now);
                    if now - since > UNKNOWN_ORDER_GRACE_SECONDS {
                        report.errors.push(format!(
                            "{asset} buy {} unknown to OctoBot; dropped",
                            order.id
                        ));
                        level.buy = None;
                    } else {
                        level.buy = Some(order);
                    }
                }
                Err(error) => report.errors.push(format!("{asset} buy status: {error}")),
            }
        }
        // Sell side.
        if let Some(mut order) = level.sell.clone() {
            match port.order_status(&order.id).await {
                Ok(Some(status)) => {
                    order.unknown_since = None;
                    let price = fill_price(&status, &order);
                    order.filled = status.filled.max(order.filled);
                    if status.status.is_terminal() {
                        if order.filled > 0.0
                            && let Some(lot) = level.lot.clone()
                        {
                            let qty = order.filled.min(lot.qty);
                            report.trades.push(live_trade(
                                asset,
                                &lot,
                                qty,
                                price,
                                true,
                                ExitReason::Target,
                                now,
                                config,
                            ));
                            report.fills.push(LiveFill {
                                side: TradeAction::Sell,
                                price,
                                qty,
                                order_id: order.id.clone(),
                                ts: now,
                            });
                            reduce_lot(level, qty);
                        }
                        level.sell = None;
                    } else {
                        level.sell = Some(order);
                    }
                }
                Ok(None) => {
                    let since = *order.unknown_since.get_or_insert(now);
                    if now - since > UNKNOWN_ORDER_GRACE_SECONDS {
                        report.errors.push(format!(
                            "{asset} sell {} unknown to OctoBot; dropped",
                            order.id
                        ));
                        level.sell = None;
                    } else {
                        level.sell = Some(order);
                    }
                }
                Err(error) => report.errors.push(format!("{asset} sell status: {error}")),
            }
        }
    }
}

fn add_to_lot(level: &mut LiveLevel, qty: f64, price: f64, now: f64) {
    match level.lot.as_mut() {
        Some(lot) => {
            let cost = lot.cost_usd + qty * price;
            lot.qty += qty;
            lot.cost_usd = cost;
            lot.buy_price = cost / lot.qty;
        }
        None => {
            level.lot = Some(LiveLot {
                qty,
                buy_price: price,
                cost_usd: qty * price,
                opened_at: now,
                target: 0.0,
                dust: false,
            });
        }
    }
}

fn reduce_lot(level: &mut LiveLevel, qty: f64) {
    if let Some(lot) = level.lot.as_mut() {
        lot.qty -= qty;
        lot.cost_usd = lot.buy_price * lot.qty.max(0.0);
        if lot.qty <= 1e-12 {
            level.lot = None;
        }
    }
}

/// Ask for a buy to be cancelled. The order stays tracked until a status
/// poll confirms how much filled before the cancel took effect.
async fn cancel_one_buy<P: GridOrderPort>(
    port: &P,
    order: &LiveOrder,
    report: &mut LiveCycleReport,
) {
    if let Err(error) = port.cancel(&order.id).await {
        report.errors.push(format!("cancel {}: {error}", order.id));
    }
}

async fn cancel_buys<P: GridOrderPort>(port: &P, live: &LiveGrid, report: &mut LiveCycleReport) {
    for level in &live.levels {
        if let Some(order) = &level.buy {
            cancel_one_buy(port, order, report).await;
        }
    }
}

/// Cancel every lot's sell, then sell the lots at market.
#[allow(clippy::too_many_arguments)]
async fn liquidate_lots<P: GridOrderPort>(
    port: &P,
    live: &mut LiveGrid,
    asset: &str,
    config: &MakerGridConfig,
    bar: &MinuteBar,
    reason: ExitReason,
    now: f64,
    report: &mut LiveCycleReport,
) {
    for level in live.levels.iter_mut() {
        let Some(lot) = level.lot.clone() else {
            continue;
        };
        if let Some(sell) = level.sell.clone() {
            match port.cancel(&sell.id).await {
                Ok(CancelOutcome::Cancelled) => level.sell = None,
                Ok(CancelOutcome::NothingToCancel {
                    order_status: OrderLifecycle::Cancelled,
                }) => level.sell = None,
                // Filled, pending or unknown: settle next cycle, never sell twice.
                Ok(_) => continue,
                Err(error) => {
                    report
                        .errors
                        .push(format!("{asset} cancel sell {}: {error}", sell.id));
                    continue;
                }
            }
        }
        let amount_usd = ((lot.qty * bar.close) * 100.0).floor() / 100.0;
        match port
            .market_sell(&config.exchange, &pair(asset), amount_usd, bar.close)
            .await
        {
            Ok(result) => {
                let price = result
                    .price
                    .filter(|price| *price > 0.0)
                    .unwrap_or(bar.close);
                report.trades.push(live_trade(
                    asset, &lot, lot.qty, price, false, reason, now, config,
                ));
                report.fills.push(LiveFill {
                    side: TradeAction::Sell,
                    price,
                    qty: lot.qty,
                    order_id: result.order_id,
                    ts: now,
                });
                level.lot = None;
            }
            Err(OrderPlacementError::BelowVenueMinimum(_)) => {
                if let Some(lot) = level.lot.as_mut() {
                    lot.dust = true;
                }
            }
            Err(OrderPlacementError::Refused(error) | OrderPlacementError::Failed(error)) => {
                report.errors.push(format!("{asset} market sell: {error}"));
            }
        }
    }
}

/// Set each new lot's sell target one spacing above its average buy.
fn set_targets(live: &mut LiveGrid) {
    let spacing = live.spacing;
    for level in live.levels.iter_mut() {
        if let Some(lot) = level.lot.as_mut()
            && lot.target <= 0.0
        {
            lot.target = lot.buy_price * (1.0 + spacing);
        }
    }
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

/// Why live orders may not be placed now, or `None` when they may.
pub fn live_block_reason(
    config: &TradingConfig,
    readiness: &Readiness,
    paused: bool,
) -> Option<String> {
    let grid = &config.maker_grid;
    if !grid.is_live() {
        return Some("mode is paper".to_string());
    }
    if !grid.config_errors.is_empty() {
        return Some(format!(
            "configuration errors: {}",
            grid.config_errors.join("; ")
        ));
    }
    if !(config.live_execution_enabled || config.live_execution_auto_gate_enabled) {
        return Some("operator live permission is off".to_string());
    }
    if paused {
        return Some("trading is paused".to_string());
    }
    if grid.live_requires_readiness && readiness.status != "meets_bar" {
        return Some(format!(
            "paper record is {} ({} trades; {} needed above {} bps)",
            readiness.status,
            readiness.trades,
            readiness.required_trades,
            readiness.required_net_bps
        ));
    }
    None
}

pub(super) fn spawn_loop(
    config: Arc<TradingConfig>,
    trading_state: SharedTradingState,
    grid_state: SharedMakerGrid,
    mut shutdown: watch::Receiver<()>,
) -> Option<JoinHandle<()>> {
    if !config.maker_grid.enabled || config.maker_grid.assets.is_empty() {
        return None;
    }
    let candles = VenueCandleClient::new(
        true,
        &config.venue_ticker_endpoints,
        config.venue_ticker_timeout_seconds,
    );
    // Every live order is checked against the venue's minimum order size
    // first; one below it is not sent (a lot then stays as dust).
    let octobot = OctobotClient::new(
        &config.octobot_base_url,
        config.octobot_password.as_deref(),
        config.octobot_timeout_seconds,
    )
    .with_venue_order_rules(VenueOrderRules::from_config(&config));
    let path = state_path(&config);
    Some(tokio::spawn(async move {
        {
            let restored = load_state(&path).await;
            let mut state = grid_state.lock().await;
            *state = restored;
            if state.started_at <= 0.0 {
                state.started_at = now_ts();
            }
            state.version = STATE_VERSION;
        }
        info!(
            assets = config.maker_grid.assets.len(),
            mode = config.maker_grid.mode.as_str(),
            "trading: maker grid loop started"
        );
        // First tick a few seconds after the next minute boundary, so the
        // bar that just closed is published.
        let now = now_ts();
        let wait = (MINUTE_SECONDS - now.rem_euclid(MINUTE_SECONDS)) + 3.0;
        let start = tokio::time::Instant::now() + Duration::from_secs_f64(wait);
        let mut tick = tokio::time::interval_at(
            start,
            Duration::from_secs(config.maker_grid.loop_interval_seconds),
        );
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                _ = tick.tick() => {},
            }
            run_cycle(
                &config,
                &trading_state,
                &grid_state,
                &candles,
                &octobot,
                &path,
            )
            .await;
        }
        let state = grid_state.lock().await.clone();
        let _ = save_state(&path, &state).await;
    }))
}

async fn fetch_all(
    config: &MakerGridConfig,
    candles: &VenueCandleClient,
    ticks_due: Vec<String>,
) -> (
    BTreeMap<String, Result<Vec<MinuteBar>, String>>,
    BTreeMap<String, f64>,
) {
    let exchange = config.exchange.clone();
    let bars = stream::iter(config.assets.clone())
        .map(|asset| {
            let exchange = exchange.clone();
            async move {
                let result = candles.minute_bars(&exchange, &asset, BARS_PER_FETCH).await;
                (asset, result)
            }
        })
        .buffer_unordered(FETCH_PARALLEL)
        .collect::<Vec<_>>();
    let ticks = stream::iter(ticks_due)
        .map(|asset| {
            let exchange = exchange.clone();
            async move { (asset.clone(), candles.price_tick(&exchange, &asset).await) }
        })
        .buffer_unordered(FETCH_PARALLEL)
        .collect::<Vec<_>>();
    let deadline = Duration::from_secs(CYCLE_FETCH_DEADLINE_SECONDS);
    let (bars, ticks) =
        match tokio::time::timeout(deadline, futures::future::join(bars, ticks)).await {
            Ok(result) => result,
            Err(_) => (Vec::new(), Vec::new()),
        };
    (
        bars.into_iter().collect(),
        ticks
            .into_iter()
            .filter_map(|(asset, tick)| tick.ok().map(|tick| (asset, tick)))
            .collect(),
    )
}

async fn run_cycle(
    config: &TradingConfig,
    trading_state: &SharedTradingState,
    grid_state: &SharedMakerGrid,
    candles: &VenueCandleClient,
    octobot: &OctobotClient,
    path: &Path,
) {
    let started = Instant::now();
    let grid_config = &config.maker_grid;
    // Work on a copy: the status API never waits behind network calls.
    let mut state = grid_state.lock().await.clone();
    let now = now_ts();
    let ticks_due = grid_config
        .assets
        .iter()
        .filter(|asset| {
            state.assets.get(*asset).is_none_or(|grid| {
                grid.tick <= 0.0 || now - grid.tick_fetched_at > TICK_REFRESH_SECONDS
            })
        })
        .cloned()
        .collect();
    let (bars, ticks) = fetch_all(grid_config, candles, ticks_due).await;
    let mut errors = Vec::new();
    let mut capacity = Capacity::from_state(&state, grid_config);
    let mut newest: BTreeMap<String, (MinuteBar, Option<f64>)> = BTreeMap::new();
    for asset in &grid_config.assets {
        match bars.get(asset) {
            Some(Ok(series)) => {
                process_paper(&mut state, asset, series, grid_config, &mut capacity);
                let grid = state
                    .assets
                    .get_mut(asset)
                    .expect("created by process_paper");
                if let Some(tick) = ticks.get(asset) {
                    grid.tick = *tick;
                    grid.tick_fetched_at = now;
                }
                grid.last_error = None;
                if let Some(last) = series.last() {
                    let vol =
                        realised_vol_bps(series, series.len() - 1, grid_config.vol_window_minutes);
                    newest.insert(asset.clone(), (*last, vol));
                }
            }
            Some(Err(error)) => {
                errors.push(format!("{asset}: {error}"));
                if let Some(grid) = state.assets.get_mut(asset) {
                    grid.last_error = Some(error.clone());
                }
            }
            None => errors.push(format!("{asset}: candle fetch timed out")),
        }
    }

    // Live: only by explicit configuration; existing live orders are always
    // managed (wound down) even after a switch back to paper.
    let assets = grid_config.assets.len();
    let strict_stats = state.book_stats("strict", now, assets);
    let verdict = readiness(&strict_stats, grid_config);
    let (paused, positions, held): (bool, usize, Vec<String>) =
        match tokio::time::timeout(Duration::from_millis(500), trading_state.0.lock()).await {
            Ok(current) => (
                current.paused,
                current.open_position_count(),
                current
                    .current_portfolio
                    .as_ref()
                    .map(|portfolio| {
                        portfolio
                            .currencies
                            .keys()
                            .map(|asset| asset.to_ascii_uppercase())
                            .collect()
                    })
                    .unwrap_or_default(),
            ),
            // Unknown: treat as paused for new risk.
            Err(_) => (true, usize::MAX, Vec::new()),
        };
    let block = live_block_reason(config, &verdict, paused);
    state.live_blocked_reason = block.clone();
    let any_live_exposure = state.assets.values().any(|grid| grid.live.has_exposure());
    if block.is_none() || any_live_exposure {
        let live_inventory: f64 = state
            .assets
            .values()
            .map(|grid| grid.live.inventory_usd())
            .sum();
        let mut capacity_usd = (grid_config.max_total_inventory_usd - live_inventory).max(0.0);
        let mut fills_to_record: Vec<(String, LiveFill)> = Vec::new();
        for (asset, (bar, vol)) in &newest {
            let switch_ok = state.live_switch.allows_buys(now);
            // A new coin must fit under max_open_positions.
            let new_position = !held.contains(asset);
            let positions_ok = !new_position || positions < config.max_open_positions;
            let permit = LivePermit {
                place_buys: block.is_none() && switch_ok && positions_ok,
                capacity_usd,
            };
            let Some(grid) = state.assets.get_mut(asset) else {
                continue;
            };
            if block.is_some() && !grid.live.has_exposure() {
                continue;
            }
            let mut report =
                live_cycle(octobot, grid, asset, bar, *vol, grid_config, permit, now).await;
            set_targets(&mut grid.live);
            capacity_usd = (capacity_usd - report.capacity_used_usd).max(0.0);
            errors.append(&mut report.errors);
            for trade in report.trades {
                state
                    .live_switch
                    .record(trade.pnl_usd, now, grid_config.daily_loss_limit_usd);
                state.push_trade(trade, grid_config.max_trade_log);
            }
            fills_to_record.extend(report.fills.into_iter().map(|fill| (asset.clone(), fill)));
        }
        if !fills_to_record.is_empty() {
            let mut current = trading_state.0.lock().await;
            for (asset, fill) in fills_to_record {
                current.record_trade(ExecutedTrade {
                    ts: fill.ts,
                    exchange: grid_config.exchange.clone(),
                    symbol: pair(&asset),
                    action: fill.side,
                    amount_usd: fill.price * fill.qty,
                    price: Some(fill.price),
                    order_id: Some(fill.order_id),
                    confidence: 1.0,
                    rationale: "maker grid (trading.maker_grid)".to_string(),
                    ai_votes: Value::Null,
                    fuzzy_confidence: 0.0,
                    ai_confidence: 0.0,
                    source: TradeRecordSource::Gail,
                    regime_overlay: None,
                    strategy: Some(STRATEGY_TAG.to_string()),
                });
            }
        }
    }

    state.cycles += 1;
    state.last_cycle_at = now;
    state.last_cycle_ms = started.elapsed().as_secs_f64() * 1e3;
    state.last_cycle_error = (!errors.is_empty()).then(|| errors.join("; "));
    if let Err(error) = save_state(path, &state).await {
        warn!(%error, "trading: maker grid state not saved");
    }
    *grid_state.lock().await = state;
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

fn stats_json(stats: &TrialStats) -> Value {
    json!(stats)
}

/// `/v1/trading/status` section (and the head of `/v1/trading/maker-grid`).
pub fn status_json(state: &MakerGridState, config: &TradingConfig, recent: usize) -> Value {
    let grid = &config.maker_grid;
    let now = now_ts();
    let assets = grid.assets.len();
    let strict = state.book_stats("strict", now, assets);
    let shadow = state.book_stats("shadow", now, assets);
    let live = state.book_stats("live", now, assets);
    let verdict = readiness(&strict, grid);
    let per_asset: BTreeMap<&String, Value> = state
        .assets
        .iter()
        .map(|(asset, asset_grid)| {
            let book = &asset_grid.strict;
            (
                asset,
                json!({
                    "anchor": book.anchor,
                    "spacing_bps": book.spacing * 1e4,
                    "gate_open": book.buys_on,
                    "vol_1h_bps": asset_grid.last_vol_bps,
                    "last_close": asset_grid.last_close,
                    "paper_inventory_usd": book.inventory_usd(),
                    "paper_lots": book.lots.iter().flatten().count(),
                    "tick": asset_grid.tick,
                    "gaps": book.gaps,
                    "live_inventory_usd": asset_grid.live.inventory_usd(),
                    "live_resting_orders": asset_grid.live.levels.iter().map(|level| usize::from(level.buy.is_some()) + usize::from(level.sell.is_some())).sum::<usize>(),
                    "last_error": asset_grid.last_error,
                }),
            )
        })
        .collect();
    let recent_trades: Vec<&GridTrade> = state
        .paper_trades
        .iter()
        .chain(state.live_trades.iter())
        .rev()
        .take(recent)
        .collect();
    json!({
        "enabled": grid.enabled,
        "mode": grid.mode.as_str(),
        "strategy_tag": STRATEGY_TAG,
        "exchange": grid.exchange,
        "assets": grid.assets,
        "config_errors": grid.config_errors,
        "rule": {
            "vol_window_minutes": grid.vol_window_minutes,
            "vol_gate_bps": grid.vol_gate_bps,
            "spacing_sigma_multiple": grid.spacing_sigma_multiple,
            "spacing_floor_bps": grid.spacing_floor_bps,
            "levels": grid.levels,
            "level_usd": grid.level_usd,
            "inventory_cap_usd": grid.inventory_cap_usd,
            "max_total_inventory_usd": grid.max_total_inventory_usd,
            "lot_max_age_minutes": grid.lot_max_age_minutes,
            "stop_spacings": grid.stop_spacings,
        },
        "fill_rules": {
            "strict": format!("trade through by max(1 tick, {} bps)", grid.trade_through_bps),
            "shadow": (grid.shadow_trade_through_bps > 0.0).then(|| format!("trade through by max(1 tick, {} bps)", grid.shadow_trade_through_bps)),
        },
        "cost_model": {
            "fee_bps": grid.fee_bps,
            "bgb_fee_bps": grid.bgb_fee_bps,
            "taker_slippage_bps": grid.taker_slippage_bps,
        },
        "started_at": state.started_at,
        "cycles": state.cycles,
        "last_cycle_at": state.last_cycle_at,
        "last_cycle_ms": state.last_cycle_ms,
        "last_cycle_error": state.last_cycle_error,
        "paper": {
            "strict": stats_json(&strict),
            "shadow": stats_json(&shadow),
        },
        "readiness": verdict,
        "kill_switch": {
            "daily_loss_limit_usd": grid.daily_loss_limit_usd,
            "strict": state.strict_switch,
            "shadow": state.shadow_switch,
            "live": state.live_switch,
        },
        "live": {
            "blocked_reason": state.live_blocked_reason,
            "stats": stats_json(&live),
            "inventory_usd": state.assets.values().map(|grid| grid.live.inventory_usd()).sum::<f64>(),
        },
        "per_asset": per_asset,
        "trades_dropped_from_ledger": state.trades_dropped,
        "recent_trades": recent_trades,
    })
}

/// `/v1/trading/maker-grid`: the status plus a longer trade list.
pub fn detail_json(state: &MakerGridState, config: &TradingConfig) -> Value {
    status_json(state, config, ENDPOINT_RECENT_TRADES)
}

pub fn summary_json(state: &MakerGridState, config: &TradingConfig) -> Value {
    status_json(state, config, STATUS_RECENT_TRADES)
}

/// Prometheus lines for the trial.
pub fn prometheus_metrics(state: &MakerGridState, config: &TradingConfig) -> String {
    let grid = &config.maker_grid;
    if !grid.enabled {
        return String::new();
    }
    let now = now_ts();
    let mut out = String::new();
    for book in ["strict", "shadow", "live"] {
        let stats = state.book_stats(book, now, grid.assets.len());
        out.push_str(&format!(
            "gail_maker_grid_trades{{book=\"{book}\"}} {}\n",
            stats.trades
        ));
        if let Some(mean) = stats.mean_net_bps {
            out.push_str(&format!(
                "gail_maker_grid_net_bps{{book=\"{book}\",fee=\"nominal\"}} {mean:.3}\n"
            ));
        }
        if let Some(mean) = stats.mean_net_bps_bgb {
            out.push_str(&format!(
                "gail_maker_grid_net_bps{{book=\"{book}\",fee=\"bgb\"}} {mean:.3}\n"
            ));
        }
        out.push_str(&format!(
            "gail_maker_grid_pnl_usd{{book=\"{book}\"}} {:.4}\n",
            stats.pnl_usd
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    fn grid_config() -> MakerGridConfig {
        let mut config = MakerGridConfig {
            enabled: true,
            assets: vec!["SOL".into()],
            spacing_floor_bps: 100.0,
            spacing_sigma_multiple: 1.0,
            lot_max_age_minutes: 0,
            stop_spacings: 0.0,
            ..MakerGridConfig::default()
        };
        config.normalise(1.0, 25.0);
        config
    }

    fn bar(minute: u64, close: f64) -> MinuteBar {
        MinuteBar {
            open_time: 1_800_000_000.0 + minute as f64 * 60.0,
            open: close,
            high: close * 1.0005,
            low: close * 0.9995,
            close,
        }
    }

    /// Scripted OctoBot: records calls, answers from tables.
    #[derive(Default)]
    struct FakePort {
        placed: StdMutex<Vec<LimitOrderRequest>>,
        cancelled: StdMutex<Vec<String>>,
        statuses: StdMutex<BTreeMap<String, OrderStatusReport>>,
        market_sells: StdMutex<Vec<f64>>,
        next_id: StdMutex<u64>,
        place_error: StdMutex<Option<LimitOrderError>>,
    }

    impl FakePort {
        fn set_status(&self, id: &str, status: OrderLifecycle, filled: f64, average: f64) {
            self.statuses.lock().unwrap().insert(
                id.to_string(),
                OrderStatusReport {
                    id: id.to_string(),
                    exchange_order_id: None,
                    symbol: "SOL/USDT".into(),
                    side: String::new(),
                    order_type: "limit".into(),
                    status,
                    price: Some(average),
                    amount: None,
                    filled,
                    remaining: None,
                    average: Some(average),
                    cost: None,
                    timestamp: None,
                },
            );
        }
    }

    impl GridOrderPort for FakePort {
        async fn place_limit(
            &self,
            request: &LimitOrderRequest,
        ) -> Result<PlacedLimitOrder, LimitOrderError> {
            if let Some(error) = self.place_error.lock().unwrap().clone() {
                return Err(error);
            }
            self.placed.lock().unwrap().push(request.clone());
            let mut next = self.next_id.lock().unwrap();
            *next += 1;
            let id = format!("o{}", *next);
            drop(next);
            self.set_status(&id, OrderLifecycle::Open, 0.0, request.price);
            Ok(PlacedLimitOrder {
                order_id: id,
                exchange_order_id: None,
                status: "submitted".into(),
            })
        }
        async fn order_status(&self, id: &str) -> Result<Option<OrderStatusReport>, String> {
            Ok(self.statuses.lock().unwrap().get(id).cloned())
        }
        async fn cancel(&self, id: &str) -> Result<CancelOutcome, String> {
            self.cancelled.lock().unwrap().push(id.to_string());
            let mut statuses = self.statuses.lock().unwrap();
            match statuses.get_mut(id) {
                Some(status) if status.status == OrderLifecycle::Open => {
                    status.status = OrderLifecycle::Cancelled;
                    Ok(CancelOutcome::Cancelled)
                }
                Some(status) => Ok(CancelOutcome::NothingToCancel {
                    order_status: status.status,
                }),
                None => Ok(CancelOutcome::NothingToCancel {
                    order_status: OrderLifecycle::Unknown,
                }),
            }
        }
        async fn open_orders(&self) -> Result<Vec<OctobotOrder>, String> {
            Ok(Vec::new())
        }
        async fn market_sell(
            &self,
            _exchange: &str,
            _symbol: &str,
            amount_usd: f64,
            _reference_price: f64,
        ) -> Result<OctobotOrderResult, OrderPlacementError> {
            self.market_sells.lock().unwrap().push(amount_usd);
            Ok(OctobotOrderResult {
                order_id: "m1".into(),
                symbol: "SOL/USDT".into(),
                side: "sell".into(),
                amount: amount_usd,
                price: Some(90.0),
                status: "filled".into(),
            })
        }
    }

    fn permit(place_buys: bool) -> LivePermit {
        LivePermit {
            place_buys,
            capacity_usd: 100.0,
        }
    }

    async fn cycle(
        port: &FakePort,
        grid: &mut AssetGrid,
        config: &MakerGridConfig,
        minute: u64,
        close: f64,
        vol: f64,
        allow: bool,
    ) -> LiveCycleReport {
        let bar = bar(minute, close);
        let report = live_cycle(
            port,
            grid,
            "SOL",
            &bar,
            Some(vol),
            config,
            permit(allow),
            bar.close_time(),
        )
        .await;
        set_targets(&mut grid.live);
        report
    }

    #[tokio::test]
    async fn live_rests_post_only_buys_below_the_market_only_when_permitted() {
        let config = grid_config();
        let port = FakePort::default();
        let mut grid = AssetGrid::default();
        let report = cycle(&port, &mut grid, &config, 1, 100.0, 150.0, false).await;
        assert_eq!(report.buys_placed, 0, "no permit, no buys");
        assert!(port.placed.lock().unwrap().is_empty());
        let report = cycle(&port, &mut grid, &config, 2, 100.0, 150.0, true).await;
        assert_eq!(report.buys_placed, 3);
        let placed = port.placed.lock().unwrap().clone();
        assert!(
            placed
                .iter()
                .all(|order| order.side == "buy" && order.post_only && order.price < 100.0)
        );
        assert!(
            (placed[0].price - 100.0 * (1.0 - 0.015)).abs() < 1e-9,
            "1 x 150 bps"
        );
        assert!(
            placed
                .iter()
                .all(|order| (order.price * order.quantity - config.level_usd).abs() < 1e-9)
        );
        // Gate closes: resting buys are cancelled.
        cycle(&port, &mut grid, &config, 3, 100.0, 50.0, true).await;
        assert_eq!(port.cancelled.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_filled_buy_becomes_a_lot_with_a_resting_sell_and_the_sale_is_a_trade() {
        let config = grid_config();
        let port = FakePort::default();
        let mut grid = AssetGrid::default();
        cycle(&port, &mut grid, &config, 1, 100.0, 150.0, true).await;
        let buy_id = grid.live.levels[0].buy.as_ref().unwrap().id.clone();
        let buy_price = grid.live.levels[0].buy.as_ref().unwrap().price;
        let qty = grid.live.levels[0].buy.as_ref().unwrap().qty;
        port.set_status(&buy_id, OrderLifecycle::Filled, qty, buy_price);
        let report = cycle(&port, &mut grid, &config, 2, 99.0, 150.0, true).await;
        assert_eq!(report.fills.len(), 1);
        assert_eq!(report.fills[0].side, TradeAction::Buy);
        let level = &grid.live.levels[0];
        let lot = level.lot.as_ref().expect("lot");
        assert!((lot.qty - qty).abs() < 1e-12);
        // The sell rests at the next cycle (target set after the fill).
        cycle(&port, &mut grid, &config, 3, 99.2, 150.0, true).await;
        let sell = grid.live.levels[0].sell.clone().expect("sell resting");
        assert!((sell.price - buy_price * 1.015).abs() < 1e-9);
        port.set_status(&sell.id, OrderLifecycle::Filled, qty, sell.price);
        let report = cycle(&port, &mut grid, &config, 4, 100.5, 150.0, true).await;
        assert_eq!(report.trades.len(), 1);
        let trade = &report.trades[0];
        assert_eq!(trade.book, "live");
        assert!(trade.exit_maker);
        assert!((trade.gross_bps - 150.0).abs() < 1e-6);
        assert!(grid.live.levels[0].lot.is_none());
    }

    #[tokio::test]
    async fn partial_fills_count_and_cancelled_remainders_leave_a_smaller_lot() {
        let config = grid_config();
        let port = FakePort::default();
        let mut grid = AssetGrid::default();
        cycle(&port, &mut grid, &config, 1, 100.0, 150.0, true).await;
        let buy = grid.live.levels[0].buy.clone().unwrap();
        port.set_status(&buy.id, OrderLifecycle::Open, buy.qty * 0.4, buy.price);
        cycle(&port, &mut grid, &config, 2, 99.0, 150.0, true).await;
        assert!((grid.live.levels[0].buy.as_ref().unwrap().filled - buy.qty * 0.4).abs() < 1e-12);
        assert!(grid.live.levels[0].lot.is_none(), "still resting");
        // Gate closes: the remainder is cancelled; the next poll settles 40 %.
        cycle(&port, &mut grid, &config, 3, 99.0, 50.0, true).await;
        assert!(port.cancelled.lock().unwrap().contains(&buy.id));
        cycle(&port, &mut grid, &config, 4, 99.0, 50.0, true).await;
        let lot = grid.live.levels[0].lot.as_ref().expect("partial lot");
        assert!((lot.qty - buy.qty * 0.4).abs() < 1e-12);
        assert!(grid.live.levels[0].buy.is_none());
    }

    #[tokio::test]
    async fn expiry_cancels_the_sell_then_sells_at_market() {
        let mut config = grid_config();
        config.lot_max_age_minutes = 5;
        let port = FakePort::default();
        let mut grid = AssetGrid::default();
        cycle(&port, &mut grid, &config, 1, 100.0, 150.0, true).await;
        let buy = grid.live.levels[0].buy.clone().unwrap();
        port.set_status(&buy.id, OrderLifecycle::Filled, buy.qty, buy.price);
        cycle(&port, &mut grid, &config, 2, 98.0, 150.0, true).await;
        cycle(&port, &mut grid, &config, 3, 98.0, 150.0, true).await;
        let sell = grid.live.levels[0].sell.clone().expect("sell resting");
        let report = cycle(&port, &mut grid, &config, 8, 97.0, 150.0, true).await;
        assert!(port.cancelled.lock().unwrap().contains(&sell.id));
        assert_eq!(port.market_sells.lock().unwrap().len(), 1);
        assert_eq!(report.trades.len(), 1);
        assert_eq!(report.trades[0].reason, ExitReason::Age);
        assert!(!report.trades[0].exit_maker);
        assert!(grid.live.levels[0].lot.is_none());
    }

    #[tokio::test]
    async fn an_uncertain_placement_is_never_retried_blind() {
        let config = grid_config();
        let port = FakePort::default();
        *port.place_error.lock().unwrap() = Some(LimitOrderError::Uncertain("HTTP 500".into()));
        let mut grid = AssetGrid::default();
        let report = cycle(&port, &mut grid, &config, 1, 100.0, 150.0, true).await;
        assert_eq!(report.buys_placed, 0);
        assert!(
            grid.live
                .levels
                .iter()
                .all(|level| level.uncertain.is_some())
        );
        *port.place_error.lock().unwrap() = None;
        cycle(&port, &mut grid, &config, 2, 100.0, 150.0, true).await;
        assert!(
            port.placed.lock().unwrap().is_empty(),
            "levels with an unknown order stay blocked"
        );
        // After the grace period with no matching open order, they reopen.
        cycle(&port, &mut grid, &config, 6, 100.0, 150.0, true).await;
        cycle(&port, &mut grid, &config, 7, 100.0, 150.0, true).await;
        assert_eq!(port.placed.lock().unwrap().len(), 3);
    }

    #[test]
    fn paper_processing_starts_on_the_newest_bar_and_then_steps_each_new_one() {
        let config = grid_config();
        let mut state = MakerGridState::default();
        let bars: Vec<MinuteBar> = (0..100).map(|minute| bar(minute, 100.0)).collect();
        let mut capacity = Capacity::from_state(&state, &config);
        assert_eq!(
            process_paper(&mut state, "SOL", &bars, &config, &mut capacity),
            0
        );
        let grid = &state.assets["SOL"];
        assert!(grid.strict.is_initialised());
        assert_eq!(
            grid.strict.last_bar_open, bars[99].open_time,
            "no replay of history"
        );
        assert!(grid.shadow.is_some());
        let more: Vec<MinuteBar> = (0..103).map(|minute| bar(minute, 100.0)).collect();
        process_paper(&mut state, "SOL", &more, &config, &mut capacity);
        assert_eq!(state.assets["SOL"].strict.bars_seen, 3);
    }

    #[test]
    fn live_needs_explicit_mode_operator_permission_and_the_paper_verdict() {
        let mut config = TradingConfig::default();
        config.maker_grid = grid_config();
        let stats = TrialStats::default();
        let verdict = readiness(&stats, &config.maker_grid);
        assert_eq!(
            live_block_reason(&config, &verdict, false).as_deref(),
            Some("mode is paper")
        );
        config.maker_grid.mode = super::super::quantitative::maker_grid::MakerGridMode::Live;
        assert!(
            live_block_reason(&config, &verdict, false)
                .unwrap()
                .contains("paper record")
        );
        assert!(
            live_block_reason(&config, &verdict, true)
                .unwrap()
                .contains("paused")
        );
        config.maker_grid.live_requires_readiness = false;
        assert_eq!(live_block_reason(&config, &verdict, false), None);
        config.live_execution_enabled = false;
        config.live_execution_auto_gate_enabled = false;
        assert!(
            live_block_reason(&config, &verdict, false)
                .unwrap()
                .contains("operator")
        );
    }

    #[test]
    fn status_reports_both_fee_models_and_the_verdict() {
        let mut config = TradingConfig::default();
        config.maker_grid = grid_config();
        let state = MakerGridState::default();
        let status = summary_json(&state, &config);
        assert_eq!(status["mode"], "paper");
        assert_eq!(status["cost_model"]["fee_bps"], 20.0);
        assert_eq!(status["cost_model"]["bgb_fee_bps"], 16.0);
        assert_eq!(status["readiness"]["status"], "collecting");
        assert_eq!(status["strategy_tag"], "maker_grid");
        assert!(status["paper"]["strict"]["trades"].is_number());
    }

    #[tokio::test]
    async fn state_round_trips_through_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("grid.json");
        let mut state = MakerGridState {
            started_at: 5.0,
            ..MakerGridState::default()
        };
        state.assets.insert("SOL".into(), AssetGrid::default());
        save_state(&path, &state).await.unwrap();
        assert_eq!(load_state(&path).await, state);
        tokio::fs::write(&path, b"{not json").await.unwrap();
        assert_eq!(load_state(&path).await, MakerGridState::default());
    }
}
