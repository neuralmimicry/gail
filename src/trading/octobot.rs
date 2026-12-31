/// OctoBot REST API client.
///
/// OctoBot exposes its web interface on port 5001.  Current OctoBot web API
/// routes are Flask endpoints under `/api/*` plus dashboard/backtesting routes.
/// The cluster deployment keeps native OctoBot web auth disabled behind
/// shared ingress auth, so the bridge treats `/api/ping` as the session probe.
///
/// Endpoint coverage:
///   Portfolio, open orders, trade history, exchange/symbol listings,
///   order cancellation, market snapshots, and general status. Live order
///   placement is attempted through known `/api/orders` and `/api/user_command`
///   variants to support native OctoBot and custom bridge extensions.
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use once_cell::sync::Lazy;
use regex::Regex;
use reqwest::{Client, ClientBuilder, StatusCode, header::CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinSet;
use tokio::time::sleep;
use tracing::{debug, warn};
use url::form_urlencoded;

use super::venue_order_rules::{OrderSize, VenueOrderRules, merge_minimum};
use super::venue_tickers::{VenueTickerBook, VenueTickerClient};
use crate::{
    adaptive_schema::{self, AdaptiveApiSchema},
    api_issues,
};

const OCTOBOT_API: &str = "octobot";
/// `reason` of OctoBot's HTTP 4xx refusal of an order below the venue's
/// minimal order size (overlay patch 0050).
const OCTOBOT_REJECTION_BELOW_EXCHANGE_MINIMUM: &str = "below_exchange_minimum";
const MAX_PARALLEL_MARKET_SNAPSHOT_REQUESTS: usize = 8;
const MARKET_SNAPSHOT_RETRY_ATTEMPTS: usize = 3;
const MAX_ORDER_POLL_ATTEMPTS: usize = 4;
const EXCHANGE_BREAKER_FAILURE_THRESHOLD: u32 = 3;
const EXCHANGE_BREAKER_BASE_COOLDOWN_SECONDS: f64 = 30.0;
const EXCHANGE_BREAKER_MAX_COOLDOWN_SECONDS: f64 = 900.0;
/// OctoBot API hard-cap for market snapshot requests per fetch.
///
/// Gail must not request more than this in one call. Coverage across the
/// larger universe is handled by rotation offsets between fetch cycles.
pub const OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT: usize = 20;
const MARKET_SNAPSHOT_CANDIDATE_MULTIPLIER: usize = 1;
const MARKET_SNAPSHOT_UNKNOWN_PROBE_LIMIT_PER_EXCHANGE: usize = 8;
const MARKET_SNAPSHOT_UNAVAILABLE_BASE_COOLDOWN_SECONDS: f64 = 3_600.0;
const MARKET_SNAPSHOT_UNAVAILABLE_MAX_COOLDOWN_SECONDS: f64 = 43_200.0;
const MARKET_SNAPSHOT_BLACKLIST_STRIKE_THRESHOLD: u32 = 5;
const MARKET_SNAPSHOT_BLACKLIST_COOLDOWN_SECONDS: f64 = 86_400.0;
const TRADING_PAIR_RESTART_COOLDOWN_SECONDS: f64 = 180.0;

// ---------------------------------------------------------------------------
// Domain models
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct OctobotPortfolio {
    /// Map of currency symbol → balance entry
    pub currencies: std::collections::HashMap<String, CurrencyBalance>,
    pub total_value_usd: Option<f64>,
    /// Optional per-exchange balances when OctoBot provides exchange-scoped holdings.
    #[serde(default)]
    pub exchange_currencies:
        std::collections::HashMap<String, std::collections::HashMap<String, CurrencyBalance>>,
    /// What is missing above ([`super::holdings`]).
    #[serde(
        default,
        skip_serializing_if = "super::holdings::HoldingsGaps::is_empty"
    )]
    pub gaps: super::holdings::HoldingsGaps,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct CurrencyBalance {
    pub free: f64,
    pub locked: f64,
    pub total: f64,
    pub value_usd: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OctobotOrder {
    pub id: String,
    pub exchange: String,
    pub symbol: String,
    pub side: String,
    pub order_type: String,
    pub amount: f64,
    pub price: Option<f64>,
    pub status: String,
    pub timestamp: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OctobotTrade {
    pub id: Option<String>,
    pub exchange: String,
    pub symbol: String,
    pub side: String,
    pub amount: f64,
    pub price: f64,
    pub cost: f64,
    pub fee: Option<f64>,
    pub timestamp: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OctobotExchange {
    pub name: String,
    pub enabled: bool,
    /// Symbols currently visible on OctoBot's market-status surface (`/trading`).
    ///
    /// These are the most reliable candidates for dashboard snapshot routes.
    #[serde(default)]
    pub market_status_symbols: Vec<String>,
    pub symbols: Vec<String>,
}

#[derive(Clone, Debug)]
struct TradingPageSymbolStatusRow {
    exchange_id: String,
    exchange_name: String,
    symbol: String,
}

#[derive(Clone, Debug)]
struct ExchangeInfoEntry {
    name: String,
    enabled: bool,
    symbols: Vec<String>,
    exchange_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OctobotStatus {
    pub running: bool,
    pub version: Option<String>,
    pub uptime_seconds: Option<f64>,
    pub trading_enabled: bool,
}

/// Durable exchange-scoped failure state.  The trading loop restores this
/// state before its first request, so a restart does not immediately hammer a
/// venue that was already failing.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExchangeCircuitState {
    pub consecutive_failures: u32,
    pub opened_until: Option<f64>,
    pub last_success_at: Option<f64>,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OctobotOrderResult {
    pub order_id: String,
    pub symbol: String,
    pub side: String,
    pub amount: f64,
    pub price: Option<f64>,
    pub status: String,
    /// OctoBot answered with the order's id. Otherwise an order that looks like
    /// it was found among the orders or trades, which is no proof.
    #[serde(default)]
    pub acknowledged: bool,
}

/// OctoBot's refusal of an order below the venue's minimal order size: an
/// HTTP 4xx whose JSON body has `reason: "below_exchange_minimum"`. OctoBot
/// either refused it before sending it or the venue refused it, so no order
/// exists and the same order would be refused again.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VenueMinimumRejection {
    /// Minimal order cost in the quote currency (USDT), when known.
    pub min_cost: Option<f64>,
    /// Minimal order quantity in the base asset, when known.
    pub min_amount: Option<f64>,
    /// The refused order's quantity and cost after market adaptation.
    pub order_quantity: Option<f64>,
    pub order_cost: Option<f64>,
    /// `octobot` (refused before sending) or `exchange` (the venue refused it).
    pub checked_by: Option<String>,
    pub message: String,
}

/// Why an order was not acknowledged.
#[derive(Clone, Debug, PartialEq)]
pub enum OrderPlacementError {
    /// OctoBot proved that the venue did not create the order and would
    /// refuse it again: it is below the venue's minimal order size.
    BelowVenueMinimum(VenueMinimumRejection),
    /// Anything else. The order may or may not exist on the venue.
    Failed(String),
}

impl std::fmt::Display for OrderPlacementError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BelowVenueMinimum(rejection) => formatter.write_str(&rejection.message),
            Self::Failed(message) => formatter.write_str(message),
        }
    }
}

impl From<String> for OrderPlacementError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

/// A limit order for the maker grid. `quantity` is in the base asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LimitOrderRequest {
    pub exchange: String,
    /// `BASE/QUOTE`, e.g. `SOL/USDT`.
    pub symbol: String,
    pub side: String,
    pub quantity: f64,
    pub price: f64,
    /// Ask the venue to refuse the order rather than take liquidity.
    pub post_only: bool,
}

/// OctoBot's acknowledgement of a limit order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedLimitOrder {
    /// The id to poll and cancel with: OctoBot's id, or the exchange id when
    /// OctoBot only saw the venue accept the order.
    pub order_id: String,
    pub exchange_order_id: Option<String>,
    /// `submitted` (HTTP 200) or `accepted_unconfirmed` (HTTP 202).
    pub status: String,
}

/// Why a limit order was not acknowledged.
#[derive(Clone, Debug, PartialEq)]
pub enum LimitOrderError {
    /// Below the venue's minimal order size; no order exists.
    BelowVenueMinimum(VenueMinimumRejection),
    /// OctoBot or the venue refused it (HTTP 4xx); no order exists. This
    /// includes a post-only order that would have taken liquidity.
    Refused(String),
    /// No definite answer: the order may exist. Reconcile before retrying.
    Uncertain(String),
}

impl std::fmt::Display for LimitOrderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BelowVenueMinimum(rejection) => formatter.write_str(&rejection.message),
            Self::Refused(message) => write!(formatter, "refused: {message}"),
            Self::Uncertain(message) => write!(formatter, "uncertain: {message}"),
        }
    }
}

/// An order's lifecycle as OctoBot reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderLifecycle {
    /// Resting, partially filled or with a cancel pending.
    Open,
    Filled,
    Cancelled,
    Closed,
    Unknown,
}

impl OrderLifecycle {
    fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "open" | "partially_filled" | "pending_creation" | "canceling" => Self::Open,
            "filled" => Self::Filled,
            "cancelled" | "canceled" => Self::Cancelled,
            "closed" => Self::Closed,
            _ => Self::Unknown,
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Filled | Self::Cancelled | Self::Closed)
    }
}

/// One order's state (`get_order`, overlay patch 0055). Quantities are in
/// the base asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderStatusReport {
    pub id: String,
    pub exchange_order_id: Option<String>,
    pub symbol: String,
    pub side: String,
    pub order_type: String,
    pub status: OrderLifecycle,
    pub price: Option<f64>,
    pub amount: Option<f64>,
    pub filled: f64,
    pub remaining: Option<f64>,
    pub average: Option<f64>,
    pub cost: Option<f64>,
    pub timestamp: Option<f64>,
}

/// What a cancel request achieved.
#[derive(Clone, Debug, PartialEq)]
pub enum CancelOutcome {
    Cancelled,
    /// The venue accepted the cancel but has not confirmed it.
    Pending,
    /// Nothing left to cancel: filled, cancelled, closed, or unknown to
    /// OctoBot (`Unknown`: an order accepted but not yet synced may still
    /// rest on the venue; check again later).
    NothingToCancel {
        order_status: OrderLifecycle,
    },
}

#[derive(Clone, Debug, Default)]
pub struct TradingPairActivationStatus {
    pub ready: bool,
    pub restart_required: bool,
    pub changed: bool,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct OctobotLogEntry {
    pub time: Option<String>,
    pub level: String,
    pub source: String,
    pub message: String,
}

// ---------------------------------------------------------------------------
// Market data snapshot (assembled from various OctoBot API endpoints)
// ---------------------------------------------------------------------------

/// Executable market state accompanying a ticker/candle observation.
///
/// Every field is optional because OctoBot installations expose different API
/// generations. Missing microstructure data causes conservative cost fallback,
/// never an assumed zero cost.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MarketMicrostructure {
    pub best_bid: Option<f64>,
    pub best_ask: Option<f64>,
    pub bid_depth_usd: Option<f64>,
    pub ask_depth_usd: Option<f64>,
    pub order_flow_imbalance: Option<f64>,
    pub trade_flow_imbalance: Option<f64>,
    pub funding_rate: Option<f64>,
    pub open_interest: Option<f64>,
    pub futures_basis_bps: Option<f64>,
    pub listing_age_days: Option<f64>,
    pub quote_volume_24h: Option<f64>,
    pub source_latency_ms: Option<f64>,
    /// When Gail first saw this exact payload (see `trading::observation`).
    /// OctoBot re-stamps every ticker it serves, so `fetched_at` cannot show
    /// that a price stopped updating; this can.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_first_seen_at: Option<f64>,
    /// The venue's own ticker time for this market, from its public API.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub venue_observed_at: Option<f64>,
    /// The observation screen judged this price stale. Stale rows are kept in
    /// the market data lake as evidence but never feed a decision.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_stale: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct MarketSnapshot {
    pub exchange: String,
    pub symbol: String,
    pub price: f64,
    pub price_change_pct_1h: Option<f64>,
    pub price_change_pct_24h: Option<f64>,
    /// Trailing-day volume in BASE-asset units (OHLCV candle volume, a venue's
    /// `baseVolume`). It is not comparable across symbols: 4,800 BTC and 85
    /// billion SHIB are both "volume". Rank, score and compare liquidity with
    /// [`MarketSnapshot::quote_volume_24h`] instead.
    pub volume_24h: Option<f64>,
    pub volume_change_pct: Option<f64>,
    pub high_24h: Option<f64>,
    pub low_24h: Option<f64>,
    pub fetched_at: f64,
    #[serde(default)]
    pub microstructure: MarketMicrostructure,
}

impl MarketSnapshot {
    /// Trailing-day traded value in the quote currency (USDT for a `/USDT`
    /// pair), the only volume figure that is comparable across symbols.
    ///
    /// The venue's or candles' exact quote volume is preferred. Otherwise base
    /// volume is converted at the current price, which approximates the day's
    /// volume-weighted price. Missing volume stays `None`, never zero.
    pub fn quote_volume_24h(&self) -> Option<f64> {
        self.microstructure
            .quote_volume_24h
            .filter(|value| value.is_finite() && *value >= 0.0)
            .or_else(|| {
                let base = self
                    .volume_24h
                    .filter(|value| value.is_finite() && *value >= 0.0)?;
                (self.price.is_finite() && self.price > 0.0).then_some(base * self.price)
            })
    }

    pub fn spread_bps(&self) -> Option<f64> {
        let bid = self.microstructure.best_bid?;
        let ask = self.microstructure.best_ask?;
        if !bid.is_finite() || !ask.is_finite() || bid <= 0.0 || ask < bid {
            return None;
        }
        let midpoint = (bid + ask) / 2.0;
        (midpoint > 0.0).then_some((ask - bid) / midpoint * 10_000.0)
    }

    /// Conservative one-way non-fee execution cost relative to midpoint.
    /// Depth impact follows a bounded linear participation approximation until
    /// venue-specific fill telemetry has enough observations to supersede it.
    pub fn projected_one_way_slippage_bps(
        &self,
        side: &str,
        notional_usd: f64,
        fallback_slippage_bps: f64,
    ) -> f64 {
        let half_spread = self.spread_bps().map(|spread| spread / 2.0);
        let depth = if side.eq_ignore_ascii_case("sell") {
            self.microstructure.bid_depth_usd
        } else {
            self.microstructure.ask_depth_usd
        };
        let depth_impact = depth
            .filter(|depth| depth.is_finite() && *depth > 0.0)
            .map(|depth| (notional_usd.max(0.0) / depth * 1_000.0).clamp(0.0, 2_500.0));
        match (half_spread, depth_impact) {
            (Some(spread), Some(impact)) => spread + impact,
            (Some(spread), None) => spread.max(fallback_slippage_bps.max(0.0)),
            (None, Some(impact)) => impact.max(fallback_slippage_bps.max(0.0)),
            (None, None) => fallback_slippage_bps.max(0.0),
        }
    }

    pub fn executable_depth_usd(&self) -> Option<f64> {
        match (
            self.microstructure.bid_depth_usd,
            self.microstructure.ask_depth_usd,
        ) {
            (Some(bid), Some(ask)) => Some(bid.min(ask)),
            (Some(depth), None) | (None, Some(depth)) => Some(depth),
            (None, None) => None,
        }
    }

    fn enrich_with(mut self, other: MarketSnapshot) -> Self {
        if self.price <= 0.0 {
            self.price = other.price;
        }
        self.price_change_pct_1h = self.price_change_pct_1h.or(other.price_change_pct_1h);
        self.price_change_pct_24h = self.price_change_pct_24h.or(other.price_change_pct_24h);
        self.volume_24h = self.volume_24h.or(other.volume_24h);
        self.volume_change_pct = self.volume_change_pct.or(other.volume_change_pct);
        self.high_24h = self.high_24h.or(other.high_24h);
        self.low_24h = self.low_24h.or(other.low_24h);
        macro_rules! fill_microstructure {
            ($field:ident) => {
                self.microstructure.$field =
                    self.microstructure.$field.or(other.microstructure.$field);
            };
        }
        fill_microstructure!(best_bid);
        fill_microstructure!(best_ask);
        fill_microstructure!(bid_depth_usd);
        fill_microstructure!(ask_depth_usd);
        fill_microstructure!(order_flow_imbalance);
        fill_microstructure!(trade_flow_imbalance);
        fill_microstructure!(funding_rate);
        fill_microstructure!(open_interest);
        fill_microstructure!(futures_basis_bps);
        fill_microstructure!(listing_age_days);
        fill_microstructure!(quote_volume_24h);
        fill_microstructure!(source_latency_ms);
        self
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct OctobotClient {
    client: Client,
    base_url: String,
    password: Option<String>,
    api_schema: Arc<Mutex<AdaptiveApiSchema>>,

    /// Cached successful order-submission mode.
    ///
    /// Gail discovers this automatically by trying candidate modes in a safe
    /// order. Once one mode is positively acknowledged, future orders try it
    /// first, but can still fall back if that mode later fails.
    preferred_order_submission_mode: Arc<Mutex<Option<OctobotOrderSubmissionMode>>>,
    /// A mode proven to return an explicit order id in its response. Only
    /// this mode may skip pre-submit history reads on later orders.
    direct_acknowledged_order_mode: Arc<Mutex<Option<OctobotOrderSubmissionMode>>>,

    /// Exchange name → OctoBot exchange_id mapping discovered from API/HTML surfaces.
    exchange_id_by_name: Arc<Mutex<HashMap<String, String>>>,

    /// Rotating scan offsets used to poll different subsets of symbols over time.
    symbol_scan_offsets: Arc<Mutex<HashMap<String, usize>>>,

    /// Exchange+symbol pairs that recently returned no market data. Avoid
    /// immediately retrying these pairs on every cycle.
    market_snapshot_unavailable_until: Arc<Mutex<HashMap<String, f64>>>,

    /// Exchange+symbol pairs with consecutive snapshot misses. Higher strike
    /// counts receive longer retry cooldowns and can be temporarily blacklisted.
    market_snapshot_unavailable_strikes: Arc<Mutex<HashMap<String, u32>>>,

    /// Exchange+symbol pairs that repeatedly returned no market data and are
    /// temporarily skipped for a longer period.
    market_snapshot_blacklisted_until: Arc<Mutex<HashMap<String, f64>>>,

    /// Exchange+symbol pairs that have previously returned valid market data.
    /// These are prioritized over unproven symbols to reduce noisy probing.
    market_snapshot_available_symbols: Arc<Mutex<HashSet<String>>>,

    /// Exchange+symbol keys with a short restart cooldown to avoid repeatedly
    /// requesting OctoBot restart on every evaluation while a restart is
    /// already in progress for the same pair activation.
    trading_pair_restart_cooldown_until: Arc<Mutex<HashMap<String, f64>>>,

    exchange_circuit: Arc<Mutex<HashMap<String, ExchangeCircuitState>>>,

    /// Venue order rules every order is checked against before it is sent
    /// (see [`super::venue_order_rules`]); `None` sends orders unchecked.
    venue_order_rules: Option<VenueOrderRules>,

    /// Markets left alone (see [`Self::with_market_screen`]).
    market_screen: MarketScreen,
}

/// Which markets Gail neither observes nor buys, although OctoBot offers them.
#[derive(Clone, Default)]
struct MarketScreen {
    /// `trading.excluded_markets`, normalised as `exchange/BASE/QUOTE`.
    excluded: Arc<HashSet<String>>,
    /// The venues' own bulk tickers: a pair absent from a loaded book is not
    /// traded there.
    tickers: Option<VenueTickerClient>,
}

/// One venue's part of the [`MarketScreen`].
struct VenueMarketScreen {
    exchange: String,
    excluded: Arc<HashSet<String>>,
    book: Option<Arc<VenueTickerBook>>,
}

impl VenueMarketScreen {
    /// Why Gail leaves `symbol` alone on this venue, if it does.
    fn reason(&self, symbol: &str) -> Option<&'static str> {
        let symbol = symbol.trim().to_ascii_uppercase();
        if self
            .excluded
            .contains(&format!("{}/{symbol}", self.exchange))
        {
            Some("excluded by trading.excluded_markets")
        } else if self.book.as_ref().is_some_and(|book| !book.lists(&symbol)) {
            Some("not traded on the venue")
        } else {
            None
        }
    }
}

impl OctobotClient {
    pub fn new(base_url: &str, password: Option<&str>, timeout_seconds: f64) -> Self {
        Self::new_with_schema(
            base_url,
            password,
            timeout_seconds,
            AdaptiveApiSchema::default(),
        )
    }

    pub fn new_with_schema(
        base_url: &str,
        password: Option<&str>,
        timeout_seconds: f64,
        api_schema: AdaptiveApiSchema,
    ) -> Self {
        let client = ClientBuilder::new()
            .use_rustls_tls()
            .cookie_store(true)
            .timeout(Duration::from_secs_f64(timeout_seconds))
            .build()
            .unwrap_or_default();

        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            password: password.map(str::to_string),
            api_schema: Arc::new(Mutex::new(api_schema)),
            preferred_order_submission_mode: Arc::new(Mutex::new(None)),
            direct_acknowledged_order_mode: Arc::new(Mutex::new(None)),
            exchange_id_by_name: Arc::new(Mutex::new(HashMap::new())),
            symbol_scan_offsets: Arc::new(Mutex::new(HashMap::new())),
            market_snapshot_unavailable_until: Arc::new(Mutex::new(HashMap::new())),
            market_snapshot_unavailable_strikes: Arc::new(Mutex::new(HashMap::new())),
            market_snapshot_blacklisted_until: Arc::new(Mutex::new(HashMap::new())),
            market_snapshot_available_symbols: Arc::new(Mutex::new(HashSet::new())),
            trading_pair_restart_cooldown_until: Arc::new(Mutex::new(HashMap::new())),
            exchange_circuit: Arc::new(Mutex::new(HashMap::new())),
            venue_order_rules: None,
            market_screen: MarketScreen::default(),
        }
    }

    /// Leave the `excluded` markets alone, and every market the venue's own
    /// ticker book no longer lists. OctoBot keeps offering such pairs, and each
    /// request for one costs a failed exchange call and a cooldown.
    pub fn with_market_screen(
        mut self,
        excluded: &[String],
        tickers: Option<VenueTickerClient>,
    ) -> Self {
        self.market_screen = MarketScreen {
            excluded: Arc::new(excluded.iter().cloned().collect()),
            tickers,
        };
        self
    }

    async fn venue_market_screen(&self, exchange: &str) -> VenueMarketScreen {
        let book = match &self.market_screen.tickers {
            Some(tickers) => tickers.book(exchange).await,
            None => None,
        };
        VenueMarketScreen {
            exchange: exchange.trim().to_ascii_lowercase(),
            excluded: self.market_screen.excluded.clone(),
            // An empty book says nothing about any pair.
            book: book.filter(|book| !book.is_empty()),
        }
    }

    /// Why Gail does not observe or buy this market, if it does not.
    pub async fn market_skip_reason(&self, exchange: &str, symbol: &str) -> Option<&'static str> {
        self.venue_market_screen(exchange).await.reason(symbol)
    }

    /// Check every order against `rules` before sending it. An order the
    /// venue would refuse as below its minimum is not sent: it fails as
    /// below the venue minimum with `checked_by: "gail"`, exactly like
    /// OctoBot's own refusal. An OctoBot refusal carries the larger of
    /// OctoBot's minimum and the rules'.
    pub fn with_venue_order_rules(mut self, rules: VenueOrderRules) -> Self {
        self.venue_order_rules = Some(rules);
        self
    }

    /// The rules attached by [`Self::with_venue_order_rules`].
    pub fn venue_order_rules(&self) -> Option<&VenueOrderRules> {
        self.venue_order_rules.as_ref()
    }

    pub async fn exchange_circuit_snapshot(&self) -> HashMap<String, ExchangeCircuitState> {
        self.exchange_circuit.lock().await.clone()
    }

    pub async fn restore_exchange_circuit(&self, restored: HashMap<String, ExchangeCircuitState>) {
        *self.exchange_circuit.lock().await = restored;
    }

    async fn exchange_circuit_open(&self, exchange: &str) -> bool {
        let key =
            normalize_exchange_name(exchange).unwrap_or_else(|| exchange.to_ascii_lowercase());
        let now = current_unix_timestamp_f64();
        let mut states = self.exchange_circuit.lock().await;
        let Some(state) = states.get_mut(&key) else {
            return false;
        };
        if state.opened_until.is_some_and(|until| until > now) {
            return true;
        }
        if state.opened_until.is_some() {
            state.opened_until = None;
        }
        false
    }

    async fn record_exchange_success(&self, exchange: &str) {
        let key =
            normalize_exchange_name(exchange).unwrap_or_else(|| exchange.to_ascii_lowercase());
        let mut states = self.exchange_circuit.lock().await;
        let state = states.entry(key).or_default();
        state.consecutive_failures = 0;
        state.opened_until = None;
        state.last_success_at = Some(current_unix_timestamp_f64());
        state.last_error = None;
    }

    async fn record_exchange_failure(&self, exchange: &str, error: &str) {
        let key =
            normalize_exchange_name(exchange).unwrap_or_else(|| exchange.to_ascii_lowercase());
        let now = current_unix_timestamp_f64();
        let mut states = self.exchange_circuit.lock().await;
        let state = states.entry(key).or_default();
        state.consecutive_failures = state.consecutive_failures.saturating_add(1);
        state.last_error = Some(error.chars().take(400).collect());
        if state.consecutive_failures >= EXCHANGE_BREAKER_FAILURE_THRESHOLD {
            let exponent = state
                .consecutive_failures
                .saturating_sub(EXCHANGE_BREAKER_FAILURE_THRESHOLD)
                .min(8);
            let cooldown = (EXCHANGE_BREAKER_BASE_COOLDOWN_SECONDS * 2_f64.powi(exponent as i32))
                .min(EXCHANGE_BREAKER_MAX_COOLDOWN_SECONDS);
            state.opened_until = Some(now + cooldown);
        }
    }

    pub async fn api_schema_snapshot(&self) -> AdaptiveApiSchema {
        self.api_schema.lock().await.clone()
    }

    async fn get_json(&self, path: &str, label: &str) -> Result<Value, String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("OctoBot {label} request failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Err(format!(
                "OctoBot {label} failed: HTTP {}: {}",
                status.as_u16(),
                text.trim()
            ));
        }
        let parsed: Value = match serde_json::from_str(&text) {
            Ok(parsed) => parsed,
            Err(err) => {
                let error = format!("OctoBot {label} parse failed: {err}");
                self.observe_failure("GET", path, label, Some(status.as_u16()), &error)
                    .await;
                return Err(error);
            }
        };
        self.observe_success("GET", path, label, &parsed).await;
        Ok(parsed)
    }

    async fn get_optional_json(&self, path: &str, label: &str) -> Result<Option<Value>, String> {
        self.request_optional_json(path, label, true).await
    }

    async fn request_optional_json(
        &self,
        path: &str,
        label: &str,
        adaptive_backoff: bool,
    ) -> Result<Option<Value>, String> {
        if adaptive_backoff && self.should_skip("GET", path).await {
            debug!(
                "trading: skipping OctoBot {} at {} due to adaptive schema backoff",
                label, path
            );
            return Ok(None);
        }
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("OctoBot {label} request failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status == StatusCode::NOT_FOUND {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Ok(None);
        }
        if !status.is_success() {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Err(format!(
                "OctoBot {label} failed: HTTP {}: {}",
                status.as_u16(),
                text.trim()
            ));
        }
        let parsed = match serde_json::from_str(&text) {
            Ok(parsed) => parsed,
            Err(err) => {
                let error = format!("OctoBot {label} parse failed: {err}");
                self.observe_failure("GET", path, label, Some(status.as_u16()), &error)
                    .await;
                return Err(error);
            }
        };
        self.observe_success("GET", path, label, &parsed).await;
        Ok(Some(parsed))
    }

    async fn get_optional_text(&self, path: &str, label: &str) -> Result<Option<String>, String> {
        self.request_optional_text(path, label, true).await
    }

    async fn request_optional_text(
        &self,
        path: &str,
        label: &str,
        adaptive_backoff: bool,
    ) -> Result<Option<String>, String> {
        if adaptive_backoff && self.should_skip("GET", path).await {
            debug!(
                "trading: skipping OctoBot {} at {} due to adaptive schema backoff",
                label, path
            );
            return Ok(None);
        }
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("OctoBot {label} request failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status == StatusCode::NOT_FOUND {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Ok(None);
        }
        if !status.is_success() {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Err(format!(
                "OctoBot {label} failed: HTTP {}: {}",
                status.as_u16(),
                text.trim()
            ));
        }
        self.observe_success("GET", path, label, &json!({ "body": "text" }))
            .await;
        Ok(Some(text))
    }

    async fn post_json_with_status(
        &self,
        path: &str,
        body: &Value,
        label: &str,
    ) -> Result<(StatusCode, Value), String> {
        self.post_json(path, body, label)
            .await
            .map_err(|e| format!("OctoBot {label} request failed: {e}"))
    }

    async fn post_json(
        &self,
        path: &str,
        body: &Value,
        label: &str,
    ) -> Result<(StatusCode, Value), reqwest::Error> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self.client.post(&url).json(body).send().await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let parsed = if text.trim().is_empty() {
            Value::Null
        } else {
            serde_json::from_str(&text).unwrap_or_else(|_| json!({ "message": text }))
        };
        if status.is_success() {
            self.observe_success("POST", path, label, &parsed).await;
        } else {
            self.observe_failure("POST", path, label, Some(status.as_u16()), text.trim())
                .await;
        }
        Ok((status, parsed))
    }

    async fn should_skip(&self, method: &str, path: &str) -> bool {
        self.api_schema.lock().await.should_skip(method, path)
    }

    async fn observe_success(&self, method: &str, path: &str, label: &str, body: &Value) {
        self.api_schema
            .lock()
            .await
            .observe_success(method, path, label, body);
        adaptive_schema::observe_success(OCTOBOT_API, method, path, label, body).await;
        api_issues::observe_api_recovery(OCTOBOT_API, method, path, label).await;
    }

    async fn observe_failure(
        &self,
        method: &str,
        path: &str,
        label: &str,
        status: Option<u16>,
        error: &str,
    ) {
        self.api_schema
            .lock()
            .await
            .observe_failure(method, path, label, status, error);
        adaptive_schema::observe_failure(OCTOBOT_API, method, path, label, status, error).await;
        api_issues::observe_api_failure(OCTOBOT_API, method, path, label, status, error).await;
    }

    /// Authenticate with OctoBot and establish a session cookie.
    pub async fn login(&self) -> Result<(), String> {
        match self.get_json("/api/ping", "ping").await {
            Ok(_) => {
                debug!("trading: OctoBot web API is reachable");
                Ok(())
            }
            Err(err) if self.password.is_some() => Err(format!(
                "{err}. OctoBot does not expose a JSON password-login endpoint; disable octobot_password for shared-auth cluster deployments or expose an authenticated API session."
            )),
            Err(err) => Err(err),
        }
    }

    // -----------------------------------------------------------------------
    // Status / health
    // -----------------------------------------------------------------------

    pub async fn get_status(&self) -> Result<OctobotStatus, String> {
        let ping = self.get_json("/api/ping", "ping").await?;
        let version = self
            .get_optional_json("/api/version", "version")
            .await?
            .and_then(|body| body.as_str().map(str::to_string));
        Ok(OctobotStatus {
            running: true,
            version,
            uptime_seconds: None,
            trading_enabled: ping.as_str().is_some_and(|value| value.contains("Running"))
                || !ping.is_null(),
        })
    }

    // -----------------------------------------------------------------------
    // Portfolio
    // -----------------------------------------------------------------------

    /// The holdings, or an error if they could not be read.
    ///
    /// Every request is made, also right after it failed. Skipping one for a
    /// while would return holdings without coins or without values, and an
    /// order would be planned as if nothing were held.
    pub async fn get_portfolio(&self) -> Result<OctobotPortfolio, String> {
        // OctoBot builds differ: some expose `/api/portfolio`, others only the
        // HTML `/portfolio` page.
        let api_portfolio = match self
            .request_optional_json("/api/portfolio", "portfolio", false)
            .await
        {
            Ok(body) => body,
            Err(err) if err.contains("parse failed") => {
                warn!(
                    "trading: OctoBot /api/portfolio returned a non-JSON body; falling back to /portfolio HTML: {}",
                    err
                );
                None
            }
            Err(err) => return Err(err),
        };

        if let Some(body) = api_portfolio {
            let mut portfolio = parse_portfolio_json(&body);
            if portfolio.total_value_usd.is_none() {
                // The JSON portfolio route in OctoBot 3.0 exposes balances
                // but omits both per-asset USD values and the total.  The
                // HTML route still contains the authoritative rendered
                // values, so use it to enrich the JSON result before trying
                // the historical endpoint (whose legacy values can be
                // malformed strings such as "4.16279.83").
                self.enrich_portfolio_from_html(&mut portfolio).await?;
            }
            if portfolio.total_value_usd.is_none() {
                self.enrich_portfolio_total_from_history(&mut portfolio)
                    .await?;
            }
            if !portfolio.currencies.is_empty() {
                return Ok(portfolio);
            }
        }

        if let Some(page) = self
            .request_optional_text("/portfolio", "portfolio page", false)
            .await?
            && let Some(mut portfolio) = parse_portfolio_html(&page)
            && !portfolio.currencies.is_empty()
        {
            if portfolio.total_value_usd.is_none() {
                self.enrich_portfolio_total_from_history(&mut portfolio)
                    .await?;
            }
            return Ok(portfolio);
        }

        // OctoBot answers like this while it starts.
        Err("OctoBot lists no holdings".to_string())
    }

    async fn enrich_portfolio_from_html(
        &self,
        portfolio: &mut OctobotPortfolio,
    ) -> Result<(), String> {
        let Some(page) = self
            .request_optional_text("/portfolio", "portfolio page enrichment", false)
            .await?
        else {
            return Ok(());
        };
        let Some(rendered) = parse_portfolio_html(&page) else {
            return Ok(());
        };

        if portfolio.total_value_usd.is_none() {
            portfolio.total_value_usd = rendered.total_value_usd;
        }
        for (symbol, rendered_balance) in rendered.currencies {
            let Some((_, balance)) = portfolio
                .currencies
                .iter_mut()
                .find(|(asset, _)| asset.eq_ignore_ascii_case(&symbol))
            else {
                portfolio.currencies.insert(symbol, rendered_balance);
                continue;
            };
            if balance.value_usd.is_none() {
                balance.value_usd = rendered_balance.value_usd;
            }
        }
        for (exchange, rendered_balances) in rendered.exchange_currencies {
            let balances = portfolio.exchange_currencies.entry(exchange).or_default();
            for (symbol, rendered_balance) in rendered_balances {
                if let Some(balance) = balances
                    .iter_mut()
                    .find(|(asset, _)| asset.eq_ignore_ascii_case(&symbol))
                    .map(|(_, balance)| balance)
                {
                    if balance.value_usd.is_none() {
                        balance.value_usd = rendered_balance.value_usd;
                    }
                } else {
                    balances.insert(symbol, rendered_balance);
                }
            }
        }
        Ok(())
    }

    async fn enrich_portfolio_total_from_history(
        &self,
        portfolio: &mut OctobotPortfolio,
    ) -> Result<(), String> {
        if portfolio.total_value_usd.is_some() {
            return Ok(());
        }
        if let Some(body) = self
            .request_optional_json(
                "/api/historical_portfolio_value?currency=USDT",
                "historical portfolio",
                false,
            )
            .await?
        {
            portfolio.total_value_usd = parse_latest_portfolio_value(&body);
        }
        Ok(())
    }

    /// Ask OctoBot to refresh exchange balances before reading portfolio data.
    ///
    /// This is useful right before sell decisions: OctoBot can lag briefly
    /// after fills/transfers, and stale balances can lead to avoidable
    /// "balance unavailable" skips in Gail.
    ///
    /// An error names only its kind, because the trading status shows it: the
    /// answer or the address may hold what does not belong there.
    pub async fn refresh_portfolio(&self) -> Result<(), String> {
        let answer = self
            .post_json("/api/refresh_portfolio", &json!({}), "refresh portfolio")
            .await;
        match answer {
            Ok((status, _)) if status.is_success() => Ok(()),
            Ok((status, _)) => Err(format!("HTTP {}", status.as_u16())),
            Err(error) if error.is_timeout() => Err("timeout".to_string()),
            Err(error) if error.is_connect() => Err("no connection".to_string()),
            Err(_) => Err("no answer".to_string()),
        }
    }

    // -----------------------------------------------------------------------
    // Trading pair activation / market status
    // -----------------------------------------------------------------------

    pub async fn ensure_trading_pair_active_for_order(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Result<TradingPairActivationStatus, String> {
        let Some(exchange_key) = normalize_exchange_name(exchange) else {
            return Err(format!(
                "Invalid exchange `{exchange}` while checking OctoBot trading pair activation"
            ));
        };
        let Some(normalized_symbol) = normalize_trading_symbol(symbol) else {
            return Err(format!(
                "Invalid symbol `{symbol}` while checking OctoBot trading pair activation"
            ));
        };

        if self
            .market_status_contains_pair(&exchange_key, &normalized_symbol)
            .await?
        {
            self.clear_trading_pair_restart_cooldown(&exchange_key, &normalized_symbol)
                .await;
            return Ok(TradingPairActivationStatus {
                ready: true,
                restart_required: false,
                changed: false,
                message: format!(
                    "{exchange_key}/{normalized_symbol} already active in OctoBot market status"
                ),
            });
        }

        let config_changed = self.ensure_symbol_in_config(&normalized_symbol).await?;
        self.ensure_symbol_in_watchlist(&normalized_symbol).await?;

        let restart_key = trading_pair_restart_key(&exchange_key, &normalized_symbol);
        if self.trading_pair_restart_on_cooldown(&restart_key).await {
            return Ok(TradingPairActivationStatus {
                ready: false,
                restart_required: true,
                changed: config_changed,
                message: format!(
                    "{exchange_key}/{normalized_symbol} not active yet; restart already requested recently, waiting for OctoBot restart to apply pair changes"
                ),
            });
        }

        self.request_restart().await?;
        self.record_trading_pair_restart_request(&restart_key).await;

        Ok(TradingPairActivationStatus {
            ready: false,
            restart_required: true,
            changed: config_changed,
            message: format!(
                "{exchange_key}/{normalized_symbol} was not active in market status; requested OctoBot restart to apply trading pair changes"
            ),
        })
    }

    pub async fn remove_trading_pair_configuration(
        &self,
        symbol: &str,
    ) -> Result<TradingPairActivationStatus, String> {
        let Some(normalized_symbol) = normalize_trading_symbol(symbol) else {
            return Err(format!(
                "Invalid symbol `{symbol}` while removing OctoBot trading pair"
            ));
        };

        let config_changed = self.remove_symbol_from_config(&normalized_symbol).await?;
        self.remove_symbol_from_watchlist(&normalized_symbol)
            .await?;

        if !config_changed {
            return Ok(TradingPairActivationStatus {
                ready: true,
                restart_required: false,
                changed: false,
                message: format!(
                    "{normalized_symbol} not present in configured currencies; no restart needed"
                ),
            });
        }

        self.request_restart().await?;
        Ok(TradingPairActivationStatus {
            ready: false,
            restart_required: true,
            changed: true,
            message: format!(
                "{normalized_symbol} removed from configured currencies; requested OctoBot restart to apply removal"
            ),
        })
    }

    async fn market_status_contains_pair(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Result<bool, String> {
        let Some(html) = self.get_optional_text("/trading", "trading page").await? else {
            return Ok(false);
        };
        let rows = parse_trading_page_symbol_status_rows(&html);
        self.observe_trading_page_rows(&rows).await;
        let Some(exchange_key) = normalize_exchange_name(exchange) else {
            return Ok(false);
        };

        Ok(rows.iter().any(|row| {
            normalize_exchange_name(&row.exchange_name).is_some_and(|name| name == exchange_key)
                && row.symbol.eq_ignore_ascii_case(symbol)
        }))
    }

    async fn observe_trading_page_rows(&self, rows: &[TradingPageSymbolStatusRow]) {
        if rows.is_empty() {
            return;
        }
        let mut cache = self.exchange_id_by_name.lock().await;
        for row in rows {
            if let Some(exchange_key) = normalize_exchange_name(&row.exchange_name) {
                cache
                    .entry(exchange_key)
                    .or_insert_with(|| row.exchange_id.clone());
            }
        }
    }

    async fn ensure_symbol_in_config(&self, symbol: &str) -> Result<bool, String> {
        let configured = self.get_configured_currency_map().await?;
        if configured_currency_map_contains_symbol(&configured, symbol) {
            return Ok(false);
        }

        let currency_key = best_currency_key_for_symbol(&configured, symbol).unwrap_or_else(|| {
            symbol_base_asset(symbol)
                .unwrap_or(symbol)
                .to_ascii_uppercase()
        });

        let mut currencies_payload = serde_json::Map::new();
        currencies_payload.insert(
            currency_key.clone(),
            json!({
                "enabled": true,
                "pairs": [symbol]
            }),
        );
        let payload = json!({
            "action": "update",
            "currencies": Value::Object(currencies_payload)
        });
        let (status, body) = self
            .post_json_with_status("/api/set_config_currency", &payload, "set config currency")
            .await?;
        if !status.is_success() {
            let detail = extract_attempt_message(&body)
                .unwrap_or_else(|| summarize_order_attempt_body(&body));
            return Err(format!(
                "OctoBot set_config_currency failed for {symbol}: HTTP {}: {detail}",
                status.as_u16()
            ));
        }

        Ok(true)
    }

    async fn remove_symbol_from_config(&self, symbol: &str) -> Result<bool, String> {
        let configured = self.get_configured_currency_map().await?;
        if configured.is_empty() {
            return Ok(false);
        }

        let mut changed = false;
        let mut updated = serde_json::Map::new();

        for (currency, entry) in configured {
            let enabled = entry
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let pairs = configured_currency_pairs(&entry);
            let filtered_pairs = pairs
                .into_iter()
                .filter(|pair| !pair.eq_ignore_ascii_case(symbol))
                .collect::<Vec<_>>();
            if filtered_pairs.is_empty() {
                if configured_currency_contains_symbol(&entry, symbol) {
                    changed = true;
                }
                continue;
            }

            if filtered_pairs.len() != configured_currency_pairs(&entry).len() {
                changed = true;
            }

            updated.insert(
                currency,
                json!({
                    "enabled": enabled,
                    "pairs": filtered_pairs
                }),
            );
        }

        if !changed {
            return Ok(false);
        }

        let payload = json!({
            "action": "replace",
            "currencies": Value::Object(updated)
        });
        let (status, body) = self
            .post_json_with_status("/api/set_config_currency", &payload, "set config currency")
            .await?;
        if status.is_success() {
            return Ok(true);
        }

        let detail =
            extract_attempt_message(&body).unwrap_or_else(|| summarize_order_attempt_body(&body));
        Err(format!(
            "OctoBot set_config_currency replace failed while removing {symbol}: HTTP {}: {detail}",
            status.as_u16()
        ))
    }

    async fn get_configured_currency_map(&self) -> Result<serde_json::Map<String, Value>, String> {
        let body = self
            .get_optional_json("/api/get_config_currency", "configured currencies")
            .await?
            .unwrap_or_else(|| json!({}));
        Ok(body.as_object().cloned().unwrap_or_default())
    }

    async fn ensure_symbol_in_watchlist(&self, symbol: &str) -> Result<(), String> {
        let payload = json!({
            "symbol": symbol,
            "action": "add"
        });
        let (status, body) = self
            .post_json_with_status("/watched_symbols", &payload, "watched symbols")
            .await?;
        if status.is_success() {
            return Ok(());
        }
        let detail =
            extract_attempt_message(&body).unwrap_or_else(|| summarize_order_attempt_body(&body));
        Err(format!(
            "OctoBot watched_symbols add failed for {symbol}: HTTP {}: {detail}",
            status.as_u16()
        ))
    }

    async fn remove_symbol_from_watchlist(&self, symbol: &str) -> Result<(), String> {
        let payload = json!({
            "symbol": symbol,
            "action": "remove"
        });
        let (status, body) = self
            .post_json_with_status("/watched_symbols", &payload, "watched symbols")
            .await?;
        if status.is_success() {
            return Ok(());
        }
        let detail =
            extract_attempt_message(&body).unwrap_or_else(|| summarize_order_attempt_body(&body));
        Err(format!(
            "OctoBot watched_symbols remove failed for {symbol}: HTTP {}: {detail}",
            status.as_u16()
        ))
    }

    async fn request_restart(&self) -> Result<(), String> {
        let (status, body) = self
            .post_json_with_status("/commands/restart", &json!({}), "restart command")
            .await?;
        if status.is_success() {
            return Ok(());
        }
        let detail =
            extract_attempt_message(&body).unwrap_or_else(|| summarize_order_attempt_body(&body));
        Err(format!(
            "OctoBot restart command failed: HTTP {}: {detail}",
            status.as_u16()
        ))
    }

    async fn trading_pair_restart_on_cooldown(&self, pair_key: &str) -> bool {
        let now = current_unix_timestamp_f64();
        self.trading_pair_restart_cooldown_until
            .lock()
            .await
            .get(pair_key)
            .is_some_and(|until| *until > now)
    }

    async fn record_trading_pair_restart_request(&self, pair_key: &str) {
        let mut cooldown = self.trading_pair_restart_cooldown_until.lock().await;
        cooldown.insert(
            pair_key.to_string(),
            current_unix_timestamp_f64() + TRADING_PAIR_RESTART_COOLDOWN_SECONDS,
        );
    }

    async fn clear_trading_pair_restart_cooldown(&self, exchange: &str, symbol: &str) {
        let key = trading_pair_restart_key(exchange, symbol);
        self.trading_pair_restart_cooldown_until
            .lock()
            .await
            .remove(&key);
    }

    // -----------------------------------------------------------------------
    // Orders
    // -----------------------------------------------------------------------

    pub async fn get_open_orders(&self) -> Result<Vec<OctobotOrder>, String> {
        let body = self.get_json("/api/orders", "open orders").await?;
        parse_orders_array(&body)
    }

    pub async fn get_trade_history(&self, limit: usize) -> Result<Vec<OctobotTrade>, String> {
        let mut trades = self.get_all_trade_history().await?;
        trades.truncate(limit);
        Ok(trades)
    }

    /// Fetch the complete OctoBot execution ledger.  The `/api/trades`
    /// endpoint already returns the full persisted list; Gail applies limits
    /// only to bounded UI/order-detection callers.
    pub async fn get_all_trade_history(&self) -> Result<Vec<OctobotTrade>, String> {
        let body = self.get_json("/api/trades", "trade history").await?;
        parse_trades_array(&body)
    }

    pub async fn place_buy_order(
        &self,
        exchange: &str,
        symbol: &str,
        amount_usd: f64,
    ) -> Result<OctobotOrderResult, String> {
        self.place_order(exchange, symbol, "buy", amount_usd)
            .await
            .map_err(|err| err.to_string())
    }

    pub async fn place_sell_order(
        &self,
        exchange: &str,
        symbol: &str,
        amount_usd: f64,
    ) -> Result<OctobotOrderResult, String> {
        self.place_order(exchange, symbol, "sell", amount_usd)
            .await
            .map_err(|err| err.to_string())
    }

    /// Place a market order for `side` (`buy` or `sell`). Unlike
    /// [`Self::place_buy_order`] and [`Self::place_sell_order`], the error
    /// says when OctoBot proved that the venue did not create the order.
    /// Without a price, venue order rules can check only the cost; prefer
    /// [`Self::place_order_at`].
    pub async fn place_order(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
        amount_usd: f64,
    ) -> Result<OctobotOrderResult, OrderPlacementError> {
        self.place_order_at(exchange, symbol, side, amount_usd, None)
            .await
    }

    /// [`Self::place_order`] at `reference_price`, so the venue order rules
    /// can check the quantity the order rounds down to as well as its cost.
    pub async fn place_order_at(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
        amount_usd: f64,
        reference_price: Option<f64>,
    ) -> Result<OctobotOrderResult, OrderPlacementError> {
        let mut minimum = None;
        if let Some(rules) = &self.venue_order_rules
            && let Some(side) = normalize_order_side(side)
            && amount_usd.is_finite()
            && amount_usd > 0.0
        {
            let size = OrderSize::Notional {
                amount_usd,
                price: reference_price,
            };
            let check = rules.check(exchange, symbol, side, size).await;
            if let Some(rejection) = check.rejection(exchange, symbol, side) {
                return Err(OrderPlacementError::BelowVenueMinimum(rejection));
            }
            minimum = Some(check.minimum);
        }
        match self
            .send_market_order(exchange, symbol, side, amount_usd)
            .await
        {
            Err(OrderPlacementError::BelowVenueMinimum(mut rejection)) => {
                if let Some(minimum) = &minimum {
                    merge_minimum(&mut rejection, minimum);
                }
                Err(OrderPlacementError::BelowVenueMinimum(rejection))
            }
            other => other,
        }
    }

    /// The market order itself, after any venue order rules check.
    async fn send_market_order(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
        amount_usd: f64,
    ) -> Result<OctobotOrderResult, OrderPlacementError> {
        let order_path_started = Instant::now();
        let normalized_side = normalize_order_side(side)
            .ok_or_else(|| format!("Unsupported trade side `{side}`: expected buy or sell"))?;

        if !amount_usd.is_finite() || amount_usd <= 0.0 {
            return Err(format!(
                "Invalid trade amount `{amount_usd}`: expected a positive finite USD value"
            )
            .into());
        }

        let rounded_amount = ((amount_usd * 100.0).round() / 100.0).max(0.01);

        let preferred_mode = { *self.preferred_order_submission_mode.lock().await };
        let direct_mode = { *self.direct_acknowledged_order_mode.lock().await };
        let mut baseline = if preferred_mode.is_some() && preferred_mode == direct_mode {
            None
        } else {
            Some(self.capture_order_baseline().await)
        };
        let request_started_at = current_unix_timestamp_f64();

        let modes = ordered_submission_modes(preferred_mode);
        let mut attempts = Vec::new();
        let mut submission_amount = rounded_amount;
        let mut sell_retry_attempts_remaining: usize =
            if normalized_side == "sell" { 2 } else { 0 };

        loop {
            let canonical_order = json!({
                "exchange": exchange,
                "symbol": symbol,
                "side": normalized_side,
                "type": "market",
                "order_type": "market",
                "amount": submission_amount,
                "amount_usd": submission_amount,
                "price": serde_json::Value::Null,
            });

            let mut saw_portfolio_negative_rejection = false;
            let mut suggested_retry_amount_usd: Option<f64> = None;

            for mode in modes.iter().copied() {
                // A proven direct endpoint is one POST on the usual path.
                // If it rejects the request, capture a baseline before any
                // other endpoint can be tried.
                if baseline.is_none() && Some(mode) != direct_mode {
                    baseline = Some(self.capture_order_baseline().await);
                }
                let (path, payload, label) = build_order_submission(
                    mode,
                    exchange,
                    symbol,
                    normalized_side,
                    submission_amount,
                    &canonical_order,
                );

                match self
                    .attempt_order_submission(
                        mode,
                        path,
                        &payload,
                        label,
                        exchange,
                        symbol,
                        normalized_side,
                        submission_amount,
                        baseline.as_ref(),
                        request_started_at,
                        &mut attempts,
                    )
                    .await?
                {
                    OrderSubmissionAttempt::Accepted {
                        result,
                        direct_acknowledgement,
                    } => {
                        {
                            let mut preferred = self.preferred_order_submission_mode.lock().await;
                            *preferred = Some(mode);
                        }
                        {
                            let mut direct = self.direct_acknowledged_order_mode.lock().await;
                            *direct = direct_acknowledgement.then_some(mode);
                        }

                        debug!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            direct_acknowledgement,
                            baseline_captured = baseline.is_some(),
                            order_path_latency_ms = order_path_started.elapsed().as_millis(),
                            "trading: selected OctoBot order submission mode"
                        );

                        return Ok(result);
                    }

                    OrderSubmissionAttempt::Rejected => {
                        debug!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            "trading: OctoBot order submission mode rejected order; trying next candidate"
                        );
                    }

                    OrderSubmissionAttempt::RejectedPortfolioNegative { retry_amount_usd } => {
                        saw_portfolio_negative_rejection = true;
                        if let Some(candidate) =
                            retry_amount_usd.filter(|value| value.is_finite() && *value > 0.0)
                        {
                            suggested_retry_amount_usd = Some(
                                suggested_retry_amount_usd
                                    .map_or(candidate, |current| current.min(candidate)),
                            );
                        }
                        warn!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            retry_amount_usd = suggested_retry_amount_usd,
                            "trading: OctoBot rejected sell order due to portfolio precision/availability; retrying with a smaller amount"
                        );
                        break;
                    }

                    OrderSubmissionAttempt::RejectedBelowVenueMinimum(mut rejection) => {
                        warn!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            min_cost = ?rejection.min_cost,
                            min_amount = ?rejection.min_amount,
                            checked_by = ?rejection.checked_by,
                            "trading: OctoBot refused order below the venue minimum order size; nothing was created, skipping fallback endpoints"
                        );
                        rejection.message = format!(
                            "OctoBot refused {normalized_side} order for {exchange} {symbol} ${submission_amount:.2}: below the venue minimum order size ({}). Tried: {}",
                            rejection.message,
                            attempts.join(" | ")
                        );
                        return Err(OrderPlacementError::BelowVenueMinimum(rejection));
                    }

                    OrderSubmissionAttempt::RejectedNonPositiveQuantity => {
                        warn!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            "trading: OctoBot rejected order due to non-positive adapted quantity; skipping fallback endpoints"
                        );
                        return Err(format!(
                            "OctoBot rejected {normalized_side} order for {exchange} {symbol} ${submission_amount:.2}: quantity became non-positive after market adaptation. Tried: {}",
                            attempts.join(" | ")
                        )
                        .into());
                    }

                    OrderSubmissionAttempt::AmbiguousAccepted => {
                        warn!(
                            ?mode,
                            exchange = %exchange,
                            symbol = %symbol,
                            side = %normalized_side,
                            amount_usd = submission_amount,
                            "trading: OctoBot order outcome is ambiguous; refusing fallback to avoid duplicate order"
                        );

                        return Err(format!(
                            "OctoBot order submission via {mode:?} had no order acknowledgement or returned an uncertain server error. Refusing to try additional mutating endpoints to avoid duplicate orders. Tried: {}",
                            attempts.join(" | ")
                        )
                        .into());
                    }
                }
            }

            if sell_retry_attempts_remaining > 0
                && saw_portfolio_negative_rejection
                && let Some(retry_amount) = suggested_retry_amount_usd
                    .or_else(|| reduced_sell_retry_amount(submission_amount))
            {
                attempts.push(format!(
                    "sell-retry amount_usd={submission_amount:.2}->{retry_amount:.2} after portfolio-negative rejection"
                ));
                warn!(
                    exchange = %exchange,
                    symbol = %symbol,
                    side = %normalized_side,
                    amount_usd = submission_amount,
                    retry_amount_usd = retry_amount,
                    "trading: retrying sell order with reduced amount after portfolio-negative rejection"
                );
                submission_amount = retry_amount;
                sell_retry_attempts_remaining = sell_retry_attempts_remaining.saturating_sub(1);
                continue;
            }

            return Err(format!(
                "OctoBot order placement failed for {exchange} {symbol} {normalized_side} ${submission_amount:.2}. Tried: {}",
                attempts.join(" | ")
            )
            .into());
        }
    }

    /// Cancel one order. `Ok` when it is cancelled, the cancel is pending, or
    /// nothing is left to cancel.
    pub async fn cancel_order(&self, order_id: &str) -> Result<(), String> {
        self.cancel_order_detailed(order_id).await.map(|_| ())
    }

    /// Cancel one order by OctoBot or exchange id (overlay patch 0055).
    pub async fn cancel_order_detailed(&self, order_id: &str) -> Result<CancelOutcome, String> {
        let order_id = order_id.trim();
        if order_id.is_empty() {
            return Err("cancel order: empty order id".to_string());
        }
        let body = json!({ "id": order_id });
        let (status, reply) = self
            .post_json_with_status("/api/orders?action=cancel_order", &body, "cancel order")
            .await?;
        parse_cancel_reply(status, &reply)
    }

    /// Rest a limit order (overlay patches 0012 and 0055). Exactly one
    /// request on the direct route: a resting order must never be duplicated
    /// by a fallback, so an uncertain outcome is returned as such and the
    /// caller reconciles against open orders before trying again.
    ///
    /// With venue order rules attached, an order below the venue minimum is
    /// not sent (see [`Self::with_venue_order_rules`]).
    pub async fn place_limit_order(
        &self,
        request: &LimitOrderRequest,
    ) -> Result<PlacedLimitOrder, LimitOrderError> {
        let body = limit_order_body(request)?;
        let mut minimum = None;
        if let Some(rules) = &self.venue_order_rules
            && let Some(side) = normalize_order_side(&request.side)
        {
            let size = OrderSize::Limit {
                quantity: request.quantity,
                price: request.price,
            };
            let check = rules
                .check(&request.exchange, &request.symbol, side, size)
                .await;
            if let Some(rejection) = check.rejection(&request.exchange, &request.symbol, side) {
                return Err(LimitOrderError::BelowVenueMinimum(rejection));
            }
            minimum = Some(check.minimum);
        }
        let (status, reply) = self
            .post_json_with_status(
                "/api/orders?action=create_order",
                &body,
                "create limit order",
            )
            .await
            .map_err(LimitOrderError::Uncertain)?;
        parse_limit_order_reply(status, &reply).map_err(|error| match (error, &minimum) {
            (LimitOrderError::BelowVenueMinimum(mut rejection), Some(minimum)) => {
                merge_minimum(&mut rejection, minimum);
                LimitOrderError::BelowVenueMinimum(rejection)
            }
            (error, _) => error,
        })
    }

    /// One order's state by OctoBot or exchange id (overlay patch 0055).
    /// `Ok(None)` when OctoBot has no record of it.
    pub async fn get_order_status(
        &self,
        order_id: &str,
    ) -> Result<Option<OrderStatusReport>, String> {
        let order_id = order_id.trim();
        if order_id.is_empty() {
            return Err("get order: empty order id".to_string());
        }
        let encoded: String = form_urlencoded::byte_serialize(order_id.as_bytes()).collect();
        let path = format!("/api/orders?action=get_order&id={encoded}");
        let url = format!("{}{}", self.base_url, path);
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|error| format!("OctoBot get order request failed: {error}"))?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        let reply: Value = if text.trim().is_empty() {
            Value::Null
        } else {
            serde_json::from_str(&text).unwrap_or_else(|_| json!({ "message": text }))
        };
        // An unknown id is an answer, not an API failure.
        if status.is_success() || status == StatusCode::NOT_FOUND {
            self.observe_success("GET", "/api/orders?action=get_order", "get order", &reply)
                .await;
        } else {
            self.observe_failure(
                "GET",
                "/api/orders?action=get_order",
                "get order",
                Some(status.as_u16()),
                text.trim(),
            )
            .await;
        }
        parse_order_status_reply(status, &reply)
    }

    async fn attempt_order_submission(
        &self,
        mode: OctobotOrderSubmissionMode,
        path: &str,
        payload: &Value,
        label: &str,
        exchange: &str,
        symbol: &str,
        side: &str,
        amount_usd: f64,
        baseline: Option<&OrderPlacementBaseline>,
        request_started_at: f64,
        attempts: &mut Vec<String>,
    ) -> Result<OrderSubmissionAttempt, String> {
        let (status, body) = self.post_json_with_status(path, payload, label).await?;

        if !status.is_success() {
            let summarized = summarize_order_attempt_body(&body);
            attempts.push(format!(
                "{mode:?} {path} => HTTP {} {}",
                status.as_u16(),
                summarized
            ));

            // A definite refusal of this order, not a failing endpoint: keep
            // the endpoint preferred and never try another one.
            if status.is_client_error()
                && let Some(rejection) = venue_minimum_rejection_from_body(&body)
            {
                return Ok(OrderSubmissionAttempt::RejectedBelowVenueMinimum(rejection));
            }

            // If the cached preferred mode starts failing, forget it so future
            // calls can re-discover a working mode.
            let mut preferred = self.preferred_order_submission_mode.lock().await;
            if *preferred == Some(mode) {
                *preferred = None;
            }
            let mut direct = self.direct_acknowledged_order_mode.lock().await;
            if *direct == Some(mode) {
                *direct = None;
            }

            // A server error can occur after OctoBot has already handed the
            // order to an exchange, whatever its text says. Never send the
            // order again, in full or smaller, here or to another endpoint,
            // when the server cannot prove that the request was rejected.
            if status.is_server_error() {
                return Ok(OrderSubmissionAttempt::AmbiguousAccepted);
            }

            if normalize_order_side(side) == Some("sell")
                && body_has_portfolio_negative_rejection(&body)
            {
                return Ok(OrderSubmissionAttempt::RejectedPortfolioNegative {
                    retry_amount_usd: retry_amount_from_portfolio_negative_rejection(
                        &body, amount_usd,
                    ),
                });
            }

            if body_has_non_positive_quantity_rejection(&body) {
                return Ok(OrderSubmissionAttempt::RejectedNonPositiveQuantity);
            }

            return Ok(OrderSubmissionAttempt::Rejected);
        }

        if let Some(result) =
            parse_order_result_body(&body, exchange, symbol, side, amount_usd, path)
        {
            attempts.push(format!(
                "{mode:?} {path} => acknowledged ({})",
                summarize_order_attempt_body(&body)
            ));

            return Ok(OrderSubmissionAttempt::Accepted {
                result,
                direct_acknowledgement: true,
            });
        }

        let observed_result = if let Some(baseline) = baseline {
            self.wait_for_order_side_effects(
                exchange,
                symbol,
                side,
                amount_usd,
                baseline,
                request_started_at,
            )
            .await
        } else {
            None
        };
        if let Some(result) = observed_result {
            attempts.push(format!(
                "{mode:?} {path} => accepted (observed order side-effects)"
            ));

            return Ok(OrderSubmissionAttempt::Accepted {
                result,
                direct_acknowledgement: false,
            });
        }

        attempts.push(format!(
            "{mode:?} {path} => HTTP {} without order acknowledgement ({})",
            status.as_u16(),
            summarize_order_attempt_body(&body)
        ));

        Ok(OrderSubmissionAttempt::AmbiguousAccepted)
    }

    async fn capture_order_baseline(&self) -> OrderPlacementBaseline {
        let mut baseline = OrderPlacementBaseline {
            captured_at: current_unix_timestamp_f64(),
            ..OrderPlacementBaseline::default()
        };

        // Both reads describe the same pre-submit baseline. Run them together
        // so the order path waits for the slower read, not the sum of both.
        let (orders_result, trades_result) =
            tokio::join!(self.get_open_orders(), self.get_trade_history(50));
        if let Ok(orders) = orders_result {
            baseline.open_orders_captured = true;
            baseline
                .open_order_ids
                .extend(orders.into_iter().map(|order| order.id));
        }

        if let Ok(trades) = trades_result {
            baseline.trades_captured = true;
            baseline.latest_trade_ts = trades
                .iter()
                .filter_map(|trade| trade.timestamp)
                .reduce(f64::max);
            baseline.trade_ids.extend(
                trades
                    .into_iter()
                    .filter_map(|trade| trade.id)
                    .filter(|id| !id.trim().is_empty()),
            );
        }

        baseline
    }

    async fn wait_for_order_side_effects(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
        amount_usd: f64,
        baseline: &OrderPlacementBaseline,
        request_started_at: f64,
    ) -> Option<OctobotOrderResult> {
        const ORDER_POLL_DELAY_MS: u64 = 500;

        for _ in 0..MAX_ORDER_POLL_ATTEMPTS {
            if let Ok(open_orders) = self.get_open_orders().await
                && let Some(order) = open_orders.into_iter().find(|order| {
                    order.symbol.eq_ignore_ascii_case(symbol)
                        && side_matches(&order.side, side)
                        && is_new_open_order(order, baseline, request_started_at)
                })
            {
                return Some(OctobotOrderResult {
                    order_id: order.id,
                    symbol: if order.symbol.is_empty() {
                        symbol.to_string()
                    } else {
                        order.symbol
                    },
                    side: if order.side.is_empty() {
                        side.to_string()
                    } else {
                        order.side
                    },
                    amount: if order.amount > 0.0 {
                        order.amount
                    } else {
                        amount_usd
                    },
                    price: order.price,
                    status: if order.status.is_empty() {
                        "submitted".to_string()
                    } else {
                        order.status
                    },
                    acknowledged: false,
                });
            }

            if let Ok(trades) = self.get_trade_history(30).await
                && let Some(trade) = trades.into_iter().find(|trade| {
                    trade.symbol.eq_ignore_ascii_case(symbol)
                        && side_matches(&trade.side, side)
                        && is_new_trade(trade, baseline, request_started_at)
                })
            {
                let ts = trade.timestamp.unwrap_or_else(current_unix_timestamp_f64);
                return Some(OctobotOrderResult {
                    order_id: trade.id.unwrap_or_else(|| format!("filled-{ts:.3}")),
                    symbol: if trade.symbol.is_empty() {
                        symbol.to_string()
                    } else {
                        trade.symbol
                    },
                    side: if trade.side.is_empty() {
                        side.to_string()
                    } else {
                        trade.side
                    },
                    amount: if trade.amount > 0.0 {
                        trade.amount
                    } else {
                        amount_usd
                    },
                    price: Some(trade.price),
                    status: "filled".to_string(),
                    acknowledged: false,
                });
            }

            sleep(Duration::from_millis(ORDER_POLL_DELAY_MS)).await;
        }

        let _ = exchange;
        None
    }

    // -----------------------------------------------------------------------
    // Exchanges and symbols
    // -----------------------------------------------------------------------

    pub async fn get_exchange_info(&self) -> Result<Vec<OctobotExchange>, String> {
        let mut exchanges_by_key: HashMap<String, OctobotExchange> = HashMap::new();
        let mut exchange_ids_by_key: HashMap<String, String> = HashMap::new();
        let mut trading_symbols_by_exchange: HashMap<String, HashSet<String>> = HashMap::new();

        if let Some(exchange_body) = self
            .get_optional_json("/api/first_exchange_details", "first exchange details")
            .await?
        {
            let exchange_data = unwrap_octobot_data(&exchange_body);
            if let Some(exchange_name_key) = exchange_data
                .get("exchange_name")
                .or_else(|| exchange_data.get("name"))
                .and_then(Value::as_str)
                .and_then(normalize_exchange_name)
            {
                exchanges_by_key
                    .entry(exchange_name_key.clone())
                    .or_insert_with(|| OctobotExchange {
                        name: exchange_name_key.clone(),
                        enabled: true,
                        market_status_symbols: Vec::new(),
                        symbols: Vec::new(),
                    });
                if let Some(exchange_id) = exchange_data
                    .get("exchange_id")
                    .or_else(|| exchange_data.get("id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                {
                    exchange_ids_by_key.insert(exchange_name_key, exchange_id.to_string());
                }
            }
        }

        // Some OctoBot releases keep this URL as a browser page and return
        // HTTP 200 HTML instead of JSON.  It is an optional enrichment
        // surface: first_exchange_details, the trading page, and configured
        // currency data are sufficient to identify usable markets.  Do not
        // let a successful-but-non-JSON compatibility page abort the whole
        // exchange discovery cycle.
        let exchange_body = match self.get_optional_json("/api/exchanges", "exchanges").await {
            Ok(body) => body,
            Err(error) if error.contains("parse failed") => {
                debug!(
                    "trading: OctoBot /api/exchanges returned a non-JSON compatibility page: {}",
                    error
                );
                None
            }
            Err(error) => return Err(error),
        };
        if let Some(body) = exchange_body {
            for entry in parse_exchange_info_entries(&body) {
                let Some(exchange_name_key) = normalize_exchange_name(&entry.name) else {
                    continue;
                };
                let exchange = exchanges_by_key
                    .entry(exchange_name_key.clone())
                    .or_insert_with(|| OctobotExchange {
                        name: exchange_name_key.clone(),
                        enabled: entry.enabled,
                        market_status_symbols: Vec::new(),
                        symbols: Vec::new(),
                    });
                exchange.enabled |= entry.enabled;
                if let Some(exchange_id) = entry.exchange_id {
                    exchange_ids_by_key
                        .entry(exchange_name_key.clone())
                        .or_insert(exchange_id);
                }
                for symbol in entry.symbols {
                    trading_symbols_by_exchange
                        .entry(exchange_name_key.clone())
                        .or_default()
                        .insert(symbol);
                }
            }
        }

        if let Some(trading_page_html) = self.get_optional_text("/trading", "trading page").await? {
            for row in parse_trading_page_symbol_status_rows(&trading_page_html) {
                let Some(exchange_name_key) = normalize_exchange_name(&row.exchange_name) else {
                    continue;
                };
                exchanges_by_key
                    .entry(exchange_name_key.clone())
                    .or_insert_with(|| OctobotExchange {
                        name: exchange_name_key.clone(),
                        enabled: true,
                        market_status_symbols: Vec::new(),
                        symbols: Vec::new(),
                    });
                exchange_ids_by_key
                    .entry(exchange_name_key.clone())
                    .or_insert(row.exchange_id);
                if let Some(symbol) = normalize_trading_symbol(&row.symbol) {
                    trading_symbols_by_exchange
                        .entry(exchange_name_key)
                        .or_default()
                        .insert(symbol);
                }
            }
        }

        if exchanges_by_key.is_empty() {
            return Ok(Vec::new());
        }

        for exchange in exchanges_by_key.values_mut() {
            let (mut configured_symbols, exchange_universe_available) = self
                // Always enrich the configured/status surface with the
                // exchange-listed universe. New listings are not guaranteed
                // to appear in OctoBot's trading-status table yet.
                .configured_symbols(Some(exchange.name.as_str()), true)
                .await
                .unwrap_or_default();
            configured_symbols.sort();
            configured_symbols.dedup();

            let configured_symbol_keys = configured_symbols
                .iter()
                .map(|symbol| symbol.to_ascii_uppercase())
                .collect::<HashSet<_>>();

            let mut prioritized_trading_symbols = trading_symbols_by_exchange
                .get(&exchange.name)
                .map(|symbols| symbols.iter().cloned().collect::<Vec<_>>())
                .unwrap_or_default();
            prioritized_trading_symbols.sort();
            prioritized_trading_symbols.dedup();
            // Trading-page rows can outlive an exchange listing (and can
            // contain an asset that was returned by another exchange). Once
            // the current exchange universe is available, it is the source
            // of truth for snapshot requests. Keep status-only rows only
            // during an unavailable-universe fallback.
            if exchange_universe_available {
                prioritized_trading_symbols
                    .retain(|symbol| configured_symbol_keys.contains(&symbol.to_ascii_uppercase()));
            }
            exchange.market_status_symbols = prioritized_trading_symbols.clone();

            let mut symbols = Vec::new();
            let mut seen_symbols = HashSet::new();
            for symbol in prioritized_trading_symbols
                .into_iter()
                .chain(configured_symbols.into_iter())
            {
                let symbol_key = symbol.to_ascii_uppercase();
                if seen_symbols.insert(symbol_key) {
                    symbols.push(symbol);
                }
            }
            exchange.symbols = symbols;
        }

        {
            let mut cache = self.exchange_id_by_name.lock().await;
            for (exchange_name_key, exchange_id) in exchange_ids_by_key {
                cache.insert(exchange_name_key, exchange_id);
            }
        }

        let mut exchanges = exchanges_by_key.into_values().collect::<Vec<_>>();
        exchanges.sort_by(|left, right| left.name.cmp(&right.name));
        // Exchange metadata is an independent health signal.  A restart can
        // leave a durable breaker open after OctoBot was temporarily
        // unavailable; in that state market requests are skipped before a
        // ticker can prove recovery.  Successful metadata discovery is
        // sufficient to reopen the polling path, while ticker failures still
        // trip the breaker again when the venue is genuinely unhealthy.
        for exchange in &exchanges {
            if exchange.enabled {
                self.record_exchange_success(&exchange.name).await;
            }
        }
        Ok(exchanges)
    }

    async fn configured_symbols(
        &self,
        exchange_name: Option<&str>,
        enrich_with_exchange_symbols: bool,
    ) -> Result<(Vec<String>, bool), String> {
        let body = self
            .get_optional_json("/api/get_config_currency", "configured currencies")
            .await?
            .unwrap_or(Value::Null);
        let mut symbols = Vec::new();
        if let Some(config) = body.as_object() {
            for data in config.values() {
                let enabled = data.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                if !enabled {
                    continue;
                }
                if let Some(pairs) = data
                    .get("pairs")
                    .or_else(|| data.get("crypto-pairs"))
                    .and_then(Value::as_array)
                {
                    symbols.extend(
                        pairs
                            .iter()
                            .filter_map(Value::as_str)
                            .filter_map(normalize_trading_symbol),
                    );
                }
            }
        }
        symbols.sort();
        symbols.dedup();

        // Enrich configured pairs with exchange-listed symbols to broaden
        // candidate discovery beyond the currently watched subset.
        let mut exchange_universe_available = false;
        if enrich_with_exchange_symbols && let Some(exchange_name) = exchange_name {
            let configured_quotes: HashSet<String> = symbols
                .iter()
                .filter_map(|symbol| symbol_quote_asset(symbol))
                .map(str::to_string)
                .collect();

            let mut discovered_symbols = match self.exchange_symbols(exchange_name).await {
                Ok(symbols) => {
                    exchange_universe_available = !symbols.is_empty();
                    symbols
                }
                Err(err) => {
                    debug!(
                        "trading: exchange symbol enrichment failed for {}: {}",
                        exchange_name, err
                    );
                    Vec::new()
                }
            };

            if !configured_quotes.is_empty() {
                discovered_symbols.retain(|symbol| {
                    symbol_quote_asset(symbol)
                        .is_some_and(|quote| configured_quotes.contains(quote))
                });
            }

            let mut seen_symbols: HashSet<String> = symbols
                .iter()
                .map(|symbol| symbol.to_ascii_uppercase())
                .collect();
            for symbol in discovered_symbols {
                if seen_symbols.insert(symbol.to_ascii_uppercase()) {
                    symbols.push(symbol);
                }
            }
        }

        // Fallback order is intentionally progressive:
        // 1) configured pairs
        // 2) exchange market universe
        // 3) generic currency list
        // 4) dashboard first symbol
        //
        // This keeps symbols useful across OctoBot editions where any one
        // endpoint can be disabled, empty, or unavailable.
        if symbols.is_empty() {
            symbols.extend(self.currency_list_symbols().await?);
        }
        if symbols.is_empty()
            && let Some(first) = self
                .get_optional_json("/dashboard/first_symbol", "first symbol")
                .await?
            && let Some(symbol) = first
                .get("symbol")
                .and_then(Value::as_str)
                .and_then(normalize_trading_symbol)
        {
            symbols.push(symbol);
        }
        Ok((symbols, exchange_universe_available))
    }

    async fn exchange_symbols(&self, exchange_name: &str) -> Result<Vec<String>, String> {
        let exchange_name = exchange_name.trim();
        if exchange_name.is_empty() {
            return Ok(Vec::new());
        }
        let path = format!("/api/get_all_symbols/{exchange_name}");
        let mut symbols = self
            .get_optional_json(&path, "exchange symbols")
            .await?
            .map(|body| parse_trading_symbol_candidates(&body))
            .unwrap_or_default();
        symbols.sort();
        symbols.dedup();
        Ok(symbols)
    }

    async fn currency_list_symbols(&self) -> Result<Vec<String>, String> {
        let mut symbols = self
            .get_optional_json("/api/currency_list", "currency list")
            .await?
            .map(|body| parse_trading_symbol_candidates(&body))
            .unwrap_or_default();
        symbols.sort();
        symbols.dedup();
        Ok(symbols)
    }

    /// Fetch market data with exchange-scoped retry/backoff and circuit state.
    async fn get_market_snapshot_with_resilience(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Result<MarketSnapshot, String> {
        if self.exchange_circuit_open(exchange).await {
            return Err(format!("exchange circuit breaker open for {exchange}"));
        }
        let mut last_error = String::new();
        for attempt in 0..MARKET_SNAPSHOT_RETRY_ATTEMPTS {
            match self.get_market_snapshot(exchange, symbol).await {
                Ok(snapshot) => {
                    self.record_exchange_success(exchange).await;
                    return Ok(snapshot);
                }
                Err(error) => {
                    last_error = error;
                    // A symbol with no usable dashboard or ticker data is a
                    // deterministic per-symbol condition, not an exchange
                    // outage.  The caller records the symbol cooldown, so
                    // retrying here only duplicates requests and can open an
                    // exchange breaker for a bad/unsupported symbol.
                    if is_market_snapshot_unavailable_error(&last_error) {
                        return Err(last_error);
                    }
                    self.record_exchange_failure(exchange, &last_error).await;
                    if attempt + 1 < MARKET_SNAPSHOT_RETRY_ATTEMPTS
                        && !self.exchange_circuit_open(exchange).await
                    {
                        let jitter_ms = ((current_unix_timestamp_f64() * 1_000.0) as u64) % 250;
                        let backoff_ms = 250_u64
                            .saturating_mul(1_u64 << attempt)
                            .saturating_add(jitter_ms);
                        sleep(Duration::from_millis(backoff_ms)).await;
                    }
                }
            }
        }
        Err(last_error)
    }

    /// Fetch market data (ticker) for a symbol on an exchange.
    pub async fn get_market_snapshot(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Result<MarketSnapshot, String> {
        let web_symbol = symbol.replace('/', "|");
        let legacy_path = format!("/api/market/ticker?exchange={exchange}&symbol={symbol}");
        // Candle history and executable ticker state are independent requests.
        // Fetching them concurrently avoids doubling per-symbol latency while
        // still enriching dashboard prices with bid/ask and derivatives data.
        let dashboard_future = async {
            let Some((exchange_id, time_frame)) =
                self.watched_symbol_context(exchange, symbol).await?
            else {
                return Ok::<Option<MarketSnapshot>, String>(None);
            };
            let graph_path = format!(
                "/dashboard/currency_price_graph_update/{exchange_id}/{web_symbol}/{time_frame}/live?display_orders=false"
            );
            let Some(graph) = self.get_optional_json(&graph_path, "price graph").await? else {
                return Ok(None);
            };
            if let Some(snapshot) = parse_graph_snapshot(exchange, symbol, &time_frame, &graph) {
                return Ok(Some(snapshot));
            }
            if let Some(error) = graph_error_message(&graph) {
                debug!(
                    "trading: dashboard graph had no usable data for {}/{}: {}",
                    exchange, symbol, error
                );
            }
            Ok(None)
        };
        let ticker_future = async {
            self.get_optional_json(&legacy_path, "ticker")
                .await
                .map(|body| body.map(|body| parse_ticker_snapshot(exchange, symbol, &body)))
        };
        let (dashboard_result, ticker_result) = tokio::join!(dashboard_future, ticker_future);
        match (dashboard_result, ticker_result) {
            (Ok(Some(dashboard)), Ok(Some(ticker))) => Ok(dashboard.enrich_with(ticker)),
            (Ok(Some(snapshot)), Ok(None) | Err(_)) | (Ok(None) | Err(_), Ok(Some(snapshot))) => {
                Ok(snapshot)
            }
            (Err(dashboard_error), Err(ticker_error)) => Err(format!(
                "OctoBot market snapshot unavailable for {exchange}/{symbol}: dashboard={dashboard_error}; ticker={ticker_error}"
            )),
            _ => Err(format!(
                "OctoBot market snapshot unavailable for {exchange}/{symbol}: no dashboard or ticker endpoint returned data"
            )),
        }
    }

    /// Fetch closed public venue candles, independently of watched-pair caches.
    ///
    /// This is used for one-time datalake bootstrap/backfill after a new
    /// container build or schema change.
    pub async fn get_market_snapshot_history(
        &self,
        exchange: &str,
        symbol: &str,
        time_frame: &str,
    ) -> Result<Vec<MarketSnapshot>, String> {
        let requested_frame = if time_frame.trim().is_empty() {
            "1h"
        } else {
            time_frame.trim()
        };
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("exchange", exchange)
            .append_pair("symbol", symbol)
            .append_pair("time_frame", requested_frame)
            .append_pair("limit", "500")
            .finish();
        // Only a missing route falls back to the old UI contract. A failing
        // native venue read must remain observable, rather than looking like a
        // successful bootstrap with no history.
        if let Some(history) = self
            .request_optional_json(
                &format!("/api/market/candles?{query}"),
                "venue candle history",
                // Bootstrap already bounds concurrency and retry timing. A
                // remembered 503 must not turn into "missing route" and a
                // misleading successful fallback on the next scheduled retry.
                false,
            )
            .await?
        {
            if history.get("exchange").and_then(Value::as_str) != Some(exchange)
                || history.get("symbol").and_then(Value::as_str) != Some(symbol)
                || history.get("time_frame").and_then(Value::as_str) != Some(requested_frame)
                || history.get("timestamp_unit").and_then(Value::as_str) != Some("seconds")
                || history.get("timestamp_semantics").and_then(Value::as_str) != Some("candle_open")
                || history.get("closed_only").and_then(Value::as_bool) != Some(true)
                || history.get("simulated").and_then(Value::as_bool) != Some(false)
            {
                return Err(format!(
                    "Invalid venue candle contract for {exchange}/{symbol}"
                ));
            }
            let snapshots =
                parse_graph_history_snapshots(exchange, symbol, requested_frame, &history);
            return if snapshots.is_empty() {
                Err(format!(
                    "No closed venue candles for {exchange}/{symbol}/{requested_frame}"
                ))
            } else {
                Ok(snapshots)
            };
        }
        let web_symbol = symbol.replace('/', "|");
        let Some((exchange_id, default_time_frame)) =
            self.watched_symbol_context(exchange, symbol).await?
        else {
            return Err(format!("No history venue identity for {exchange}/{symbol}"));
        };
        let resolved_time_frame = if time_frame.trim().is_empty() {
            default_time_frame
        } else {
            time_frame.trim().to_string()
        };
        let graph_path = format!(
            "/dashboard/currency_price_graph_update/{exchange_id}/{web_symbol}/{resolved_time_frame}/history?display_orders=false"
        );
        let Some(graph) = self
            .get_optional_json(&graph_path, "price graph history")
            .await?
        else {
            return Err(format!(
                "No dashboard candle history for {exchange}/{symbol}"
            ));
        };
        let snapshots =
            parse_graph_history_snapshots(exchange, symbol, &resolved_time_frame, &graph);
        if snapshots.is_empty() {
            return Err(format!(
                "No closed dashboard candles for {exchange}/{symbol}/{resolved_time_frame}"
            ));
        }
        Ok(snapshots)
    }

    async fn watched_symbol_context(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Result<Option<(String, String)>, String> {
        let exchange_id_hint = self.exchange_id_for_exchange_name(exchange).await?;
        if let Some(exchange_id) = exchange_id_hint {
            return Ok(Some((exchange_id, "1h".to_string())));
        }
        let web_symbol = symbol.replace('/', "|");
        let watched_path = format!("/dashboard/watched_symbol/{web_symbol}");
        let mut watched_exchange_id = None;
        let mut time_frame = "1h".to_string();

        if let Some(watched) = self
            .get_optional_json(&watched_path, "watched symbol")
            .await?
        {
            watched_exchange_id = watched
                .get("exchange_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string);
            time_frame = watched
                .get("time_frame")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .unwrap_or("1h")
                .to_string();
        }

        let Some(exchange_id) = watched_exchange_id else {
            return Ok(None);
        };
        Ok(Some((exchange_id, time_frame)))
    }

    async fn exchange_id_for_exchange_name(
        &self,
        exchange_name: &str,
    ) -> Result<Option<String>, String> {
        let Some(exchange_name_key) = normalize_exchange_name(exchange_name) else {
            return Ok(None);
        };

        if let Some(exchange_id) = self
            .exchange_id_by_name
            .lock()
            .await
            .get(&exchange_name_key)
            .cloned()
        {
            return Ok(Some(exchange_id));
        }

        let _ = self.get_exchange_info().await?;
        Ok(self
            .exchange_id_by_name
            .lock()
            .await
            .get(&exchange_name_key)
            .cloned())
    }

    pub async fn get_recent_logs(&self, limit: usize) -> Result<Vec<OctobotLogEntry>, String> {
        let limit = limit.clamp(1, 1000);
        let candidate_paths = [
            format!("/logs?format=json&limit={limit}"),
            "/logs".to_string(),
            format!("/api/logs?limit={limit}"),
        ];
        let mut last_error = None;
        for path in candidate_paths {
            match self.get_optional_text(&path, "logs").await {
                Ok(Some(text)) => {
                    let logs = parse_octobot_logs(&text, limit);
                    if !logs.is_empty() {
                        self.observe_log_entries(&logs).await;
                        return Ok(logs);
                    }
                }
                Ok(None) => {}
                Err(err) => last_error = Some(err),
            }
        }
        if let Some(err) = last_error {
            Err(err)
        } else {
            Ok(Vec::new())
        }
    }

    pub async fn observe_log_entries(&self, logs: &[OctobotLogEntry]) {
        for entry in logs {
            {
                let mut schema = self.api_schema.lock().await;
                schema.observe_log_entry(&entry.level, &entry.source, &entry.message);
            }
            adaptive_schema::observe_log_entry(
                OCTOBOT_API,
                &entry.level,
                &entry.source,
                &entry.message,
            )
            .await;
        }
    }
}

#[derive(Clone, Debug, Default)]
struct OrderPlacementBaseline {
    captured_at: f64,
    open_order_ids: HashSet<String>,
    open_orders_captured: bool,
    trade_ids: HashSet<String>,
    latest_trade_ts: Option<f64>,
    trades_captured: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OctobotOrderSubmissionMode {
    DirectCreateOrder,
    DirectCreateOrders,
    DirectOrdersActionBody,
    DirectOrdersCanonicalBody,
    UserCommandTrading,
    UserCommandGailTrading,
    UserCommandTradingBridge,
}

#[derive(Debug)]
enum OrderSubmissionAttempt {
    /// The endpoint positively acknowledged the order, either directly in the
    /// response body or by producing an observable order/trade side-effect.
    Accepted {
        result: OctobotOrderResult,
        direct_acknowledgement: bool,
    },

    /// The endpoint clearly rejected the order, usually via non-2xx HTTP.
    Rejected,

    /// The endpoint rejected a sell request (HTTP 4xx) with a portfolio
    /// precision/availability error. This is safe to retry with a smaller
    /// amount.
    RejectedPortfolioNegative { retry_amount_usd: Option<f64> },

    /// The endpoint rejected the order because quantity adaptation collapsed
    /// to a non-positive value. Retrying equivalent endpoints is unnecessary.
    RejectedNonPositiveQuantity,

    /// OctoBot refused the order as below the venue's minimal order size
    /// (HTTP 4xx, `reason: "below_exchange_minimum"`). Nothing was created.
    RejectedBelowVenueMinimum(VenueMinimumRejection),

    /// The endpoint returned an unacknowledged HTTP success or an uncertain
    /// server error. No safe acknowledgement was observed.
    ///
    /// This is intentionally treated as unsafe to continue, because retrying
    /// another mutating endpoint could create a duplicate order.
    AmbiguousAccepted,
}

fn default_order_submission_mode_candidates() -> Vec<OctobotOrderSubmissionMode> {
    vec![
        // Prefer native trading endpoints first: they synchronously return
        // explicit success/failure payloads for order creation.
        OctobotOrderSubmissionMode::DirectCreateOrder,
        OctobotOrderSubmissionMode::DirectCreateOrders,
        OctobotOrderSubmissionMode::DirectOrdersActionBody,
        OctobotOrderSubmissionMode::DirectOrdersCanonicalBody,
        // `/api/user_command` is asynchronous and often returns only an echo
        // payload with HTTP 200, so treat it as a fallback path.
        OctobotOrderSubmissionMode::UserCommandTrading,
        OctobotOrderSubmissionMode::UserCommandGailTrading,
        OctobotOrderSubmissionMode::UserCommandTradingBridge,
    ]
}

fn ordered_submission_modes(
    preferred: Option<OctobotOrderSubmissionMode>,
) -> Vec<OctobotOrderSubmissionMode> {
    let mut modes = Vec::new();

    if let Some(mode) = preferred {
        modes.push(mode);
    }

    for mode in default_order_submission_mode_candidates() {
        if Some(mode) != preferred {
            modes.push(mode);
        }
    }

    modes
}

fn build_order_submission(
    mode: OctobotOrderSubmissionMode,
    exchange: &str,
    symbol: &str,
    side: &str,
    rounded_amount_usd: f64,
    canonical_order: &Value,
) -> (&'static str, Value, &'static str) {
    match mode {
        OctobotOrderSubmissionMode::DirectCreateOrder => (
            "/api/orders?action=create_order",
            canonical_order.clone(),
            "create order",
        ),

        OctobotOrderSubmissionMode::DirectCreateOrders => (
            "/api/orders?action=create_orders",
            json!([canonical_order.clone()]),
            "create orders",
        ),

        OctobotOrderSubmissionMode::DirectOrdersActionBody => (
            "/api/orders",
            json!({
                "action": "create_order",
                "exchange": exchange,
                "symbol": symbol,
                "side": side,
                "type": "market",
                "amount": rounded_amount_usd,
                "amount_usd": rounded_amount_usd,
            }),
            "create order",
        ),

        OctobotOrderSubmissionMode::DirectOrdersCanonicalBody => {
            ("/api/orders", canonical_order.clone(), "create order")
        }

        OctobotOrderSubmissionMode::UserCommandTrading => (
            "/api/user_command",
            json!({
                "subject": "trading",
                "action": "create_order",
                "data": canonical_order,
            }),
            "user command order",
        ),

        OctobotOrderSubmissionMode::UserCommandGailTrading => (
            "/api/user_command",
            json!({
                "subject": "gail_trading",
                "action": "create_order",
                "data": {
                    "exchange": exchange,
                    "symbol": symbol,
                    "side": side,
                    "amount_usd": rounded_amount_usd,
                    "type": "market",
                },
            }),
            "user command order",
        ),

        OctobotOrderSubmissionMode::UserCommandTradingBridge => (
            "/api/user_command",
            json!({
                "subject": "trading_bridge",
                "action": "create_order",
                "data": {
                    "exchange": exchange,
                    "symbol": symbol,
                    "side": side,
                    "amount": rounded_amount_usd,
                    "order_type": "market",
                },
            }),
            "user command order",
        ),
    }
}

fn normalize_order_side(raw: &str) -> Option<&'static str> {
    let lowered = raw.to_ascii_lowercase();
    if lowered.contains("buy") {
        Some("buy")
    } else if lowered.contains("sell") {
        Some("sell")
    } else {
        None
    }
}

fn side_matches(candidate: &str, expected: &str) -> bool {
    normalize_order_side(candidate) == normalize_order_side(expected)
}

fn is_new_open_order(
    order: &OctobotOrder,
    baseline: &OrderPlacementBaseline,
    request_started_at: f64,
) -> bool {
    if baseline.open_orders_captured {
        return !baseline.open_order_ids.contains(&order.id);
    }
    order
        .timestamp
        .is_some_and(|ts| ts + 1.0 >= baseline.captured_at || ts + 1.0 >= request_started_at)
}

fn is_new_trade(
    trade: &OctobotTrade,
    baseline: &OrderPlacementBaseline,
    request_started_at: f64,
) -> bool {
    if let Some(id) = trade.id.as_deref().filter(|value| !value.trim().is_empty()) {
        if baseline.trades_captured {
            return !baseline.trade_ids.contains(id);
        }
        return true;
    }

    if baseline.trades_captured {
        return match (trade.timestamp, baseline.latest_trade_ts) {
            (Some(ts), Some(last_ts)) => ts > last_ts + 0.001,
            (Some(_), None) => true,
            _ => false,
        };
    }

    trade
        .timestamp
        .is_some_and(|ts| ts + 1.0 >= baseline.captured_at || ts + 1.0 >= request_started_at)
}

fn summarize_order_attempt_body(body: &Value) -> String {
    match body {
        Value::Null => "empty-body".to_string(),
        Value::String(text) => {
            let compact = text.replace('\n', " ").trim().to_string();
            if compact.is_empty() {
                "empty-string".to_string()
            } else {
                format!("message={}", compact.chars().take(120).collect::<String>())
            }
        }
        Value::Object(object) => {
            if let Some(message) = extract_attempt_message(body) {
                let compact = message.replace('\n', " ").trim().to_string();
                if !compact.is_empty() {
                    return format!("message={}", compact.chars().take(120).collect::<String>());
                }
            }
            if object.is_empty() {
                "empty-object".to_string()
            } else {
                let keys = object.keys().take(6).cloned().collect::<Vec<_>>().join(",");
                format!("keys={keys}")
            }
        }
        Value::Array(array) => format!("array(len={})", array.len()),
        _ => format!("{}-body", body.as_str().unwrap_or("scalar")),
    }
}

fn extract_attempt_message(body: &Value) -> Option<String> {
    match body {
        Value::String(text) => Some(text.clone()),
        Value::Object(object) => {
            for key in ["message", "error", "detail", "details", "reason"] {
                if let Some(value) = object.get(key)
                    && let Some(message) = extract_attempt_message(value)
                    && !message.trim().is_empty()
                {
                    return Some(message);
                }
            }
            None
        }
        Value::Array(items) => items.iter().find_map(extract_attempt_message),
        _ => None,
    }
}

fn body_has_portfolio_negative_rejection(body: &Value) -> bool {
    extract_attempt_message(body).is_some_and(|message| {
        let lowered = message.to_ascii_lowercase();
        lowered.contains("portfolionegativevalueerror")
            || (lowered.contains("trying to update") && lowered.contains("quantity was"))
    })
}

fn reply_string(body: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        let value = body.get(*key)?;
        let text = match value {
            Value::String(text) => text.trim().to_string(),
            Value::Number(number) => number.to_string(),
            _ => return None,
        };
        (!text.is_empty()).then_some(text)
    })
}

fn reply_number(body: &Value, key: &str) -> Option<f64> {
    let value = body.get(key)?;
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse::<f64>().ok())
        .filter(|number| number.is_finite())
}

/// The JSON body of a limit order (overlay patch 0012 reads `quantity`,
/// `price` and `type`; 0055 adds `post_only`).
fn limit_order_body(request: &LimitOrderRequest) -> Result<Value, LimitOrderError> {
    let side = normalize_order_side(&request.side)
        .ok_or_else(|| LimitOrderError::Refused(format!("unsupported side {:?}", request.side)))?;
    let valid_symbol = request.symbol.split_once('/').is_some_and(|(base, quote)| {
        !base.is_empty()
            && !quote.is_empty()
            && base.chars().all(|ch| ch.is_ascii_alphanumeric())
            && quote.chars().all(|ch| ch.is_ascii_alphanumeric())
    });
    if !valid_symbol || request.exchange.trim().is_empty() {
        return Err(LimitOrderError::Refused(format!(
            "invalid market {}:{}",
            request.exchange, request.symbol
        )));
    }
    if !(request.quantity.is_finite() && request.quantity > 0.0)
        || !(request.price.is_finite() && request.price > 0.0)
    {
        return Err(LimitOrderError::Refused(format!(
            "invalid quantity {} or price {}",
            request.quantity, request.price
        )));
    }
    Ok(json!({
        "exchange": request.exchange.trim(),
        "symbol": request.symbol,
        "side": side,
        "type": "limit",
        "order_type": "limit",
        "quantity": request.quantity,
        "price": request.price,
        "post_only": request.post_only,
    }))
}

fn parse_limit_order_reply(
    status: StatusCode,
    body: &Value,
) -> Result<PlacedLimitOrder, LimitOrderError> {
    if status == StatusCode::ACCEPTED {
        // Overlay patch 0052: the venue accepted it, OctoBot has not
        // confirmed it; `id` is the exchange's id.
        let id = reply_string(body, &["exchange_order_id", "id", "order_id"]).ok_or_else(|| {
            LimitOrderError::Uncertain("order accepted without an id".to_string())
        })?;
        return Ok(PlacedLimitOrder {
            order_id: id.clone(),
            exchange_order_id: Some(id),
            status: "accepted_unconfirmed".to_string(),
        });
    }
    if status.is_success() {
        let order_id = reply_string(body, &["order_id", "id"]).ok_or_else(|| {
            LimitOrderError::Uncertain("order acknowledged without an id".to_string())
        })?;
        return Ok(PlacedLimitOrder {
            order_id,
            exchange_order_id: reply_string(body, &["exchange_order_id"]),
            status: "submitted".to_string(),
        });
    }
    let message =
        extract_attempt_message(body).unwrap_or_else(|| summarize_order_attempt_body(body));
    if status.is_client_error() {
        if let Some(rejection) = venue_minimum_rejection_from_body(body) {
            return Err(LimitOrderError::BelowVenueMinimum(rejection));
        }
        return Err(LimitOrderError::Refused(format!(
            "HTTP {} {message}",
            status.as_u16()
        )));
    }
    Err(LimitOrderError::Uncertain(format!(
        "HTTP {} {message}",
        status.as_u16()
    )))
}

fn parse_order_status_reply(
    status: StatusCode,
    body: &Value,
) -> Result<Option<OrderStatusReport>, String> {
    if status == StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(format!(
            "OctoBot get order failed: HTTP {} {}",
            status.as_u16(),
            summarize_order_attempt_body(body)
        ));
    }
    let id = reply_string(body, &["id", "order_id"])
        .ok_or_else(|| "OctoBot get order reply has no id (route unsupported?)".to_string())?;
    let lifecycle = body
        .get("status")
        .and_then(Value::as_str)
        .map(OrderLifecycle::parse)
        .ok_or_else(|| "OctoBot get order reply has no status".to_string())?;
    Ok(Some(OrderStatusReport {
        id,
        exchange_order_id: reply_string(body, &["exchange_order_id"]),
        symbol: reply_string(body, &["symbol"]).unwrap_or_default(),
        side: reply_string(body, &["side"]).unwrap_or_default(),
        order_type: reply_string(body, &["type"]).unwrap_or_default(),
        status: lifecycle,
        price: reply_number(body, "price"),
        amount: reply_number(body, "amount"),
        filled: reply_number(body, "filled").unwrap_or(0.0).max(0.0),
        remaining: reply_number(body, "remaining"),
        average: reply_number(body, "average").filter(|value| *value > 0.0),
        cost: reply_number(body, "cost"),
        timestamp: reply_number(body, "timestamp"),
    }))
}

fn parse_cancel_reply(status: StatusCode, body: &Value) -> Result<CancelOutcome, String> {
    let order_status = body
        .get("order_status")
        .and_then(Value::as_str)
        .map(OrderLifecycle::parse)
        .unwrap_or(OrderLifecycle::Unknown);
    match status {
        StatusCode::OK => Ok(CancelOutcome::Cancelled),
        StatusCode::ACCEPTED => Ok(CancelOutcome::Pending),
        StatusCode::NOT_FOUND => Ok(CancelOutcome::NothingToCancel { order_status }),
        other => Err(format!(
            "OctoBot cancel order failed: HTTP {} {}",
            other.as_u16(),
            summarize_order_attempt_body(body)
        )),
    }
}

/// OctoBot's machine-readable refusal of an order below the venue's minimal
/// order size, from the JSON body of an HTTP 4xx. Free text never counts.
fn venue_minimum_rejection_from_body(body: &Value) -> Option<VenueMinimumRejection> {
    let object = body.as_object()?;
    if object.get("reason").and_then(Value::as_str)
        != Some(OCTOBOT_REJECTION_BELOW_EXCHANGE_MINIMUM)
    {
        return None;
    }
    let number = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && *value >= 0.0)
    };
    Some(VenueMinimumRejection {
        min_cost: number("min_cost").filter(|value| *value > 0.0),
        min_amount: number("min_amount").filter(|value| *value > 0.0),
        order_quantity: number("order_quantity"),
        order_cost: number("order_cost"),
        checked_by: object
            .get("checked_by")
            .and_then(Value::as_str)
            .map(str::to_string),
        message: extract_attempt_message(body).unwrap_or_default(),
    })
}

fn body_has_non_positive_quantity_rejection(body: &Value) -> bool {
    extract_attempt_message(body).is_some_and(|message| {
        let lowered = message.to_ascii_lowercase();
        lowered.contains("order quantity became non-positive after market adaptation")
            || (lowered.contains("quantity became non-positive")
                && lowered.contains("market adaptation"))
    })
}

fn retry_amount_from_portfolio_negative_rejection(
    body: &Value,
    current_amount_usd: f64,
) -> Option<f64> {
    extract_attempt_message(body)
        .and_then(|message| {
            retry_amount_from_portfolio_negative_message(message.as_str(), current_amount_usd)
        })
        .or_else(|| reduced_sell_retry_amount(current_amount_usd))
}

fn retry_amount_from_portfolio_negative_message(
    message: &str,
    current_amount_usd: f64,
) -> Option<f64> {
    static PORTFOLIO_NEGATIVE_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)trying to update\s+\S+\s+with\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+but quantity was\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        )
        .expect("valid portfolio negative regex")
    });

    let captures = PORTFOLIO_NEGATIVE_RE.captures(message)?;
    let attempted_quantity = captures.get(1)?.as_str().parse::<f64>().ok()?.abs();
    let available_quantity = captures.get(2)?.as_str().parse::<f64>().ok()?.abs();

    if !attempted_quantity.is_finite()
        || !available_quantity.is_finite()
        || attempted_quantity <= 0.0
        || available_quantity <= 0.0
    {
        return None;
    }

    if available_quantity + f64::EPSILON >= attempted_quantity {
        return None;
    }

    let scaled_amount =
        floor_usd_to_cents(current_amount_usd * (available_quantity / attempted_quantity) * 0.995);
    if scaled_amount >= 0.01 && scaled_amount + f64::EPSILON < current_amount_usd {
        Some(scaled_amount)
    } else {
        None
    }
}

fn floor_usd_to_cents(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    ((value.max(0.0)) * 100.0).floor() / 100.0
}

fn reduced_sell_retry_amount(current_amount_usd: f64) -> Option<f64> {
    if !current_amount_usd.is_finite() || current_amount_usd <= 0.01 {
        return None;
    }

    let reduced = ((current_amount_usd * 0.95) * 100.0).round() / 100.0;
    if reduced >= 0.01 && reduced + f64::EPSILON < current_amount_usd {
        Some(reduced)
    } else {
        None
    }
}

fn parse_order_result_body(
    body: &Value,
    default_exchange: &str,
    default_symbol: &str,
    default_side: &str,
    default_amount: f64,
    source_hint: &str,
) -> Option<OctobotOrderResult> {
    match body {
        Value::Array(items) => items.iter().find_map(|entry| {
            parse_order_result_body(
                entry,
                default_exchange,
                default_symbol,
                default_side,
                default_amount,
                source_hint,
            )
        }),
        Value::Object(object) => parse_order_result_object(
            object,
            default_exchange,
            default_symbol,
            default_side,
            default_amount,
            source_hint,
        ),
        _ => None,
    }
}

fn parse_order_result_object(
    object: &serde_json::Map<String, Value>,
    default_exchange: &str,
    default_symbol: &str,
    default_side: &str,
    default_amount: f64,
    source_hint: &str,
) -> Option<OctobotOrderResult> {
    for nested_key in [
        "order",
        "result",
        "data",
        "created_order",
        "created_orders",
        "payload",
    ] {
        if let Some(nested) = object.get(nested_key)
            && let Some(result) = parse_order_result_body(
                nested,
                default_exchange,
                default_symbol,
                default_side,
                default_amount,
                source_hint,
            )
        {
            return Some(result);
        }
    }

    if let Some(entries) = object.get("orders").and_then(Value::as_array)
        && let Some(result) = entries.iter().find_map(|entry| {
            parse_order_result_body(
                entry,
                default_exchange,
                default_symbol,
                default_side,
                default_amount,
                source_hint,
            )
        })
    {
        return Some(result);
    }

    let order_id = order_result_string_field(object, &["order_id", "id", "exchange_order_id"])?;
    let symbol = order_result_string_field(object, &["symbol", "pair", "market"])
        .map(|value| value.replace('|', "/"))
        .unwrap_or_else(|| default_symbol.to_string());
    let side = order_result_string_field(object, &["side", "order_side", "type"])
        .and_then(|value| normalize_order_side(&value).map(str::to_string))
        .unwrap_or_else(|| default_side.to_string());
    let amount = order_result_numeric_field(
        object,
        &["amount", "quantity", "size", "cost", "amount_usd"],
    )
    .unwrap_or(default_amount)
    .max(0.0);
    let price = order_result_numeric_field(
        object,
        &["price", "avg_price", "average_price", "filled_price"],
    );
    let status = order_result_string_field(object, &["status", "state", "result"])
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| format!("submitted via {}", source_hint));

    Some(OctobotOrderResult {
        order_id,
        symbol,
        side,
        amount,
        price,
        status,
        acknowledged: true,
    })
}

fn order_result_string_field(
    object: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<String> {
    keys.iter().find_map(|key| {
        object.get(*key).and_then(|value| {
            value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        })
    })
}

fn order_result_numeric_field(
    object: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<f64> {
    keys.iter().find_map(|key| {
        object.get(*key).and_then(|value| {
            value.as_f64().or_else(|| {
                value
                    .as_str()
                    .and_then(|text| text.trim().parse::<f64>().ok())
            })
        })
    })
}

fn parse_exchange_info_entries(body: &Value) -> Vec<ExchangeInfoEntry> {
    let mut entries = Vec::new();

    if let Some(array) = body
        .as_array()
        .or_else(|| body.get("exchanges").and_then(Value::as_array))
        .or_else(|| unwrap_octobot_data(body).as_array())
    {
        for entry in array {
            if let Some(parsed) = parse_exchange_info_entry(entry, None) {
                entries.push(parsed);
            }
        }
        return entries;
    }

    if let Some(object) = body
        .as_object()
        .or_else(|| unwrap_octobot_data(body).as_object())
    {
        for (fallback_name, entry) in object {
            if let Some(parsed) = parse_exchange_info_entry(entry, Some(fallback_name)) {
                entries.push(parsed);
            }
        }
    }

    entries
}

fn parse_exchange_info_entry(
    value: &Value,
    fallback_name: Option<&str>,
) -> Option<ExchangeInfoEntry> {
    let name = value
        .get("name")
        .or_else(|| value.get("exchange_name"))
        .and_then(Value::as_str)
        .or(fallback_name)
        .map(str::trim)
        .filter(|value| !value.is_empty())?
        .to_string();
    let enabled = value
        .get("enabled")
        .or_else(|| value.get("is_enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut symbols = value
        .get("symbols")
        .or_else(|| value.get("markets"))
        .map(parse_trading_symbol_candidates)
        .unwrap_or_default();
    if symbols.is_empty() {
        symbols = parse_trading_symbol_candidates(value);
    }
    symbols.sort();
    symbols.dedup();

    let exchange_id = value
        .get("exchange_id")
        .or_else(|| value.get("exchangeId"))
        .or_else(|| value.get("uuid"))
        .or_else(|| value.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);

    Some(ExchangeInfoEntry {
        name,
        enabled,
        symbols,
        exchange_id,
    })
}

fn normalize_trading_symbol(raw: &str) -> Option<String> {
    let candidate = raw.trim().replace('|', "/");
    if candidate.is_empty() || !is_supported_spot_symbol(&candidate) {
        return None;
    }
    Some(candidate)
}

fn parse_trading_symbol_candidates(body: &Value) -> Vec<String> {
    let mut symbols = Vec::new();
    collect_trading_symbol_candidates(body, &mut symbols);
    symbols.sort();
    symbols.dedup();
    symbols
}

fn collect_trading_symbol_candidates(value: &Value, symbols: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if let Some(symbol) = normalize_trading_symbol(text) {
                symbols.push(symbol);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_trading_symbol_candidates(item, symbols);
            }
        }
        Value::Object(object) => {
            for key in ["symbol", "symbols", "pair", "pairs", "market", "markets"] {
                if let Some(candidate) = object.get(key) {
                    collect_trading_symbol_candidates(candidate, symbols);
                }
            }
        }
        _ => {}
    }
}

fn unwrap_octobot_data(body: &Value) -> &Value {
    body.get("data").unwrap_or(body)
}

fn parse_ticker_snapshot(exchange: &str, symbol: &str, body: &Value) -> MarketSnapshot {
    let now = current_unix_timestamp_f64();
    let payload = unwrap_octobot_data(body);
    let listing_timestamp = first_numeric(
        payload,
        &[
            "listing_timestamp",
            "listed_at",
            "onboardDate",
            "launch_time",
        ],
    )
    .map(normalise_unix_timestamp);
    let source_timestamp =
        first_numeric(payload, &["timestamp", "time", "ts"]).map(normalise_unix_timestamp);
    MarketSnapshot {
        exchange: exchange.to_string(),
        symbol: symbol.to_string(),
        price: first_numeric(payload, &["last", "close", "price"]).unwrap_or(0.0),
        price_change_pct_1h: first_numeric(payload, &["change_1h", "percentage_1h"]),
        price_change_pct_24h: first_numeric(payload, &["change_24h", "percentage"]),
        volume_24h: first_numeric(payload, &["baseVolume", "volume"]),
        volume_change_pct: first_numeric(payload, &["volume_change_pct"]),
        high_24h: first_numeric(payload, &["high", "high_24h"]),
        low_24h: first_numeric(payload, &["low", "low_24h"]),
        fetched_at: now,
        microstructure: MarketMicrostructure {
            best_bid: first_numeric(payload, &["bid", "best_bid", "bidPrice"]),
            best_ask: first_numeric(payload, &["ask", "best_ask", "askPrice"]),
            bid_depth_usd: first_numeric(
                payload,
                &["bid_depth_usd", "bidDepthUsd", "bid_notional"],
            ),
            ask_depth_usd: first_numeric(
                payload,
                &["ask_depth_usd", "askDepthUsd", "ask_notional"],
            ),
            order_flow_imbalance: first_numeric(
                payload,
                &["order_flow_imbalance", "orderFlowImbalance", "ofi"],
            )
            .map(|value| value.clamp(-1.0, 1.0)),
            trade_flow_imbalance: first_numeric(
                payload,
                &["trade_flow_imbalance", "tradeFlowImbalance", "tfi"],
            )
            .map(|value| value.clamp(-1.0, 1.0)),
            funding_rate: first_numeric(payload, &["funding_rate", "fundingRate"]),
            open_interest: first_numeric(payload, &["open_interest", "openInterest"]),
            futures_basis_bps: first_numeric(
                payload,
                &["futures_basis_bps", "basis_bps", "basisBps"],
            ),
            listing_age_days: first_numeric(payload, &["listing_age_days", "listingAgeDays"])
                .or_else(|| listing_timestamp.map(|listed| ((now - listed) / 86_400.0).max(0.0))),
            quote_volume_24h: first_numeric(
                payload,
                &[
                    "quoteVolume",
                    "quote_volume",
                    "quote_volume_24h",
                    "turnover",
                ],
            ),
            source_latency_ms: source_timestamp
                .map(|timestamp| (now - timestamp).max(0.0) * 1_000.0),
            ..MarketMicrostructure::default()
        },
    }
}

const TRAILING_DAY_SECONDS: f64 = 86_400.0;

/// OHLCV fields of one candle that a trailing-day aggregate needs.
#[derive(Clone, Copy, Debug)]
struct DayCandle {
    close: f64,
    high: Option<f64>,
    low: Option<f64>,
    volume: Option<f64>,
}

/// The `*_24h` fields of a snapshot, aggregated over one trailing day.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TrailingDayStats {
    price_change_pct: Option<f64>,
    /// Base-asset units.
    volume: Option<f64>,
    /// Quote-currency units: each candle's base volume at its own close.
    quote_volume: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
}

impl TrailingDayStats {
    /// `reference_close` is the last close at or before the start of the day
    /// and `window` holds every candle inside the day, newest last.
    ///
    /// Without a reference the series does not span a full day. Nothing is
    /// reported then, because a shorter window labelled "24h" understates
    /// volume and range. Volume, high and low also need every candle in the
    /// window to carry that field, so a gap is not mistaken for a quiet hour.
    fn from_window(reference_close: Option<f64>, window: &[DayCandle]) -> Self {
        let reference_close = reference_close.filter(|close| close.is_finite() && *close > 0.0);
        let (Some(reference_close), Some(latest)) = (reference_close, window.last()) else {
            return Self::default();
        };
        let extreme = |field: fn(&DayCandle) -> Option<f64>, pick: fn(f64, f64) -> f64| {
            window
                .iter()
                .map(field)
                .collect::<Option<Vec<_>>>()
                .and_then(|values| values.into_iter().reduce(pick))
        };
        Self {
            price_change_pct: Some((latest.close - reference_close) / reference_close * 100.0),
            volume: window.iter().map(|candle| candle.volume).sum(),
            quote_volume: window
                .iter()
                .map(|candle| candle.volume.map(|volume| volume * candle.close))
                .sum(),
            high: extreme(|candle| candle.high, f64::max),
            low: extreme(|candle| candle.low, f64::min),
        }
    }
}

fn candle_number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite())
}

fn candle_open_time(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .map(normalise_unix_timestamp)
        .or_else(|| value.as_str().and_then(parse_dashboard_time_to_ts))
        .filter(|value| value.is_finite() && *value > 0.0)
}

/// Build a live snapshot from OctoBot's dashboard price graph.
///
/// The live graph returns every candle OctoBot holds for the watched pair,
/// often weeks of 1h candles, so the `*_24h` fields use only the trailing
/// day. The change is measured from the close 24h before the newest candle.
/// Volume, high and low cover the candles inside that day. The day is
/// measured back from the newest candle, not the wall clock, because the
/// dashboard renders candle times in OctoBot's local timezone. A graph with
/// no `time` column falls back to the watched time frame's candle spacing.
fn parse_graph_snapshot(
    exchange: &str,
    symbol: &str,
    time_frame: &str,
    body: &Value,
) -> Option<MarketSnapshot> {
    let candles = body.get("candles").unwrap_or(&Value::Null);
    let closes = candles.get("close").and_then(Value::as_array)?;
    // Columns are row-aligned. A column of a different length cannot be
    // matched to its closes, so it is ignored rather than guessed.
    let column = |key: &str| {
        candles
            .get(key)
            .and_then(Value::as_array)
            .filter(|values| values.len() == closes.len())
    };
    let times = column("time");
    let highs = column("high");
    let lows = column("low");
    let volumes = column("volume").or_else(|| column("vol"));
    let rows = closes
        .iter()
        .enumerate()
        .filter_map(|(index, close)| {
            let field = |values: Option<&Vec<Value>>| {
                values.and_then(|values| candle_number(&values[index]))
            };
            Some((
                times.and_then(|values| candle_open_time(&values[index])),
                DayCandle {
                    close: candle_number(close)?,
                    high: field(highs),
                    low: field(lows),
                    volume: field(volumes),
                },
            ))
        })
        .collect::<Vec<_>>();
    let price = rows.last()?.1.close;
    let stats = if times.is_some() {
        trailing_day_stats_by_time(&rows)
    } else {
        trailing_day_stats_by_frame(&rows, time_frame)
    };
    Some(MarketSnapshot {
        exchange: exchange.to_string(),
        symbol: symbol.to_string(),
        price,
        price_change_pct_1h: None,
        price_change_pct_24h: stats.price_change_pct,
        volume_24h: stats.volume,
        volume_change_pct: None,
        high_24h: stats.high,
        low_24h: stats.low,
        fetched_at: current_unix_timestamp_f64(),
        microstructure: MarketMicrostructure {
            quote_volume_24h: stats.quote_volume,
            ..MarketMicrostructure::default()
        },
    })
}

fn trailing_day_stats_by_time(rows: &[(Option<f64>, DayCandle)]) -> TrailingDayStats {
    let Some(latest_open) = rows.last().and_then(|(opened_at, _)| *opened_at) else {
        return TrailingDayStats::default();
    };
    let timed = rows
        .iter()
        .filter_map(|(opened_at, candle)| opened_at.map(|opened_at| (opened_at, *candle)))
        .collect::<Vec<_>>();
    if timed.windows(2).any(|pair| pair[1].0 <= pair[0].0) {
        return TrailingDayStats::default();
    }
    let day_start = latest_open - TRAILING_DAY_SECONDS;
    let first_in_day = timed.partition_point(|(opened_at, _)| *opened_at <= day_start);
    let reference_close = first_in_day
        .checked_sub(1)
        .map(|index| timed[index].1.close);
    let window = timed[first_in_day..]
        .iter()
        .map(|(_, candle)| *candle)
        .collect::<Vec<_>>();
    TrailingDayStats::from_window(reference_close, &window)
}

fn trailing_day_stats_by_frame(
    rows: &[(Option<f64>, DayCandle)],
    time_frame: &str,
) -> TrailingDayStats {
    let step = time_frame_to_seconds(time_frame);
    if step == 0 || step as f64 > TRAILING_DAY_SECONDS {
        return TrailingDayStats::default();
    }
    let candles_per_day = (TRAILING_DAY_SECONDS as u64).div_ceil(step) as usize;
    if rows.len() <= candles_per_day {
        return TrailingDayStats::default();
    }
    let first_in_day = rows.len() - candles_per_day;
    let window = rows[first_in_day..]
        .iter()
        .map(|(_, candle)| *candle)
        .collect::<Vec<_>>();
    TrailingDayStats::from_window(Some(rows[first_in_day - 1].1.close), &window)
}

fn parse_graph_history_snapshots(
    exchange: &str,
    symbol: &str,
    time_frame: &str,
    body: &Value,
) -> Vec<MarketSnapshot> {
    let candles = body.get("candles").unwrap_or(&Value::Null);
    if body.get("simulated").and_then(Value::as_bool) == Some(true) {
        return Vec::new();
    }
    let Some(closes) = candles.get("close").and_then(Value::as_array) else {
        return Vec::new();
    };
    let Some(times) = candles.get("time").and_then(Value::as_array) else {
        return Vec::new();
    };
    // Preserve row indices: filter_map on each individual array silently joins
    // one candle's close to a different candle's timestamp after a bad value.
    let highs = candles.get("high").and_then(Value::as_array);
    let lows = candles.get("low").and_then(Value::as_array);
    let volumes = candles
        .get("volume")
        .or_else(|| candles.get("vol"))
        .and_then(Value::as_array);
    if times.len() != closes.len()
        || [highs, lows, volumes]
            .iter()
            .flatten()
            .any(|values| values.len() != closes.len())
    {
        return Vec::new();
    }
    let step = time_frame_to_seconds(time_frame) as f64;
    if step <= 0.0 || matches!(time_frame, "1M" | "1y") {
        return Vec::new();
    }
    let now = current_unix_timestamp_f64();
    let number = |value: &Value| {
        value
            .as_f64()
            .or_else(|| value.as_str()?.parse::<f64>().ok())
            .filter(|value| value.is_finite())
    };
    let mut snapshots = Vec::with_capacity(closes.len());
    // Raw per-candle values, index-aligned with `snapshots`, from which each
    // row's trailing-day aggregates are built.
    let mut accepted_candles: Vec<DayCandle> = Vec::with_capacity(closes.len());
    let mut first_in_day = 0usize;
    let mut last_timestamp = f64::NEG_INFINITY;
    for (idx, value) in closes.iter().enumerate() {
        let Some(close) = number(value).filter(|value| *value > 0.0) else {
            continue;
        };
        let opened_at = number(&times[idx])
            .map(normalise_unix_timestamp)
            .or_else(|| times[idx].as_str().and_then(parse_dashboard_time_to_ts));
        let Some(opened_at) = opened_at.filter(|value| value.is_finite() && *value > 0.0) else {
            continue;
        };
        // OHLCV timestamps describe candle OPEN. Its final close and volume
        // become available at the END; storing them at the open leaks future
        // information into training, markouts and walk-forward validation.
        let fetched_at = opened_at + step;
        if fetched_at > now || fetched_at <= last_timestamp {
            continue;
        }
        let high = highs.and_then(|values| number(&values[idx]));
        let low = lows.and_then(|values| number(&values[idx]));
        let volume = volumes.and_then(|values| number(&values[idx]));
        if highs.is_some() && high.is_none_or(|value| value < close)
            || lows.is_some() && low.is_none_or(|value| value <= 0.0 || value > close)
            || volumes.is_some() && volume.is_none_or(|value| value < 0.0)
        {
            continue;
        }
        last_timestamp = fetched_at;
        // Each row's `*_24h` fields describe the day ending at that candle's
        // close, the same contract as a live snapshot. Storing one candle's
        // volume or range there would mix 1h and 24h values in one lake
        // series and distort the short/long volume ratio and drawdown.
        accepted_candles.push(DayCandle {
            close,
            high,
            low,
            volume,
        });
        let day_start = fetched_at - TRAILING_DAY_SECONDS;
        while snapshots
            .get(first_in_day)
            .is_some_and(|snapshot: &MarketSnapshot| snapshot.fetched_at <= day_start)
        {
            first_in_day += 1;
        }
        let reference_close = first_in_day
            .checked_sub(1)
            .map(|index| snapshots[index].price);
        let stats =
            TrailingDayStats::from_window(reference_close, &accepted_candles[first_in_day..]);
        snapshots.push(MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price: close,
            price_change_pct_1h: None,
            price_change_pct_24h: stats.price_change_pct,
            volume_24h: stats.volume,
            volume_change_pct: None,
            high_24h: stats.high,
            low_24h: stats.low,
            fetched_at,
            microstructure: MarketMicrostructure {
                quote_volume_24h: stats.quote_volume,
                ..MarketMicrostructure::default()
            },
        });
    }
    snapshots
}

fn first_numeric(body: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|key| {
        body.get(*key).and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_i64().map(|number| number as f64))
                .or_else(|| value.as_u64().map(|number| number as f64))
                .or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
        })
    })
}

fn normalise_unix_timestamp(value: f64) -> f64 {
    if value > 10_000_000_000.0 {
        value / 1_000.0
    } else {
        value
    }
}

fn split_symbol_assets(symbol: &str) -> Option<(&str, &str)> {
    let (base, quote) = symbol.split_once('/')?;
    if base.contains('/') || quote.contains('/') {
        return None;
    }
    Some((base, quote))
}

fn symbol_base_asset(symbol: &str) -> Option<&str> {
    split_symbol_assets(symbol).map(|(base, _)| base)
}

fn symbol_quote_asset(symbol: &str) -> Option<&str> {
    split_symbol_assets(symbol).map(|(_, quote)| quote)
}

fn configured_currency_pairs(entry: &Value) -> Vec<String> {
    entry
        .get("pairs")
        .or_else(|| entry.get("crypto-pairs"))
        .and_then(Value::as_array)
        .map(|pairs| {
            pairs
                .iter()
                .filter_map(Value::as_str)
                .filter_map(normalize_trading_symbol)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

fn configured_currency_contains_symbol(entry: &Value, symbol: &str) -> bool {
    configured_currency_pairs(entry)
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(symbol))
}

fn configured_currency_map_contains_symbol(
    configured: &serde_json::Map<String, Value>,
    symbol: &str,
) -> bool {
    configured
        .values()
        .filter(|entry| {
            entry
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true)
        })
        .any(|entry| configured_currency_contains_symbol(entry, symbol))
}

fn best_currency_key_for_symbol(
    configured: &serde_json::Map<String, Value>,
    symbol: &str,
) -> Option<String> {
    let base_asset = symbol_base_asset(symbol)?;

    for (currency, entry) in configured {
        if configured_currency_pairs(entry).iter().any(|pair| {
            symbol_base_asset(pair)
                .is_some_and(|configured_base| configured_base.eq_ignore_ascii_case(base_asset))
        }) {
            return Some(currency.clone());
        }
    }

    configured
        .keys()
        .find(|currency| currency.eq_ignore_ascii_case(base_asset))
        .cloned()
}

fn trading_pair_restart_key(exchange: &str, symbol: &str) -> String {
    format!(
        "{}|{}",
        exchange.to_ascii_lowercase(),
        symbol.to_ascii_uppercase()
    )
}

fn is_supported_spot_symbol(symbol: &str) -> bool {
    let Some((base, quote)) = split_symbol_assets(symbol) else {
        return false;
    };
    if base.is_empty() || quote.is_empty() || quote.len() < 3 {
        return false;
    }
    base.chars().all(|ch| ch.is_ascii_alphanumeric())
        && quote.chars().all(|ch| ch.is_ascii_alphanumeric())
}

fn graph_error_message(body: &Value) -> Option<String> {
    body.get("error")
        .or_else(|| body.get("message"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|message| !message.is_empty())
        .map(str::to_string)
}

fn parse_dashboard_time_to_ts(value: &str) -> Option<f64> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(timestamp) = trimmed.parse::<f64>() {
        return Some(normalise_unix_timestamp(timestamp));
    }
    let mut parts = trimmed.split(' ');
    let date = parts.next()?;
    let time = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let mut d = date.split('-');
    let year_short = d.next()?.parse::<i64>().ok()?;
    let month = d.next()?.parse::<u32>().ok()?;
    let day = d.next()?.parse::<u32>().ok()?;
    if d.next().is_some() {
        return None;
    }
    let mut t = time.split(':');
    let hour = t.next()?.parse::<u32>().ok()?;
    let minute = t.next()?.parse::<u32>().ok()?;
    let second = t.next()?.parse::<u32>().ok()?;
    if t.next().is_some() {
        return None;
    }
    let year = if year_short < 100 {
        2000 + year_short
    } else {
        year_short
    };
    unix_timestamp_from_ymd_hms(year, month, day, hour, minute, second)
}

fn unix_timestamp_from_ymd_hms(
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
) -> Option<f64> {
    let leap_year = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = match month {
        2 => {
            if leap_year {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => 0,
    };
    if !(1970..=9999).contains(&year)
        || day == 0
        || day > days_in_month
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let month_i = month as i64;
    let day_i = day as i64;
    let doy = (153 * (month_i + if month_i > 2 { -3 } else { 9 }) + 2) / 5 + day_i - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_epoch = era * 146_097 + doe - 719_468;
    let seconds_of_day = hour as i64 * 3600 + minute as i64 * 60 + second as i64;
    Some((days_since_epoch * 86_400 + seconds_of_day) as f64)
}

fn time_frame_to_seconds(time_frame: &str) -> u64 {
    let trimmed = time_frame.trim();
    if trimmed.len() < 2 {
        return 0;
    }
    let (value, unit) = trimmed.split_at(trimmed.len() - 1);
    let Some(amount) = value.parse::<u64>().ok().filter(|amount| *amount > 0) else {
        return 0;
    };
    match unit {
        "m" => amount.saturating_mul(60),
        "h" => amount.saturating_mul(3_600),
        "d" => amount.saturating_mul(86_400),
        "w" => amount.saturating_mul(7 * 86_400),
        _ => 0,
    }
}

fn current_unix_timestamp_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn parse_octobot_logs(raw: &str, limit: usize) -> Vec<OctobotLogEntry> {
    if let Ok(value) = serde_json::from_str::<Value>(raw) {
        let mut logs = parse_octobot_log_value(&value);
        logs.truncate(limit);
        if !logs.is_empty() {
            return logs;
        }
    }

    let text = html_table_to_text(raw);
    let mut logs = Vec::new();
    for line in text.lines() {
        if logs.len() >= limit {
            break;
        }
        let cols = line
            .split('\t')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .collect::<Vec<_>>();
        if cols.len() >= 4 && looks_like_log_time(cols[0]) {
            logs.push(OctobotLogEntry {
                time: Some(cols[0].to_string()),
                level: cols[1].to_string(),
                source: cols[2].to_string(),
                message: cols[3..].join(" "),
            });
        }
    }
    logs
}

fn parse_octobot_log_value(value: &Value) -> Vec<OctobotLogEntry> {
    let entries = value
        .as_array()
        .or_else(|| value.get("logs").and_then(Value::as_array))
        .or_else(|| value.get("data").and_then(Value::as_array));
    let Some(entries) = entries else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|entry| {
            let object = entry.as_object()?;
            let message = object
                .get("message")
                .or_else(|| object.get("msg"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            if message.is_empty() {
                return None;
            }
            Some(OctobotLogEntry {
                time: object
                    .get("time")
                    .or_else(|| object.get("timestamp"))
                    .or_else(|| object.get("date"))
                    .and_then(|value| {
                        value
                            .as_str()
                            .map(str::to_string)
                            .or_else(|| value.as_f64().map(|number| number.to_string()))
                    }),
                level: object
                    .get("level")
                    .and_then(Value::as_str)
                    .unwrap_or("INFO")
                    .to_string(),
                source: object
                    .get("source")
                    .or_else(|| object.get("logger"))
                    .and_then(Value::as_str)
                    .unwrap_or("OctoBot")
                    .to_string(),
                message: message.to_string(),
            })
        })
        .collect()
}

fn html_table_to_text(raw: &str) -> String {
    let mut output = String::new();
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '<' {
            output.push(ch);
            continue;
        }
        let mut tag = String::new();
        for tag_ch in chars.by_ref() {
            if tag_ch == '>' {
                break;
            }
            tag.push(tag_ch);
        }
        let tag_name = tag
            .trim()
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if tag_name == "td" || tag_name == "th" {
            output.push('\t');
        } else if tag_name == "tr" && tag.trim_start().starts_with('/') {
            output.push('\n');
        }
    }
    decode_basic_html_entities(&output)
}

fn decode_basic_html_entities(value: &str) -> String {
    value
        .replace("&#10;", "\n")
        .replace("&#xA;", "\n")
        .replace("&#xa;", "\n")
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

fn looks_like_log_time(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() >= 19
        && bytes
            .get(0..4)
            .is_some_and(|year| year.iter().all(|item| item.is_ascii_digit()))
        && bytes.get(4) == Some(&b'-')
        && bytes.get(7) == Some(&b'-')
        && bytes.get(10) == Some(&b' ')
        && bytes.get(13) == Some(&b':')
        && bytes.get(16) == Some(&b':')
}

fn parse_latest_portfolio_value(body: &Value) -> Option<f64> {
    body.as_array()
        .and_then(|items| items.last())
        .and_then(|item| item.get("value"))
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
        })
}

fn parse_portfolio_json(body: &Value) -> OctobotPortfolio {
    let mut portfolio = OctobotPortfolio::default();
    let Some(entries) = body.as_object() else {
        return portfolio;
    };

    for (top_level_key, data) in entries {
        if top_level_key.eq_ignore_ascii_case("total_value_usd") {
            portfolio.total_value_usd = json_f64(data);
            continue;
        }

        if let Some(balance) = parse_currency_balance(data) {
            // Currency-first payload:
            // {
            //   "DOGE": {"free": 10, "locked": 0, "total": 10, "exchanges": {...}}
            // }
            merge_currency_balance(&mut portfolio.currencies, top_level_key, &balance);
            collect_exchange_balances_for_currency(
                &mut portfolio.exchange_currencies,
                top_level_key,
                data,
            );
            continue;
        }

        // Exchange-first payload:
        // {
        //   "bitget": {"DOGE": {"free": 10, ...}, "USDT": {"free": 20, ...}}
        // }
        let Some(assets) = data.as_object() else {
            continue;
        };
        for (asset, asset_value) in assets {
            let Some(balance) = parse_currency_balance(asset_value) else {
                continue;
            };
            merge_currency_balance(&mut portfolio.currencies, asset, &balance);
            merge_exchange_currency_balance(
                &mut portfolio.exchange_currencies,
                top_level_key,
                asset,
                &balance,
            );
        }
    }

    portfolio
}

fn collect_exchange_balances_for_currency(
    exchange_currencies: &mut std::collections::HashMap<
        String,
        std::collections::HashMap<String, CurrencyBalance>,
    >,
    currency: &str,
    data: &Value,
) {
    let Some(exchange_entries) = data
        .as_object()
        .and_then(|obj| obj.get("exchanges"))
        .and_then(Value::as_object)
    else {
        return;
    };

    for (exchange, exchange_balance_data) in exchange_entries {
        let Some(balance) = parse_currency_balance(exchange_balance_data) else {
            continue;
        };
        merge_exchange_currency_balance(exchange_currencies, exchange, currency, &balance);
    }
}

fn merge_exchange_currency_balance(
    exchange_currencies: &mut std::collections::HashMap<
        String,
        std::collections::HashMap<String, CurrencyBalance>,
    >,
    exchange: &str,
    currency: &str,
    balance: &CurrencyBalance,
) {
    let Some(normalized_exchange) = normalize_exchange_name(exchange) else {
        return;
    };
    let exchange_balances = exchange_currencies.entry(normalized_exchange).or_default();
    merge_currency_balance(exchange_balances, currency, balance);
}

fn merge_currency_balance(
    balances: &mut std::collections::HashMap<String, CurrencyBalance>,
    currency: &str,
    incoming: &CurrencyBalance,
) {
    let entry = balances.entry(currency.to_string()).or_default();
    entry.free += incoming.free;
    entry.locked += incoming.locked;
    entry.total += incoming.total;
    entry.value_usd = match (entry.value_usd, incoming.value_usd) {
        (Some(existing), Some(next)) => Some(existing + next),
        (Some(existing), None) => Some(existing),
        (None, Some(next)) => Some(next),
        (None, None) => None,
    };
}

fn parse_currency_balance(value: &Value) -> Option<CurrencyBalance> {
    if let Some(amount) = json_f64(value) {
        if !amount.is_finite() {
            return None;
        }
        let normalized = amount.max(0.0);
        return Some(CurrencyBalance {
            free: normalized,
            locked: 0.0,
            total: normalized,
            value_usd: None,
        });
    }

    let object = value.as_object()?;
    let free = coalesce_json_f64(object, &["free", "available"]);
    let locked = coalesce_json_f64(object, &["locked", "used", "in_order", "in_orders"]);
    let value_usd = coalesce_json_f64(object, &["value_usd", "usd_value", "value"]);
    let total =
        coalesce_json_f64(object, &["total", "amount", "balance", "quantity"]).or_else(|| {
            match (free, locked) {
                (Some(free), Some(locked)) => Some(free + locked),
                (Some(free), None) => Some(free),
                (None, Some(locked)) => Some(locked),
                (None, None) => None,
            }
        });
    let Some(total) = total else {
        return None;
    };

    let normalized_total = total.max(0.0);
    let normalized_locked = locked
        .unwrap_or_else(|| (normalized_total - free.unwrap_or(0.0)).max(0.0))
        .max(0.0);
    let normalized_free = free
        .unwrap_or_else(|| (normalized_total - normalized_locked).max(0.0))
        .max(0.0);

    Some(CurrencyBalance {
        free: normalized_free,
        locked: normalized_locked,
        total: normalized_total,
        value_usd,
    })
}

fn coalesce_json_f64(object: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .filter_map(|key| object.get(*key))
        .find_map(json_f64)
}

fn json_f64(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| {
        value
            .as_str()
            .and_then(|text| text.trim().parse::<f64>().ok())
    })
}

fn parse_portfolio_html(raw: &str) -> Option<OctobotPortfolio> {
    let text = html_table_to_text(raw);
    let mut portfolio = OctobotPortfolio::default();
    portfolio.total_value_usd = parse_portfolio_total_from_text(&text);

    for row in html_table_rows(raw) {
        if row.len() < 5 {
            continue;
        }
        if row[0].text.eq_ignore_ascii_case("asset") {
            continue;
        }
        let Some(total) = parse_first_number(&row[1].text) else {
            continue;
        };
        let Some(symbol) = extract_portfolio_symbol(&row[0].text) else {
            continue;
        };
        let free = parse_first_number(&row[3].text).unwrap_or(total);
        let locked = parse_first_number(&row[4].text).unwrap_or((total - free).max(0.0));
        let value_usd = parse_first_number(&row[2].text);
        portfolio.currencies.insert(
            symbol.clone(),
            CurrencyBalance {
                free,
                locked,
                total,
                value_usd,
            },
        );
        collect_exchange_balances_from_html_row(&mut portfolio.exchange_currencies, &symbol, &row);
    }

    if portfolio.currencies.is_empty() && portfolio.total_value_usd.is_none() {
        None
    } else {
        Some(portfolio)
    }
}

fn collect_exchange_balances_from_html_row(
    exchange_currencies: &mut std::collections::HashMap<
        String,
        std::collections::HashMap<String, CurrencyBalance>,
    >,
    symbol: &str,
    row: &[HtmlTableCell],
) {
    let mut per_exchange: std::collections::HashMap<String, CurrencyBalance> =
        std::collections::HashMap::new();

    for (column_index, cell) in row.iter().enumerate() {
        let Some(title) = cell.title.as_deref() else {
            continue;
        };
        for (exchange, amount) in parse_exchange_tooltip_balances(title) {
            let entry = per_exchange.entry(exchange).or_default();
            match column_index {
                // Total
                1 => entry.total = entry.total.max(amount),
                // Value in USDT
                2 => {
                    let existing = entry.value_usd.unwrap_or(0.0);
                    entry.value_usd = Some(existing.max(amount));
                }
                // Available
                3 => entry.free = entry.free.max(amount),
                // Locked in orders
                4 => entry.locked = entry.locked.max(amount),
                _ => {}
            }
        }
    }

    for (exchange, mut balance) in per_exchange {
        if balance.total <= 0.0 {
            balance.total = (balance.free + balance.locked).max(0.0);
        }
        if balance.free <= 0.0 && balance.total > 0.0 && balance.locked <= 0.0 {
            balance.free = balance.total;
        }
        merge_exchange_currency_balance(exchange_currencies, &exchange, symbol, &balance);
    }
}

fn parse_exchange_tooltip_balances(value: &str) -> Vec<(String, f64)> {
    static EXCHANGE_BALANCE_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)([a-z0-9][a-z0-9 ._-]{0,31})\s*:\s*([-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        )
        .expect("valid exchange tooltip regex")
    });

    EXCHANGE_BALANCE_RE
        .captures_iter(value)
        .filter_map(|capture| {
            let exchange = capture
                .get(1)
                .map(|m| m.as_str())
                .and_then(normalize_exchange_name)?;
            let amount = capture
                .get(2)
                .and_then(|m| parse_first_number(m.as_str()))
                .map(|parsed| parsed.max(0.0))?;
            Some((exchange, amount))
        })
        .collect()
}

pub(super) fn normalize_exchange_name(value: &str) -> Option<String> {
    let mut normalized = decode_basic_html_entities(value)
        .trim()
        .to_ascii_lowercase();
    if normalized.is_empty() {
        return None;
    }

    if let Some((head, _)) = normalized.split_once(':') {
        normalized = head.trim().to_string();
    }

    while normalized.ends_with(')') {
        let Some(start) = normalized.rfind(" (") else {
            break;
        };
        normalized.truncate(start);
        normalized = normalized.trim().to_string();
    }

    let compact = normalized
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if compact.is_empty() {
        return None;
    }

    let canonical = match compact.as_str() {
        "ku coin" => "kucoin",
        "bit get" => "bitget",
        "x t" => "xt",
        other => other,
    };
    Some(canonical.to_string())
}

fn parse_trading_page_symbol_status_rows(raw: &str) -> Vec<TradingPageSymbolStatusRow> {
    static SYMBOL_STATUS_LINK_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r#"(?is)<a[^>]+href\s*=\s*["']([^"']*symbol_market_status\?[^"']*)["'][^>]*>(.*?)</a>"#,
        )
        .expect("valid symbol market status link regex")
    });

    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    for captures in SYMBOL_STATUS_LINK_RE.captures_iter(raw) {
        let Some(href_raw) = captures.get(1).map(|match_| match_.as_str()) else {
            continue;
        };
        let Some((exchange_id, symbol)) = parse_symbol_status_href(href_raw) else {
            continue;
        };
        let exchange_name = captures
            .get(2)
            .and_then(|match_| parse_trading_exchange_name_label(match_.as_str()));
        let Some(exchange_name) = exchange_name else {
            continue;
        };
        let Some(exchange_name_key) = normalize_exchange_name(&exchange_name) else {
            continue;
        };
        let dedupe_key = format!(
            "{}|{}|{}",
            exchange_id.to_ascii_lowercase(),
            exchange_name_key,
            symbol.to_ascii_uppercase()
        );
        if !seen.insert(dedupe_key) {
            continue;
        }
        rows.push(TradingPageSymbolStatusRow {
            exchange_id,
            exchange_name,
            symbol,
        });
    }
    rows
}

fn parse_trading_exchange_name_label(raw: &str) -> Option<String> {
    let mut label = strip_html_markup(raw);
    if label.is_empty() || normalize_trading_symbol(&label).is_some() {
        return None;
    }

    if let Some((head, _)) = label.split_once(':') {
        label = head.trim().to_string();
    }

    // Some OctoBot templates append suffixes like "(Indexing 6 coins)".
    // Strip trailing parenthetical notes to keep the canonical exchange name.
    while label.ends_with(')') {
        let Some(start) = label.rfind(" (") else {
            break;
        };
        label.truncate(start);
        label = label.trim().to_string();
    }

    let compact = label.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() || normalize_trading_symbol(&compact).is_some() {
        return None;
    }
    Some(compact)
}

fn parse_symbol_status_href(href: &str) -> Option<(String, String)> {
    let decoded_href = decode_basic_html_entities(href);
    let query = decoded_href
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or(decoded_href.as_str())
        .split('#')
        .next()
        .unwrap_or_default();

    let mut exchange_id = None;
    let mut symbol = None;
    for (key, value) in form_urlencoded::parse(query.as_bytes()) {
        if key.eq_ignore_ascii_case("exchange_id") {
            exchange_id = Some(value.trim().to_string());
        } else if key.eq_ignore_ascii_case("symbol") {
            symbol = normalize_trading_symbol(value.replace('|', "/").as_str());
        }
    }

    let exchange_id = exchange_id
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())?;
    let symbol = symbol?;
    Some((exchange_id, symbol))
}

fn strip_html_markup(value: &str) -> String {
    static HTML_TAG_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?is)<[^>]+>").expect("valid html tag regex"));
    decode_basic_html_entities(HTML_TAG_RE.replace_all(value, " ").as_ref())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone, Debug, Default)]
struct HtmlTableCell {
    text: String,
    title: Option<String>,
}

fn html_table_rows(raw: &str) -> Vec<Vec<HtmlTableCell>> {
    let mut rows = Vec::new();
    let mut current_row: Vec<HtmlTableCell> = Vec::new();
    let mut current_cell = String::new();
    let mut current_cell_title: Option<String> = None;
    let mut in_row = false;
    let mut in_cell = false;
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch != '<' {
            if in_cell {
                current_cell.push(ch);
            }
            continue;
        }

        let mut tag = String::new();
        for tag_ch in chars.by_ref() {
            if tag_ch == '>' {
                break;
            }
            tag.push(tag_ch);
        }
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_closing = trimmed.starts_with('/');
        let tag_name = trimmed
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();

        match (is_closing, tag_name.as_str()) {
            (false, "tr") => {
                if in_row && !current_row.is_empty() {
                    rows.push(std::mem::take(&mut current_row));
                }
                in_row = true;
                in_cell = false;
                current_cell.clear();
            }
            (true, "tr") => {
                if in_cell {
                    finalize_html_cell(
                        &mut current_row,
                        &mut current_cell,
                        &mut current_cell_title,
                    );
                    in_cell = false;
                }
                if !current_row.is_empty() {
                    rows.push(std::mem::take(&mut current_row));
                }
                in_row = false;
            }
            (false, "td") | (false, "th") => {
                if in_row {
                    in_cell = true;
                    current_cell.clear();
                    current_cell_title = parse_html_cell_title(trimmed);
                }
            }
            (true, "td") | (true, "th") => {
                if in_row && in_cell {
                    finalize_html_cell(
                        &mut current_row,
                        &mut current_cell,
                        &mut current_cell_title,
                    );
                    in_cell = false;
                }
            }
            _ => {}
        }
    }

    if in_row && in_cell {
        finalize_html_cell(&mut current_row, &mut current_cell, &mut current_cell_title);
    }
    if !current_row.is_empty() {
        rows.push(current_row);
    }

    rows
}

fn finalize_html_cell(row: &mut Vec<HtmlTableCell>, cell: &mut String, title: &mut Option<String>) {
    let normalized = decode_basic_html_entities(cell)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let cell_title = title.take().filter(|value| !value.is_empty());
    if !normalized.is_empty() || cell_title.is_some() {
        row.push(HtmlTableCell {
            text: normalized,
            title: cell_title,
        });
    }
    cell.clear();
}

fn parse_html_cell_title(tag: &str) -> Option<String> {
    extract_html_attribute(tag, "title")
        .or_else(|| extract_html_attribute(tag, "data-original-title"))
        .or_else(|| extract_html_attribute(tag, "data-bs-original-title"))
        .map(|value| decode_basic_html_entities(&value))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn extract_html_attribute(tag: &str, attribute: &str) -> Option<String> {
    static HTML_ATTRIBUTE_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"(?i)([a-z_:][-a-z0-9_:.]*)\s*=\s*("([^"]*)"|'([^']*)'|([^\s>]+))"#)
            .expect("valid html attribute regex")
    });

    HTML_ATTRIBUTE_RE.captures_iter(tag).find_map(|capture| {
        let name = capture.get(1)?.as_str();
        if !name.eq_ignore_ascii_case(attribute) {
            return None;
        }
        capture
            .get(3)
            .or_else(|| capture.get(4))
            .or_else(|| capture.get(5))
            .map(|value| value.as_str().to_string())
    })
}

fn parse_portfolio_total_from_text(text: &str) -> Option<f64> {
    let marker = "portfolio:";
    let lowered = text.to_ascii_lowercase();
    let idx = lowered.find(marker)?;
    let tail = &text[idx + marker.len()..];
    for token in tail.split_whitespace().take(8) {
        if let Some(value) = parse_first_number(token) {
            return Some(value);
        }
    }
    None
}

fn parse_first_number(value: &str) -> Option<f64> {
    static NUMBER_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?").expect("valid numeric regex")
    });
    let matched = NUMBER_RE.find(value)?.as_str().replace(',', "");
    matched.parse::<f64>().ok()
}

fn extract_portfolio_symbol(value: &str) -> Option<String> {
    static SYMBOL_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\b([A-Z0-9][A-Z0-9._-]{1,15})\b").expect("valid symbol regex"));
    SYMBOL_RE
        .captures_iter(value)
        .filter_map(|capture| capture.get(1).map(|m| m.as_str()))
        .last()
        .map(str::to_string)
}

impl OctobotClient {
    // -----------------------------------------------------------------------
    // Exchanges and symbols continued
    // -----------------------------------------------------------------------

    #[allow(dead_code)]
    async fn get_legacy_exchange_info(&self) -> Result<Vec<OctobotExchange>, String> {
        let body = self.get_json("/api/exchanges", "exchanges").await?;
        let mut exchanges = Vec::new();
        if let Some(arr) = body.as_array() {
            for entry in arr {
                let exchange = OctobotExchange {
                    name: entry
                        .get("name")
                        .or_else(|| entry.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string(),
                    enabled: entry
                        .get("enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    market_status_symbols: Vec::new(),
                    symbols: entry
                        .get("symbols")
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default(),
                };
                exchanges.push(exchange);
            }
        }
        Ok(exchanges)
    }

    /// Fetch tickers for all available symbols on enabled exchanges.
    pub async fn get_all_market_snapshots(
        &self,
        target_exchanges: &[String],
        target_currencies: &[String],
        limit: usize,
    ) -> Vec<MarketSnapshot> {
        #[derive(Clone, Debug)]
        struct ExchangeTargetState {
            exchange_name: String,
            exchange_key: String,
            symbols: Vec<String>,
            base_offset: usize,
            rotation_span: usize,
            consumed: usize,
        }

        #[derive(Clone, Debug)]
        struct MarketTarget {
            exchange_name: String,
            exchange_key: String,
            symbol: String,
        }

        let requested_limit = limit.max(1);
        let limit = requested_limit.min(OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT);
        if requested_limit > OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT {
            debug!(
                requested_limit,
                capped_limit = limit,
                "trading: capping market snapshot request to OctoBot hard limit"
            );
        }
        let candidate_limit = limit
            .saturating_mul(MARKET_SNAPSHOT_CANDIDATE_MULTIPLIER)
            .max(limit);
        let exchanges = match self.get_exchange_info().await {
            Ok(exs) => exs,
            Err(err) => {
                warn!("trading: failed to get exchange info: {}", err);
                return Vec::new();
            }
        };
        let now = current_unix_timestamp_f64();
        let unavailable_snapshot = {
            let mut cache = self.market_snapshot_unavailable_until.lock().await;
            cache.retain(|_, retry_after| *retry_after > now);
            cache.clone()
        };
        let blacklisted_snapshot = {
            let mut cache = self.market_snapshot_blacklisted_until.lock().await;
            cache.retain(|_, retry_after| *retry_after > now);
            cache.clone()
        };
        let available_snapshot = self.market_snapshot_available_symbols.lock().await.clone();
        let offset_snapshot = self.symbol_scan_offsets.lock().await.clone();

        let mut states: Vec<ExchangeTargetState> = Vec::new();
        for exchange in exchanges.iter().filter(|exchange| exchange.enabled) {
            if !target_exchanges.is_empty()
                && !target_exchanges
                    .iter()
                    .any(|candidate| candidate.eq_ignore_ascii_case(&exchange.name))
            {
                continue;
            }
            let Some(exchange_key) = normalize_exchange_name(&exchange.name) else {
                continue;
            };
            if self.exchange_circuit_open(&exchange_key).await {
                warn!(exchange = %exchange.name, "trading: exchange circuit breaker open; skipping market requests");
                continue;
            }
            let screen = self.venue_market_screen(&exchange.name).await;
            let mut symbols = exchange
                .symbols
                .iter()
                .filter(|symbol| screen.reason(symbol).is_none())
                .filter(|symbol| {
                    target_currencies.is_empty()
                        || target_currencies
                            .iter()
                            .any(|candidate| candidate.eq_ignore_ascii_case(symbol))
                })
                .filter(|symbol| {
                    !market_snapshot_is_cooling_down(
                        &unavailable_snapshot,
                        &exchange_key,
                        symbol,
                        now,
                    )
                })
                .filter(|symbol| {
                    !market_snapshot_is_blacklisted(
                        &blacklisted_snapshot,
                        &exchange_key,
                        symbol,
                        now,
                    )
                })
                .cloned()
                .collect::<Vec<_>>();
            if symbols.is_empty() {
                continue;
            }
            symbols = dedupe_symbols_preserving_order(symbols);
            if symbols.is_empty() {
                continue;
            }
            let rotation_span = symbols.len();
            let base_offset =
                offset_snapshot.get(&exchange_key).copied().unwrap_or(0) % rotation_span;

            // Status-listed symbols are already known to OctoBot, while
            // exchange-listed additions may be unknown to Gail. Probe a
            // bounded number of unknown additions per exchange and rotate the
            // offset so the whole universe is eventually covered.
            let mut selected = Vec::new();
            let mut unknown_probe_count = 0usize;
            let market_status_symbols = exchange
                .market_status_symbols
                .iter()
                .map(|symbol| symbol.to_ascii_uppercase())
                .collect::<HashSet<_>>();
            for index in 0..rotation_span {
                let symbol = symbols[(base_offset + index) % rotation_span].clone();
                if market_status_symbols.contains(&symbol.to_ascii_uppercase()) {
                    // OctoBot's trading page has already established that
                    // this pair is active. It does not need the bounded
                    // unknown-symbol probe used for exchange-only additions.
                    selected.push(symbol);
                    continue;
                }
                if market_snapshot_is_known_available(&available_snapshot, &exchange_key, &symbol) {
                    selected.push(symbol);
                    continue;
                }
                if unknown_probe_count < MARKET_SNAPSHOT_UNKNOWN_PROBE_LIMIT_PER_EXCHANGE {
                    selected.push(symbol);
                    unknown_probe_count += 1;
                }
            }
            if selected.is_empty() {
                continue;
            }
            states.push(ExchangeTargetState {
                exchange_name: exchange.name.clone(),
                exchange_key,
                symbols: selected,
                base_offset,
                rotation_span,
                consumed: 0,
            });
        }

        let mut targets: Vec<MarketTarget> = Vec::new();
        while targets.len() < candidate_limit {
            let mut progressed = false;
            for state in &mut states {
                if targets.len() >= candidate_limit || state.consumed >= state.symbols.len() {
                    continue;
                }
                targets.push(MarketTarget {
                    exchange_name: state.exchange_name.clone(),
                    exchange_key: state.exchange_key.clone(),
                    symbol: state.symbols[state.consumed].clone(),
                });
                state.consumed += 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }

        if targets.is_empty() {
            return Vec::new();
        }

        let mut requested_by_exchange: HashMap<String, usize> = HashMap::new();
        let mut snapshots = Vec::new();
        let mut join_set: JoinSet<(String, String, String, Result<MarketSnapshot, String>)> =
            JoinSet::new();
        let mut pending = targets.into_iter();
        let max_parallel = MAX_PARALLEL_MARKET_SNAPSHOT_REQUESTS.max(1);
        for _ in 0..max_parallel {
            let Some(target) = pending.next() else {
                break;
            };
            *requested_by_exchange
                .entry(target.exchange_key.clone())
                .or_insert(0) += 1;
            let client = self.clone();
            join_set.spawn(async move {
                let result = client
                    .get_market_snapshot_with_resilience(&target.exchange_name, &target.symbol)
                    .await;
                (
                    target.exchange_name,
                    target.exchange_key,
                    target.symbol,
                    result,
                )
            });
        }

        while let Some(result) = join_set.join_next().await {
            match result {
                Ok((_exchange, exchange_key, symbol, Ok(snapshot))) => {
                    self.mark_market_snapshot_available(&exchange_key, &symbol)
                        .await;
                    self.clear_market_snapshot_unavailable(&exchange_key, &symbol)
                        .await;
                    snapshots.push(snapshot);
                    if snapshots.len() >= limit {
                        join_set.abort_all();
                        break;
                    }
                    if let Some(next_target) = pending.next() {
                        *requested_by_exchange
                            .entry(next_target.exchange_key.clone())
                            .or_insert(0) += 1;
                        let client = self.clone();
                        join_set.spawn(async move {
                            let result = client
                                .get_market_snapshot_with_resilience(
                                    &next_target.exchange_name,
                                    &next_target.symbol,
                                )
                                .await;
                            (
                                next_target.exchange_name,
                                next_target.exchange_key,
                                next_target.symbol,
                                result,
                            )
                        });
                    }
                }
                Ok((exchange, exchange_key, symbol, Err(err))) => {
                    if is_market_snapshot_unavailable_error(&err) {
                        self.clear_market_snapshot_available(&exchange_key, &symbol)
                            .await;
                        self.mark_market_snapshot_unavailable(&exchange_key, &symbol)
                            .await;
                    }
                    warn!("trading: ticker {}/{} failed: {}", exchange, symbol, err);
                    if let Some(next_target) = pending.next() {
                        *requested_by_exchange
                            .entry(next_target.exchange_key.clone())
                            .or_insert(0) += 1;
                        let client = self.clone();
                        join_set.spawn(async move {
                            let result = client
                                .get_market_snapshot_with_resilience(
                                    &next_target.exchange_name,
                                    &next_target.symbol,
                                )
                                .await;
                            (
                                next_target.exchange_name,
                                next_target.exchange_key,
                                next_target.symbol,
                                result,
                            )
                        });
                    }
                }
                Err(error) => {
                    warn!("trading: market snapshot task failed: {}", error);
                    if let Some(next_target) = pending.next() {
                        *requested_by_exchange
                            .entry(next_target.exchange_key.clone())
                            .or_insert(0) += 1;
                        let client = self.clone();
                        join_set.spawn(async move {
                            let result = client
                                .get_market_snapshot(
                                    &next_target.exchange_name,
                                    &next_target.symbol,
                                )
                                .await;
                            (
                                next_target.exchange_name,
                                next_target.exchange_key,
                                next_target.symbol,
                                result,
                            )
                        });
                    }
                }
            }
        }

        {
            let mut offsets = self.symbol_scan_offsets.lock().await;
            for state in states {
                if state.rotation_span == 0 {
                    continue;
                }
                let requested = requested_by_exchange
                    .get(&state.exchange_key)
                    .copied()
                    .unwrap_or(0)
                    .min(state.rotation_span);
                let next_offset = (state.base_offset + requested) % state.rotation_span;
                offsets.insert(state.exchange_key, next_offset);
            }
        }

        snapshots
    }

    /// Fetch explicitly required market snapshots without consuming the
    /// rolling universe cursor.  Portfolio review uses this for held assets,
    /// including dust balances that may not be inside the current broad-market
    /// sample window.
    pub async fn get_market_snapshots_for_targets(
        &self,
        targets: &[(String, String)],
    ) -> Vec<MarketSnapshot> {
        // Portfolio balances can contain dust from delisted markets. Do not
        // probe those symbols through the dashboard compatibility route: the
        // route intentionally creates an in-memory OctoBot symbol object for
        // valid exchange-listed discovery candidates, and doing that for a
        // stale balance makes the active exchange price worker repeatedly
        // request an unsupported pair.
        let listed_symbols_by_exchange = self
            .get_exchange_info()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|exchange| {
                (
                    exchange.name.to_ascii_lowercase(),
                    exchange
                        .symbols
                        .into_iter()
                        .map(|symbol| symbol.to_ascii_uppercase())
                        .collect::<HashSet<_>>(),
                )
            })
            .collect::<HashMap<_, _>>();
        let mut unique_targets = HashSet::new();
        let mut pending = Vec::new();
        let mut screens = HashMap::<String, VenueMarketScreen>::new();
        for (exchange, symbol) in targets {
            let Some(symbol) = normalize_trading_symbol(symbol) else {
                continue;
            };
            let exchange = exchange.trim();
            if exchange.is_empty() {
                continue;
            }
            if let Some(listed_symbols) =
                listed_symbols_by_exchange.get(&exchange.to_ascii_lowercase())
                && !listed_symbols.is_empty()
                && !listed_symbols.contains(&symbol.to_ascii_uppercase())
            {
                debug!(
                    exchange,
                    symbol, "trading: skipping required portfolio snapshot for unlisted market"
                );
                continue;
            }
            let venue = exchange.to_ascii_lowercase();
            if !screens.contains_key(&venue) {
                let screen = self.venue_market_screen(&venue).await;
                screens.insert(venue.clone(), screen);
            }
            if let Some(reason) = screens[&venue].reason(&symbol) {
                debug!(
                    exchange,
                    symbol, reason, "trading: skipping market snapshot"
                );
                continue;
            }
            let key = format!(
                "{}|{}",
                exchange.to_ascii_lowercase(),
                symbol.to_ascii_uppercase()
            );
            if unique_targets.insert(key) {
                pending.push((exchange.to_string(), symbol));
            }
        }
        if pending.is_empty() {
            return Vec::new();
        }

        let mut join_set = JoinSet::new();
        let mut pending = pending.into_iter();
        let max_parallel = MAX_PARALLEL_MARKET_SNAPSHOT_REQUESTS.max(1);
        for _ in 0..max_parallel {
            let Some((exchange, symbol)) = pending.next() else {
                break;
            };
            let client = self.clone();
            join_set.spawn(async move {
                let result = client
                    .get_market_snapshot_with_resilience(&exchange, &symbol)
                    .await;
                (exchange, symbol, result)
            });
        }

        let mut snapshots = Vec::new();
        while let Some(result) = join_set.join_next().await {
            match result {
                Ok((_exchange, _symbol, Ok(snapshot))) => snapshots.push(snapshot),
                Ok((exchange, symbol, Err(error))) => {
                    debug!(
                        "trading: required portfolio snapshot unavailable for {}/{}: {}",
                        exchange, symbol, error
                    );
                }
                Err(error) => {
                    debug!(
                        "trading: required portfolio snapshot task failed: {}",
                        error
                    );
                }
            }
            if let Some((exchange, symbol)) = pending.next() {
                let client = self.clone();
                join_set.spawn(async move {
                    let result = client
                        .get_market_snapshot_with_resilience(&exchange, &symbol)
                        .await;
                    (exchange, symbol, result)
                });
            }
        }
        snapshots
    }

    async fn mark_market_snapshot_unavailable(&self, exchange_key: &str, symbol: &str) {
        let key = market_snapshot_symbol_key(exchange_key, symbol);
        let strikes = {
            let mut strike_map = self.market_snapshot_unavailable_strikes.lock().await;
            let entry = strike_map.entry(key.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
            *entry
        };
        let now = current_unix_timestamp_f64();
        let cooldown_seconds = market_snapshot_cooldown_for_strikes(strikes);
        let retry_after = now + cooldown_seconds;
        self.market_snapshot_unavailable_until
            .lock()
            .await
            .insert(key, retry_after);

        if strikes >= MARKET_SNAPSHOT_BLACKLIST_STRIKE_THRESHOLD {
            self.market_snapshot_blacklisted_until.lock().await.insert(
                market_snapshot_symbol_key(exchange_key, symbol),
                now + MARKET_SNAPSHOT_BLACKLIST_COOLDOWN_SECONDS,
            );
        }
    }

    async fn clear_market_snapshot_unavailable(&self, exchange_key: &str, symbol: &str) {
        let key = market_snapshot_symbol_key(exchange_key, symbol);
        self.market_snapshot_unavailable_until
            .lock()
            .await
            .remove(&key);
        self.market_snapshot_unavailable_strikes
            .lock()
            .await
            .remove(&key);
        self.market_snapshot_blacklisted_until
            .lock()
            .await
            .remove(&key);
    }

    async fn mark_market_snapshot_available(&self, exchange_key: &str, symbol: &str) {
        let key = market_snapshot_symbol_key(exchange_key, symbol);
        self.market_snapshot_available_symbols
            .lock()
            .await
            .insert(key);
    }

    async fn clear_market_snapshot_available(&self, exchange_key: &str, symbol: &str) {
        let key = market_snapshot_symbol_key(exchange_key, symbol);
        self.market_snapshot_available_symbols
            .lock()
            .await
            .remove(&key);
    }
}

fn market_snapshot_symbol_key(exchange_key: &str, symbol: &str) -> String {
    format!(
        "{}|{}",
        exchange_key.to_ascii_lowercase(),
        symbol.to_ascii_uppercase()
    )
}

fn market_snapshot_is_cooling_down(
    unavailable: &HashMap<String, f64>,
    exchange_key: &str,
    symbol: &str,
    now: f64,
) -> bool {
    let key = market_snapshot_symbol_key(exchange_key, symbol);
    unavailable
        .get(&key)
        .is_some_and(|retry_after| *retry_after > now)
}

fn market_snapshot_is_blacklisted(
    blacklist: &HashMap<String, f64>,
    exchange_key: &str,
    symbol: &str,
    now: f64,
) -> bool {
    let key = market_snapshot_symbol_key(exchange_key, symbol);
    blacklist
        .get(&key)
        .is_some_and(|retry_after| *retry_after > now)
}

fn market_snapshot_is_known_available(
    available: &HashSet<String>,
    exchange_key: &str,
    symbol: &str,
) -> bool {
    let key = market_snapshot_symbol_key(exchange_key, symbol);
    available.contains(&key)
}

fn is_market_snapshot_unavailable_error(error: &str) -> bool {
    error.contains("no dashboard or ticker endpoint returned data")
}

fn dedupe_symbols_preserving_order(symbols: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut deduped = Vec::with_capacity(symbols.len());
    for symbol in symbols {
        let symbol_key = symbol.to_ascii_uppercase();
        if seen.insert(symbol_key) {
            deduped.push(symbol);
        }
    }
    deduped
}

fn market_snapshot_cooldown_for_strikes(strikes: u32) -> f64 {
    let exponent = strikes.saturating_sub(1).min(12);
    let multiplier = 2u32.pow(exponent) as f64;
    (MARKET_SNAPSHOT_UNAVAILABLE_BASE_COOLDOWN_SECONDS * multiplier)
        .min(MARKET_SNAPSHOT_UNAVAILABLE_MAX_COOLDOWN_SECONDS)
}

// ---------------------------------------------------------------------------
// Backtesting API
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DataCollectorStartRequest {
    exchange: String,
    symbols: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_frames: Option<Vec<String>>,
    #[serde(rename = "startTimestamp", skip_serializing_if = "Option::is_none")]
    start_timestamp: Option<i64>,
    #[serde(rename = "endTimestamp", skip_serializing_if = "Option::is_none")]
    end_timestamp: Option<i64>,
}

/// Request body for starting an OctoBot backtesting run.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct BacktestStartRequest {
    /// Paths to OctoBot `.data` files (relative to OctoBot root), e.g.
    /// `"user/backtesting/collector/binance_BTC_USDT_1h.data"`.
    pub files: Vec<String>,
    /// Optional start time bound (ms epoch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_timestamp: Option<i64>,
    /// Optional end time bound (ms epoch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_timestamp: Option<i64>,
    /// Whether to emit verbose logs from the backtesting run.
    pub enable_logs: bool,
}

/// Parsed report returned by `GET /backtesting?update_type=backtesting_report`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BacktestRunReport {
    /// Overall profitability % per exchange (e.g. `{"binance": 12.34}`).
    pub profitability: std::collections::HashMap<String, f64>,
    /// Market buy-and-hold profitability % for the same period.
    pub market_average_profitability: std::collections::HashMap<String, f64>,
    /// Reference market currency (e.g. `"USDT"`).
    pub reference_market: String,
    /// Trading mode used (e.g. `"DipAnalyserTradingMode"`).
    pub trading_mode: String,
    /// Starting portfolio value per exchange.
    pub starting_portfolio: std::collections::HashMap<String, f64>,
    /// Ending portfolio value per exchange.
    pub end_portfolio: std::collections::HashMap<String, f64>,
    /// Number of trades executed during the backtest.
    pub total_trades: usize,
    /// Symbols covered, e.g. `["BTC/USDT", "ETH/USDT"]`.
    pub symbols: Vec<String>,
    /// Number of runtime errors encountered.
    pub errors_count: usize,
    /// The raw JSON from OctoBot (stored for diagnostics).
    pub raw: serde_json::Value,
}

impl BacktestRunReport {
    /// Returns the first available overall profitability value, if any.
    pub fn best_profitability(&self) -> Option<f64> {
        self.profitability.values().copied().next()
    }
    /// Returns the first available market-average profitability value, if any.
    pub fn best_market_avg(&self) -> Option<f64> {
        self.market_average_profitability.values().copied().next()
    }
}

impl OctobotClient {
    /// Start a backtesting run against the OctoBot instance.
    ///
    /// Maps to: `POST /backtesting?action_type=start_backtesting&source=backtesting`
    pub async fn start_backtest(&self, request: &BacktestStartRequest) -> Result<(), String> {
        let url = format!(
            "{}/backtesting?action_type=start_backtesting&source=backtesting&run_on_common_part_only=true",
            self.base_url
        );
        let path = "/backtesting?action_type=start_backtesting&source=backtesting&run_on_common_part_only=true";
        let resp = match self.client.post(&url).json(request).send().await {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("POST", path, "start backtest", None, &err.to_string())
                    .await;
                return Err(format!("OctoBot start_backtest request failed: {err}"));
            }
        };
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status.is_success() {
            self.observe_success("POST", path, "start backtest", &json!({ "body": text }))
                .await;
            debug!("trading: OctoBot backtesting started: {}", text.trim());
            Ok(())
        } else {
            self.observe_failure(
                "POST",
                path,
                "start backtest",
                Some(status.as_u16()),
                text.trim(),
            )
            .await;
            Err(format!(
                "OctoBot start_backtest rejected HTTP {}: {}",
                status.as_u16(),
                text.trim()
            ))
        }
    }

    /// Stop any running backtest.
    ///
    /// Maps to: `POST /backtesting?action_type=stop_backtesting`
    pub async fn stop_backtest(&self) -> Result<(), String> {
        let url = format!("{}/backtesting?action_type=stop_backtesting", self.base_url);
        let path = "/backtesting?action_type=stop_backtesting";
        let resp = match self
            .client
            .post(&url)
            .json(&serde_json::json!({}))
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("POST", path, "stop backtest", None, &err.to_string())
                    .await;
                return Err(format!("OctoBot stop_backtest request failed: {err}"));
            }
        };
        if resp.status().is_success() {
            self.observe_success(
                "POST",
                path,
                "stop backtest",
                &adaptive_schema::endpoint_status_body(resp.status().as_u16()),
            )
            .await;
            Ok(())
        } else {
            self.observe_failure(
                "POST",
                path,
                "stop backtest",
                Some(resp.status().as_u16()),
                resp.status().as_str(),
            )
            .await;
            Err(format!(
                "OctoBot stop_backtest failed: HTTP {}",
                resp.status().as_u16()
            ))
        }
    }

    /// Trigger OctoBot historical data collection for backtesting.
    ///
    /// Maps to: `POST /data_collector?action_type=start_collector`
    pub async fn start_data_collector(
        &self,
        exchange: &str,
        symbols: &[String],
        time_frames: &[String],
        start_timestamp: Option<i64>,
        end_timestamp: Option<i64>,
    ) -> Result<(), String> {
        let exchange = exchange.trim();
        if exchange.is_empty() {
            return Err("OctoBot start_data_collector requires a non-empty exchange".to_string());
        }
        let symbols = symbols
            .iter()
            .map(|symbol| symbol.trim().to_string())
            .filter(|symbol| !symbol.is_empty())
            .collect::<Vec<_>>();
        if symbols.is_empty() {
            return Err("OctoBot start_data_collector requires at least one symbol".to_string());
        }
        let time_frames = time_frames
            .iter()
            .map(|time_frame| time_frame.trim().to_string())
            .filter(|time_frame| !time_frame.is_empty())
            .collect::<Vec<_>>();

        let request = DataCollectorStartRequest {
            exchange: exchange.to_string(),
            symbols,
            time_frames: if time_frames.is_empty() {
                None
            } else {
                Some(time_frames)
            },
            start_timestamp,
            end_timestamp,
        };

        let url = format!(
            "{}/data_collector?action_type=start_collector",
            self.base_url
        );
        let path = "/data_collector?action_type=start_collector";
        let resp = match self.client.post(&url).json(&request).send().await {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("POST", path, "start data collector", None, &err.to_string())
                    .await;
                return Err(format!(
                    "OctoBot start_data_collector request failed: {err}"
                ));
            }
        };
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status.is_success() {
            self.observe_success(
                "POST",
                path,
                "start data collector",
                &json!({
                    "status": status.as_u16(),
                    "message": text.trim(),
                }),
            )
            .await;
            Ok(())
        } else {
            self.observe_failure(
                "POST",
                path,
                "start data collector",
                Some(status.as_u16()),
                text.trim(),
            )
            .await;
            Err(format!(
                "OctoBot start_data_collector failed: HTTP {}: {}",
                status.as_u16(),
                text.trim()
            ))
        }
    }

    /// Poll for the backtesting report.  Returns `None` if no report is
    /// available yet (backtest still running or not started).
    ///
    /// Maps to: `GET /backtesting?update_type=backtesting_report&source=backtesting`
    pub async fn get_backtest_report(&self) -> Result<Option<BacktestRunReport>, String> {
        let url = format!(
            "{}/backtesting?update_type=backtesting_report&source=backtesting",
            self.base_url
        );
        let path = "/backtesting?update_type=backtesting_report&source=backtesting";
        let resp = match self.client.get(&url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("GET", path, "backtest report", None, &err.to_string())
                    .await;
                return Err(format!("OctoBot get_backtest_report request failed: {err}"));
            }
        };
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let text = resp.text().await.unwrap_or_default();
        let parsed = serde_json::from_str::<Value>(&text);

        if !status.is_success() {
            if backtest_report_is_pending_response(
                status,
                content_type.as_str(),
                text.as_str(),
                parsed.as_ref().ok(),
            ) {
                self.observe_success(
                    "GET",
                    path,
                    "backtest report",
                    &json!({
                        "status": status.as_u16(),
                        "content_type": content_type,
                        "mode": "pending_transient",
                        "reason": compact_error_excerpt(text.as_str(), 240),
                    }),
                )
                .await;
                return Ok(None);
            }
            let detail = parsed
                .as_ref()
                .map(Value::to_string)
                .unwrap_or_else(|_| compact_error_excerpt(text.as_str(), 240));
            self.observe_failure(
                "GET",
                path,
                "backtest report",
                Some(status.as_u16()),
                detail.as_str(),
            )
            .await;
            return Err(format!(
                "OctoBot get_backtest_report failed: HTTP {}: {}",
                status.as_u16(),
                detail
            ));
        }

        let body: Value = match parsed {
            Ok(body) => body,
            Err(err) => {
                if backtest_report_is_pending_response(
                    status,
                    content_type.as_str(),
                    text.as_str(),
                    None,
                ) {
                    self.observe_success(
                        "GET",
                        path,
                        "backtest report",
                        &json!({
                            "status": status.as_u16(),
                            "content_type": content_type,
                            "mode": "pending_non_json",
                            "reason": compact_error_excerpt(text.as_str(), 240),
                        }),
                    )
                    .await;
                    return Ok(None);
                }
                let message = format!("OctoBot get_backtest_report parse failed: {err}");
                self.observe_failure(
                    "GET",
                    path,
                    "backtest report",
                    Some(status.as_u16()),
                    &message,
                )
                .await;
                return Err(message);
            }
        };

        if backtest_report_is_pending_response(
            status,
            content_type.as_str(),
            text.as_str(),
            Some(&body),
        ) {
            self.observe_success(
                "GET",
                path,
                "backtest report",
                &json!({
                    "status": status.as_u16(),
                    "content_type": content_type,
                    "mode": "pending_payload",
                    "reason": compact_error_excerpt(text.as_str(), 240),
                }),
            )
            .await;
            return Ok(None);
        }
        self.observe_success("GET", path, "backtest report", &body)
            .await;

        // OctoBot returns `{}` when no report is ready.
        if body.as_object().map(|o| o.is_empty()).unwrap_or(false) {
            return Ok(None);
        }
        Ok(Some(parse_backtest_report(body)))
    }

    /// Get the latest backtesting run ID.
    ///
    /// Maps to: `GET /backtesting_run_id`
    pub async fn get_backtest_run_id(&self) -> Result<Option<u64>, String> {
        let url = format!("{}/backtesting_run_id", self.base_url);
        let path = "/backtesting_run_id";
        let resp = match self.client.get(&url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("GET", path, "backtest run id", None, &err.to_string())
                    .await;
                return Err(format!("OctoBot get_backtest_run_id request failed: {err}"));
            }
        };
        let status = resp.status();
        let body: Value = match resp.json().await {
            Ok(body) => body,
            Err(err) => {
                let message = format!("OctoBot get_backtest_run_id parse failed: {err}");
                self.observe_failure(
                    "GET",
                    path,
                    "backtest run id",
                    Some(status.as_u16()),
                    &message,
                )
                .await;
                return Err(message);
            }
        };
        if !status.is_success() {
            self.observe_failure(
                "GET",
                path,
                "backtest run id",
                Some(status.as_u16()),
                &body.to_string(),
            )
            .await;
            return Err(format!(
                "OctoBot get_backtest_run_id failed: HTTP {}",
                status.as_u16()
            ));
        }
        self.observe_success("GET", path, "backtest run id", &body)
            .await;
        Ok(body
            .get("backtesting_id")
            .and_then(Value::as_u64)
            .or_else(|| body.as_u64()))
    }

    /// List available `.data` files that can be used for backtesting.
    ///
    /// Maps to: `GET /backtesting?update_type=backtesting_data_files&source=backtesting`
    pub async fn list_backtest_data_files(&self) -> Result<Vec<String>, String> {
        let candidates = [
            ("/data_collector", "data collector page"),
            (
                "/backtesting?update_type=backtesting_data_files&source=backtesting",
                "backtest data files",
            ),
        ];
        let mut last_error = None;
        let mut saw_successful_endpoint = false;

        for (path, label) in candidates {
            match self.list_backtest_data_files_from_path(path, label).await {
                Ok(files) => {
                    saw_successful_endpoint = true;
                    if !files.is_empty() {
                        return Ok(files);
                    }
                }
                Err(err) => {
                    last_error = Some(err);
                }
            }
        }

        if saw_successful_endpoint {
            Ok(Vec::new())
        } else {
            Err(last_error
                .unwrap_or_else(|| "OctoBot list_backtest_data_files failed: no compatible endpoint responded successfully".to_string()))
        }
    }

    async fn list_backtest_data_files_from_path(
        &self,
        path: &str,
        label: &str,
    ) -> Result<Vec<String>, String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = match self.client.get(&url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                self.observe_failure("GET", path, label, None, &err.to_string())
                    .await;
                return Err(format!(
                    "OctoBot list_backtest_data_files request failed via {path}: {err}"
                ));
            }
        };
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            self.observe_failure("GET", path, label, Some(status.as_u16()), text.trim())
                .await;
            return Err(format!(
                "OctoBot list_backtest_data_files failed via {path}: HTTP {}",
                status.as_u16()
            ));
        }

        if let Ok(body) = serde_json::from_str::<Value>(&text) {
            self.observe_success("GET", path, label, &body).await;
            return Ok(extract_backtest_data_files_from_json(&body));
        }

        let files = extract_backtest_data_files_from_text(&text);
        self.observe_success(
            "GET",
            path,
            label,
            &json!({
                "status": status.as_u16(),
                "content_type": content_type,
                "files_discovered": files.len(),
                "mode": "text",
            }),
        )
        .await;
        Ok(files)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn backtest_report_is_pending_response(
    status: StatusCode,
    content_type: &str,
    raw_body: &str,
    parsed_body: Option<&Value>,
) -> bool {
    if parsed_body
        .and_then(Value::as_object)
        .is_some_and(|object| object.is_empty())
    {
        return true;
    }

    let lowered_content_type = content_type.to_ascii_lowercase();
    if body_has_backtest_portfolio_none_error(raw_body) {
        return true;
    }

    if status.is_success() && response_looks_like_html(raw_body, lowered_content_type.as_str()) {
        return true;
    }

    false
}

fn response_looks_like_html(raw_body: &str, lowered_content_type: &str) -> bool {
    if lowered_content_type.contains("text/html") {
        return true;
    }
    let trimmed = raw_body.trim_start();
    let lowered = trimmed.to_ascii_lowercase();
    lowered.starts_with("<!doctype html")
        || lowered.starts_with("<html")
        || lowered.contains("<body")
        || lowered.contains("webinterfaceerrorhandler")
}

fn body_has_backtest_portfolio_none_error(raw_body: &str) -> bool {
    let lowered = raw_body.to_ascii_lowercase();
    (lowered.contains("nonetype") && lowered.contains("portfolio"))
        || (lowered.contains("attributeerror") && lowered.contains("origin_portfolio"))
        || (lowered.contains("webinterfaceerrorhandler") && lowered.contains("portfolio"))
}

fn compact_error_excerpt(raw_body: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(16);
    let mut compact = raw_body
        .replace('\r', " ")
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if compact.is_empty() {
        return "empty response body".to_string();
    }
    if compact.chars().count() <= max_chars {
        return compact;
    }
    compact = compact.chars().take(max_chars).collect::<String>();
    format!("{compact}...")
}

fn parse_backtest_report(body: Value) -> BacktestRunReport {
    let report_obj = body.get("report").unwrap_or(&body);
    let bot_report = report_obj.get("bot_report").unwrap_or(&Value::Null);

    // profitability: {"exchange_name": pct}
    let profitability = extract_f64_map(bot_report.get("profitability"));
    let market_avg = extract_f64_map(bot_report.get("market_average_profitability"));

    let reference_market = bot_report
        .get("reference_market")
        .and_then(Value::as_str)
        .unwrap_or("USDT")
        .to_string();
    let trading_mode = bot_report
        .get("trading_mode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    // Portfolio values: try to sum all currency value_usd entries per exchange.
    let starting_portfolio = extract_portfolio_totals(bot_report.get("starting_portfolio"));
    let end_portfolio = extract_portfolio_totals(bot_report.get("end_portfolio"));

    // Symbols from chart_identifiers.
    let symbols = report_obj
        .get("chart_identifiers")
        .and_then(Value::as_array)
        .map(|ids| {
            ids.iter()
                .filter_map(|id| id.get("symbol").and_then(Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    // Trade count from trades array.
    let total_trades = body
        .get("trades")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);

    let errors_count = report_obj
        .get("errors_count")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    BacktestRunReport {
        profitability,
        market_average_profitability: market_avg,
        reference_market,
        trading_mode,
        starting_portfolio,
        end_portfolio,
        total_trades,
        symbols,
        errors_count,
        raw: body,
    }
}

fn extract_f64_map(value: Option<&Value>) -> std::collections::HashMap<String, f64> {
    let Some(obj) = value.and_then(Value::as_object) else {
        return std::collections::HashMap::new();
    };
    obj.iter()
        .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f)))
        .collect()
}

/// Extract total portfolio value per exchange from a portfolio object like:
/// `{"binance": {"BTC": 0.05, "USDT": 1200.0}}`.
/// Returns `{"binance": 1200.0 + BTC_value ...}` — here we just sum numeric values.
fn extract_portfolio_totals(value: Option<&Value>) -> std::collections::HashMap<String, f64> {
    let Some(obj) = value.and_then(Value::as_object) else {
        return std::collections::HashMap::new();
    };
    obj.iter()
        .filter_map(|(exchange, holdings)| {
            let total: f64 = holdings
                .as_object()?
                .values()
                .filter_map(Value::as_f64)
                .sum();
            Some((exchange.clone(), total))
        })
        .collect()
}

fn extract_backtest_data_files_from_json(body: &Value) -> Vec<String> {
    let mut files = Vec::new();
    collect_backtest_data_files(body, &mut files);
    dedupe_backtest_data_file_paths(files)
}

fn collect_backtest_data_files(value: &Value, output: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if is_backtest_data_file_path(text) {
                output.push(text.to_string());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_backtest_data_files(item, output);
            }
        }
        Value::Object(map) => {
            for value in map.values() {
                collect_backtest_data_files(value, output);
            }
        }
        _ => {}
    }
}

fn extract_backtest_data_files_from_text(text: &str) -> Vec<String> {
    static DATA_FILE_PATH_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\.data)($|["'<>,\s])"#)
            .expect("valid backtest data-file regex")
    });

    let files = DATA_FILE_PATH_RE
        .captures_iter(text)
        .filter_map(|caps| caps.get(1).map(|matched| matched.as_str().to_string()))
        .filter(|candidate| is_backtest_data_file_path(candidate))
        .collect::<Vec<_>>();
    dedupe_backtest_data_file_paths(files)
}

fn dedupe_backtest_data_file_paths(files: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut deduped = Vec::new();
    for file in files {
        let trimmed = file.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            deduped.push(trimmed.to_string());
        }
    }
    deduped
}

fn is_backtest_data_file_path(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.contains('<')
        || trimmed.contains('>')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('\\')
        || trimmed.contains("://")
        || trimmed.starts_with("//")
    {
        return false;
    }

    static SAFE_BACKTEST_DATA_FILE_PATH_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r"^/?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\.data$")
            .expect("valid safe backtest data-file path regex")
    });

    if !SAFE_BACKTEST_DATA_FILE_PATH_RE.is_match(trimmed) {
        return false;
    }

    // Reject CDN-like or URL host-like captures such as
    // `cdn.example.net/path/to/file.data`.
    if trimmed.contains('/') {
        let normalized = trimmed.trim_start_matches('/');
        let first_segment = normalized.split('/').next().unwrap_or_default();
        if first_segment.contains('.') {
            return false;
        }
    } else {
        // Plain `.data` names from OctoBot are collector artifacts. Reject
        // generic tokens (for example CDN host fragments like `cdn.data`).
        let lower = trimmed.to_ascii_lowercase();
        if !lower.contains("collector") && !lower.contains("backtest") {
            return false;
        }
    }

    true
}

fn parse_orders_array(body: &Value) -> Result<Vec<OctobotOrder>, String> {
    let arr = match body.as_array() {
        Some(a) => a,
        None => {
            // OctoBot sometimes returns `{"orders": [...]}`.
            if let Some(inner) = body.get("orders").and_then(Value::as_array) {
                return parse_orders_array(&Value::Array(inner.clone()));
            }
            return Ok(Vec::new());
        }
    };
    Ok(arr
        .iter()
        .filter_map(|entry| {
            let order_type = entry
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("market")
                .to_string();
            Some(OctobotOrder {
                id: entry.get("id").and_then(Value::as_str)?.to_string(),
                exchange: entry
                    .get("exchange")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                symbol: entry
                    .get("symbol")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                side: entry
                    .get("side")
                    .or_else(|| entry.get("order_side"))
                    .and_then(Value::as_str)
                    .or_else(|| infer_side(order_type.as_str()))
                    .unwrap_or("unknown")
                    .to_string(),
                order_type,
                amount: entry.get("amount").and_then(json_f64).unwrap_or(0.0),
                price: entry.get("price").and_then(Value::as_f64),
                status: entry
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                timestamp: entry
                    .get("timestamp")
                    .or_else(|| entry.get("time"))
                    .and_then(Value::as_f64),
            })
        })
        .collect())
}

fn parse_trades_array(body: &Value) -> Result<Vec<OctobotTrade>, String> {
    let arr = match body.as_array() {
        Some(a) => a,
        None => {
            if let Some(inner) = body.get("trades").and_then(Value::as_array) {
                return parse_trades_array(&Value::Array(inner.clone()));
            }
            return Ok(Vec::new());
        }
    };
    Ok(arr
        .iter()
        .filter_map(|entry| {
            let trade_type = entry.get("type").and_then(Value::as_str).unwrap_or("");
            Some(OctobotTrade {
                id: entry.get("id").and_then(Value::as_str).map(str::to_string),
                exchange: entry
                    .get("exchange")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                symbol: entry
                    .get("symbol")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                side: entry
                    .get("side")
                    .or_else(|| entry.get("order_side"))
                    .and_then(Value::as_str)
                    .or_else(|| infer_side(trade_type))
                    .unwrap_or("unknown")
                    .to_string(),
                amount: entry.get("amount").and_then(json_f64).unwrap_or(0.0),
                price: entry.get("price").and_then(json_f64).unwrap_or(0.0),
                cost: entry.get("cost").and_then(json_f64).unwrap_or(0.0),
                fee: entry
                    .get("fee")
                    .or_else(|| entry.get("fee_cost"))
                    .and_then(json_f64),
                timestamp: entry
                    .get("timestamp")
                    .or_else(|| entry.get("time"))
                    .and_then(json_f64),
            })
        })
        .collect())
}

fn infer_side(value: &str) -> Option<&'static str> {
    let lowered = value.to_ascii_lowercase();
    if lowered.contains("buy") {
        Some("buy")
    } else if lowered.contains("sell") {
        Some("sell")
    } else {
        None
    }
}

#[cfg(test)]
mod microstructure_tests {
    #[test]
    fn history_never_invents_times_compacts_rows_or_uses_unfinished_closes() {
        use serde_json::json;
        let frame = |times, closes| json!({"candles": {"time": times, "close": closes}});
        let parse = |body: serde_json::Value| {
            super::parse_graph_history_snapshots("binance", "BTC/USDT", "1h", &body)
        };
        assert!(parse(json!({"candles":{"close":[100,101]}})).is_empty());
        assert!(parse(frame(json!([1700000000]), json!([100, 101]))).is_empty());
        assert!(parse(frame(json!(["bad", ""]), json!([100, 101]))).is_empty());
        let rows = parse(frame(
            json!([1700000000, 1700003600000_u64, "1700007200"]),
            json!([100, "bad", 102]),
        ));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].price, 102.0);
        assert_eq!(rows[1].fetched_at, 1700010800.0);
        assert_eq!(
            rows[0].price_change_pct_24h, None,
            "short histories are not 24-hour moves"
        );
        let rows = parse(frame(json!([1700000000000_u64]), json!([100])));
        assert_eq!(rows[0].fetched_at, 1700003600.0);
        let future_open = super::current_unix_timestamp_f64() - 100.0;
        assert!(parse(frame(json!([future_open]), json!([100]))).is_empty());
        let invalid_ohlcv =
            json!({"candles":{"time":[1700000000,1700003600],"close":[100,102],"high":[101,null]}});
        assert_eq!(parse(invalid_ohlcv).len(), 1);
        assert_eq!(
            super::parse_dashboard_time_to_ts("2026-04-19 10:00:00"),
            super::parse_dashboard_time_to_ts("26-04-19 10:00:00")
        );
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn trade_parser_accepts_octobot_string_valued_history_rows() {
        let trades = parse_trades_array(&json!([{
            "amount": "412.0",
            "cost": "39.8404",
            "fee_cost": "0.000097",
            "exchange": "binance",
            "id": "trade-1",
            "price": "0.0967",
            "symbol": "DOGE/USDT",
            "time": 1680620258.831,
            "type": "BUY MARKET"
        }]))
        .expect("trade history row should parse");
        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].amount, 412.0);
        assert_eq!(trades[0].cost, 39.8404);
        assert_eq!(trades[0].fee, Some(0.000097));
        assert_eq!(trades[0].price, 0.0967);
        assert_eq!(trades[0].side, "buy");
        assert_eq!(trades[0].timestamp, Some(1680620258.831));
    }

    #[test]
    fn ticker_parser_accepts_string_numbers_and_microstructure_aliases() {
        let snapshot = parse_ticker_snapshot(
            "binance",
            "BTC/USDT",
            &json!({
                "data": {
                    "last": "60000.5",
                    "bidPrice": "60000.0",
                    "askPrice": "60001.0",
                    "bidDepthUsd": "250000",
                    "askDepthUsd": "200000",
                    "orderFlowImbalance": "1.4",
                    "tradeFlowImbalance": "-0.25",
                    "fundingRate": "0.0001",
                    "openInterest": "50000000",
                    "basisBps": "12.5",
                    "listingAgeDays": "900",
                    "quoteVolume": "1000000000",
                    "timestamp": "1750000000000"
                }
            }),
        );
        assert_eq!(snapshot.price, 60_000.5);
        assert_eq!(snapshot.microstructure.best_bid, Some(60_000.0));
        assert_eq!(snapshot.microstructure.best_ask, Some(60_001.0));
        assert_eq!(snapshot.microstructure.bid_depth_usd, Some(250_000.0));
        assert_eq!(snapshot.microstructure.ask_depth_usd, Some(200_000.0));
        assert_eq!(snapshot.microstructure.order_flow_imbalance, Some(1.0));
        assert_eq!(snapshot.microstructure.trade_flow_imbalance, Some(-0.25));
        assert_eq!(snapshot.microstructure.funding_rate, Some(0.0001));
        assert_eq!(snapshot.microstructure.open_interest, Some(50_000_000.0));
        assert_eq!(snapshot.microstructure.futures_basis_bps, Some(12.5));
        assert!(snapshot.spread_bps().is_some_and(|spread| spread > 0.0));
        assert_eq!(snapshot.executable_depth_usd(), Some(200_000.0));
    }

    #[test]
    fn enrichment_preserves_dashboard_data_and_adds_ticker_depth() {
        let dashboard = MarketSnapshot {
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            price: 3_000.0,
            price_change_pct_24h: Some(2.5),
            fetched_at: 100.0,
            ..MarketSnapshot::default()
        };
        let ticker = MarketSnapshot {
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            price: 3_001.0,
            microstructure: MarketMicrostructure {
                best_bid: Some(2_999.5),
                best_ask: Some(3_000.5),
                bid_depth_usd: Some(100_000.0),
                ask_depth_usd: Some(90_000.0),
                ..MarketMicrostructure::default()
            },
            ..MarketSnapshot::default()
        };
        let enriched = dashboard.enrich_with(ticker);
        assert_eq!(enriched.price, 3_000.0);
        assert_eq!(enriched.price_change_pct_24h, Some(2.5));
        assert_eq!(enriched.microstructure.best_bid, Some(2_999.5));
        assert_eq!(enriched.executable_depth_usd(), Some(90_000.0));
    }
}

#[cfg(test)]
mod trailing_day_tests {
    use super::*;
    use serde_json::json;

    const HOUR: f64 = 3_600.0;

    /// OctoBot's dashboard renders candle times as `%y-%m-%d %H:%M:%S`.
    fn dashboard_time(timestamp: f64) -> String {
        let seconds = timestamp as i64;
        let (days, second_of_day) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
        // Civil date from days since 1970-01-01 (Hinnant's algorithm).
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        format!(
            "{:02}-{:02}-{:02} {:02}:{:02}:{:02}",
            year % 100,
            month,
            day,
            second_of_day / 3_600,
            second_of_day % 3_600 / 60,
            second_of_day % 60
        )
    }

    /// Regression: the "24h" change and high were computed over the whole
    /// candle series, here 1,012 hours, instead of the trailing day.
    #[test]
    fn live_graph_24h_stats_use_only_the_trailing_day_of_a_multi_week_series() {
        let start = parse_dashboard_time_to_ts("26-10-17 00:00:00").unwrap();
        let count = 1_012;
        let reference_index = count - 25;
        let reference_close = 73_200.0;
        let closes = (0..count)
            .map(|index| {
                if index <= reference_index {
                    100_000.0
                        - (100_000.0 - reference_close) * index as f64 / reference_index as f64
                } else {
                    let progress = (index - reference_index) as f64 / 24.0;
                    reference_close * (1.0 - 0.0055 * progress)
                }
            })
            .collect::<Vec<f64>>();
        let mut highs = closes.iter().map(|close| close + 100.0).collect::<Vec<_>>();
        let mut lows = closes.iter().map(|close| close - 100.0).collect::<Vec<_>>();
        highs[10] = 126_000.0;
        lows[200] = 60_000.0;
        let volumes = (0..count)
            .map(|index| if index > reference_index { 2.0 } else { 50.0 })
            .collect::<Vec<_>>();
        let times = (0..count)
            .map(|index| dashboard_time(start + index as f64 * HOUR))
            .collect::<Vec<_>>();
        assert_eq!(times[0], "26-10-17 00:00:00");
        assert!(times[count - 1].starts_with("26-11-28"));
        let body = json!({"candles": {
            "time": times, "close": closes, "high": highs, "low": lows, "volume": volumes,
        }});

        let snapshot = parse_graph_snapshot("binance", "BTC/USDT", "1h", &body).unwrap();

        let price = closes[count - 1];
        assert_eq!(snapshot.price, price);
        let whole_series_change = (price - closes[0]) / closes[0] * 100.0;
        assert!((whole_series_change + 27.2).abs() < 0.01);
        let change = snapshot.price_change_pct_24h.unwrap();
        assert!((change + 0.55).abs() < 1e-9, "24h change was {change}");
        assert_eq!(snapshot.volume_24h, Some(48.0));
        assert_eq!(snapshot.high_24h, Some(closes[reference_index + 1] + 100.0));
        assert_eq!(snapshot.low_24h, Some(price - 100.0));
        // Quote volume values each in-day candle at its own close.
        let quote_volume = closes[reference_index + 1..]
            .iter()
            .map(|close| close * 2.0)
            .sum::<f64>();
        let reported = snapshot.microstructure.quote_volume_24h.unwrap();
        assert!((reported - quote_volume).abs() < 1e-6 * quote_volume);
        assert_eq!(snapshot.quote_volume_24h(), Some(reported));
    }

    /// Regression for the 1 Dec scorecards: `volume_24h` held 4,868 for BTC
    /// and 85.5 billion for SHIB. Both were base-asset units; only the quote
    /// figure ranks BTC as the more liquid market.
    #[test]
    fn quote_volume_is_comparable_across_symbols_and_missing_stays_missing() {
        let base_only = |symbol: &str, price: f64, base: f64| MarketSnapshot {
            symbol: symbol.to_string(),
            price,
            volume_24h: Some(base),
            ..MarketSnapshot::default()
        };
        let btc = base_only("BTC/USDT", 60_280.0, 4_868.0);
        let shib = base_only("SHIB/USDT", 0.000_003_7, 85_500_000_000.0);
        assert!(shib.volume_24h.unwrap() > btc.volume_24h.unwrap());
        assert!(btc.quote_volume_24h().unwrap() > shib.quote_volume_24h().unwrap());
        assert!((btc.quote_volume_24h().unwrap() - 4_868.0 * 60_280.0).abs() < 1e-3);

        let mut venue = btc.clone();
        venue.microstructure.quote_volume_24h = Some(289_305_747.1);
        assert_eq!(
            venue.quote_volume_24h(),
            Some(289_305_747.1),
            "an exact quote volume wins over the price conversion"
        );

        let missing = MarketSnapshot {
            price: 1.0,
            ..MarketSnapshot::default()
        };
        assert_eq!(missing.quote_volume_24h(), None);
        let unpriced = base_only("NEW/USDT", 0.0, 10.0);
        assert_eq!(unpriced.quote_volume_24h(), None);
    }

    #[test]
    fn live_graph_shorter_than_a_day_reports_no_24h_stats() {
        let body = json!({"candles": {
            "time": (0..10).map(|hour| 1_790_000_000.0 + hour as f64 * HOUR).collect::<Vec<_>>(),
            "close": (0..10).map(|hour| 100.0 + hour as f64).collect::<Vec<_>>(),
            "high": vec![120.0; 10],
            "low": vec![90.0; 10],
            "volume": vec![5.0; 10],
        }});
        let snapshot = parse_graph_snapshot("bitget", "SOL/USDT", "1h", &body).unwrap();
        assert_eq!(snapshot.price, 109.0);
        assert_eq!(snapshot.price_change_pct_24h, None);
        assert_eq!(snapshot.volume_24h, None);
        assert_eq!(snapshot.high_24h, None);
        assert_eq!(snapshot.low_24h, None);
    }

    #[test]
    fn live_graph_without_times_uses_the_watched_time_frame_spacing() {
        // 30 four-hour candles: the trailing day is the last six.
        let closes = (0..30).map(|index| 10.0 + index as f64).collect::<Vec<_>>();
        let volumes = (0..30).map(|index| index as f64).collect::<Vec<_>>();
        let body = json!({"candles": {"close": closes, "volume": volumes}});
        let four_hour = parse_graph_snapshot("binance", "ETH/USDT", "4h", &body).unwrap();
        assert_eq!(four_hour.price, 39.0);
        assert_eq!(
            four_hour.price_change_pct_24h,
            Some((39.0 - 33.0) / 33.0 * 100.0)
        );
        assert_eq!(four_hour.volume_24h, Some((24..30).sum::<i32>() as f64));
        assert_eq!(four_hour.high_24h, None, "no high column");

        let one_hour = parse_graph_snapshot("binance", "ETH/USDT", "1h", &body).unwrap();
        assert_eq!(
            one_hour.price_change_pct_24h,
            Some((39.0 - 15.0) / 15.0 * 100.0)
        );
        assert_eq!(one_hour.volume_24h, Some((6..30).sum::<i32>() as f64));

        let weekly = parse_graph_snapshot("binance", "ETH/USDT", "1w", &body).unwrap();
        assert_eq!(weekly.price, 39.0);
        assert_eq!(
            weekly.price_change_pct_24h, None,
            "a weekly candle has no 24h view"
        );
        assert_eq!(weekly.volume_24h, None);
    }

    #[test]
    fn live_graph_does_not_aggregate_incomplete_or_misaligned_columns() {
        let times = (0..26)
            .map(|hour| hour as f64 * HOUR + 1_790_000_000.0)
            .collect::<Vec<_>>();
        let closes = vec![100.0; 26];
        let mut volumes = vec![json!(1.0); 26];
        volumes[20] = Value::Null;
        let body = json!({"candles": {
            "time": times,
            "close": closes,
            "high": vec![101.0; 25],
            "low": vec![99.0; 26],
            "volume": volumes,
        }});
        let snapshot = parse_graph_snapshot("binance", "XRP/USDT", "1h", &body).unwrap();
        assert_eq!(snapshot.price_change_pct_24h, Some(0.0));
        assert_eq!(
            snapshot.volume_24h, None,
            "a null volume in the day is not zero"
        );
        assert_eq!(snapshot.high_24h, None, "misaligned high column is ignored");
        assert_eq!(snapshot.low_24h, Some(99.0));
    }

    #[test]
    fn history_rows_carry_trailing_day_aggregates_not_single_candles() {
        let opened = |index: usize| 1_790_000_000.0 + index as f64 * HOUR;
        let count = 30;
        let closes = (0..count)
            .map(|index| 100.0 + index as f64)
            .collect::<Vec<_>>();
        let highs = closes.iter().map(|close| close + 1.0).collect::<Vec<_>>();
        let lows = closes.iter().map(|close| close - 1.0).collect::<Vec<_>>();
        let volumes = (0..count)
            .map(|index| index as f64 + 1.0)
            .collect::<Vec<_>>();
        let body = json!({"candles": {
            "time": (0..count).map(opened).collect::<Vec<_>>(),
            "close": closes, "high": highs, "low": lows, "volume": volumes,
        }});
        let rows = parse_graph_history_snapshots("binance", "BTC/USDT", "1h", &body);
        assert_eq!(rows.len(), count);
        for row in &rows[..24] {
            assert_eq!(row.price_change_pct_24h, None);
            assert_eq!(row.volume_24h, None, "the first day has no full window");
            assert_eq!(row.high_24h, None);
            assert_eq!(row.low_24h, None);
        }
        // Row 24 closes 24h after row 0, so its day is candles 1..=24.
        let row = &rows[24];
        assert_eq!(row.price, 124.0);
        assert_eq!(
            row.price_change_pct_24h,
            Some((124.0 - 100.0) / 100.0 * 100.0)
        );
        assert_eq!(row.volume_24h, Some((2..=25).sum::<i32>() as f64));
        assert_eq!(row.high_24h, Some(125.0));
        assert_eq!(row.low_24h, Some(100.0));
        let last = rows.last().unwrap();
        assert_eq!(last.volume_24h, Some((7..=30).sum::<i32>() as f64));
        assert_eq!(last.low_24h, Some(105.0));
    }
}

#[cfg(test)]
mod limit_order_tests {
    use super::*;
    use wiremock::matchers::{body_partial_json, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn request() -> LimitOrderRequest {
        LimitOrderRequest {
            exchange: "bitget".into(),
            symbol: "SOL/USDT".into(),
            side: "buy".into(),
            quantity: 0.1,
            price: 70.5,
            post_only: true,
        }
    }

    #[test]
    fn limit_order_body_is_explicit_and_validated() {
        let body = limit_order_body(&request()).unwrap();
        assert_eq!(body["type"], "limit");
        assert_eq!(body["order_type"], "limit");
        assert_eq!(body["quantity"], 0.1);
        assert_eq!(body["price"], 70.5);
        assert_eq!(body["post_only"], true);
        assert!(
            body.get("amount_usd").is_none(),
            "a limit order is sized in the base asset"
        );
        for bad in [
            LimitOrderRequest {
                side: "hold".into(),
                ..request()
            },
            LimitOrderRequest {
                symbol: "SOLUSDT".into(),
                ..request()
            },
            LimitOrderRequest {
                symbol: "SOL/USDT&x=1".into(),
                ..request()
            },
            LimitOrderRequest {
                quantity: 0.0,
                ..request()
            },
            LimitOrderRequest {
                price: f64::NAN,
                ..request()
            },
        ] {
            assert!(matches!(
                limit_order_body(&bad),
                Err(LimitOrderError::Refused(_))
            ));
        }
    }

    #[test]
    fn limit_order_replies_separate_definite_and_uncertain_outcomes() {
        let ok = parse_limit_order_reply(
            StatusCode::OK,
            &json!({"id": "uuid-1", "order_id": "uuid-1", "exchange_order_id": "12345"}),
        )
        .unwrap();
        assert_eq!(ok.order_id, "uuid-1");
        assert_eq!(ok.exchange_order_id.as_deref(), Some("12345"));
        let accepted = parse_limit_order_reply(
            StatusCode::ACCEPTED,
            &json!({"id": "12345", "status": "accepted_unconfirmed"}),
        )
        .unwrap();
        assert_eq!(accepted.order_id, "12345");
        assert_eq!(accepted.status, "accepted_unconfirmed");
        assert!(matches!(
            parse_limit_order_reply(
                StatusCode::BAD_REQUEST,
                &json!({"reason": "below_exchange_minimum", "min_cost": 1.0})
            ),
            Err(LimitOrderError::BelowVenueMinimum(_))
        ));
        assert!(matches!(
            parse_limit_order_reply(
                StatusCode::UNPROCESSABLE_ENTITY,
                &json!({"reason": "post_only_would_take"})
            ),
            Err(LimitOrderError::Refused(_))
        ));
        assert!(matches!(
            parse_limit_order_reply(StatusCode::INTERNAL_SERVER_ERROR, &json!({"error": "boom"})),
            Err(LimitOrderError::Uncertain(_))
        ));
        assert!(matches!(
            parse_limit_order_reply(StatusCode::OK, &json!({"status": "submitted"})),
            Err(LimitOrderError::Uncertain(_))
        ));
    }

    #[test]
    fn order_status_and_cancel_replies_parse() {
        let report = parse_order_status_reply(
            StatusCode::OK,
            &json!({"id": "uuid-1", "exchange_order_id": "12345", "symbol": "SOL/USDT", "side": "buy",
                    "type": "limit", "status": "open", "octobot_status": "partially_filled",
                    "price": 70.5, "amount": 0.1, "filled": 0.04, "remaining": 0.06,
                    "average": 70.5, "cost": 2.82, "timestamp": 1796164260.0}),
        )
        .unwrap()
        .unwrap();
        assert_eq!(report.status, OrderLifecycle::Open);
        assert_eq!(report.filled, 0.04);
        assert_eq!(report.remaining, Some(0.06));
        let filled = parse_order_status_reply(
            StatusCode::OK,
            &json!({"id": "x", "status": "filled", "average": null}),
        )
        .unwrap()
        .unwrap();
        assert_eq!(filled.status, OrderLifecycle::Filled);
        assert_eq!(filled.average, None);
        assert_eq!(
            parse_order_status_reply(StatusCode::NOT_FOUND, &json!({"status": "not_found"}))
                .unwrap(),
            None
        );
        assert!(
            parse_order_status_reply(StatusCode::OK, &json!([{"id": "a"}])).is_err(),
            "old OctoBot lists orders"
        );

        assert_eq!(
            parse_cancel_reply(StatusCode::OK, &json!({"status": "cancelled"})).unwrap(),
            CancelOutcome::Cancelled
        );
        assert_eq!(
            parse_cancel_reply(StatusCode::ACCEPTED, &json!({})).unwrap(),
            CancelOutcome::Pending
        );
        assert_eq!(
            parse_cancel_reply(
                StatusCode::NOT_FOUND,
                &json!({"status": "not_found", "order_status": "filled"})
            )
            .unwrap(),
            CancelOutcome::NothingToCancel {
                order_status: OrderLifecycle::Filled
            }
        );
        assert!(
            parse_cancel_reply(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"status": "cancel_failed"})
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn the_client_rests_polls_and_cancels_one_limit_order() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_partial_json(
                json!({"type": "limit", "price": 70.5, "post_only": true}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"id": "uuid-1", "order_id": "uuid-1", "exchange_order_id": "777"}),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .and(query_param("action", "get_order"))
            .and(query_param("id", "uuid-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"id": "uuid-1", "status": "filled", "filled": 0.1, "average": 70.5}),
            ))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "cancel_order"))
            .and(body_partial_json(json!({"id": "uuid-1"})))
            .respond_with(
                ResponseTemplate::new(404)
                    .set_body_json(json!({"status": "not_found", "order_status": "filled"})),
            )
            .mount(&server)
            .await;
        let client = OctobotClient::new(&server.uri(), None, 5.0);
        let placed = client.place_limit_order(&request()).await.unwrap();
        assert_eq!(placed.order_id, "uuid-1");
        let status = client.get_order_status("uuid-1").await.unwrap().unwrap();
        assert_eq!(status.status, OrderLifecycle::Filled);
        assert_eq!(
            client.cancel_order_detailed("uuid-1").await.unwrap(),
            CancelOutcome::NothingToCancel {
                order_status: OrderLifecycle::Filled
            }
        );
        assert!(client.cancel_order("uuid-1").await.is_ok());
    }

    /// Bitget's public ZEC/USDT rules and the 10 USDT floor, served by `server`.
    async fn ruled_bitget_client(server: &MockServer) -> OctobotClient {
        use crate::trading::venue_order_rules::{
            VenueOrderRules, default_venue_min_order_cost_usd, fixtures::bitget_zec_symbols_payload,
        };
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/public/symbols"))
            .and(query_param("symbol", "ZECUSDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(bitget_zec_symbols_payload()))
            .mount(server)
            .await;
        OctobotClient::new(&server.uri(), None, 5.0).with_venue_order_rules(VenueOrderRules::new(
            true,
            &HashMap::from([("bitget".to_string(), server.uri())]),
            &default_venue_min_order_cost_usd(),
            5.0,
        ))
    }

    /// The maker grid's default 8 USDT level on bitget: below the 10 USDT
    /// minimum, so neither the limit buy nor a market sell of that size is
    /// sent; 12 USDT is.
    #[tokio::test]
    async fn orders_below_the_venue_minimum_are_never_sent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_partial_json(json!({"type": "limit"})))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"id": "uuid-2", "order_id": "uuid-2"})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let client = ruled_bitget_client(&server).await;
        let limit = |usd: f64| LimitOrderRequest {
            exchange: "bitget".into(),
            symbol: "ZEC/USDT".into(),
            side: "buy".into(),
            quantity: usd / 845.0,
            price: 845.0,
            post_only: true,
        };
        let Err(LimitOrderError::BelowVenueMinimum(rejection)) =
            client.place_limit_order(&limit(8.0)).await
        else {
            panic!("an 8 USDT limit buy must be held");
        };
        assert_eq!(rejection.checked_by.as_deref(), Some("gail"));
        assert_eq!(rejection.min_cost, Some(10.0));
        assert!((rejection.order_quantity.unwrap() - 0.009).abs() < 1e-12);
        let placed = client.place_limit_order(&limit(12.0)).await.unwrap();
        assert_eq!(placed.order_id, "uuid-2");

        let Err(OrderPlacementError::BelowVenueMinimum(rejection)) = client
            .place_order_at("bitget", "ZEC/USDT", "sell", 8.0, Some(845.0))
            .await
        else {
            panic!("an 8 USDT market sell must be held");
        };
        assert_eq!(rejection.checked_by.as_deref(), Some("gail"));
        // Without a price the cost alone is checked.
        assert!(matches!(
            client.place_order("bitget", "ZEC/USDT", "buy", 2.21).await,
            Err(OrderPlacementError::BelowVenueMinimum(_))
        ));
        // Only the 12 USDT limit order reached OctoBot (expect(1)).
        server.verify().await;
    }
}
