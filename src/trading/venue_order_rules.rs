//! The smallest order each venue accepts for a pair, read from the venues'
//! public APIs and a configured floor, and checked before any order leaves
//! Gail.
//!
//! OctoBot checks the venue minimum too (overlay patch 0050): an order below
//! it comes back as HTTP 422 with `reason: "below_exchange_minimum"`, and the
//! regime overlay then holds that order back until it is at the reported
//! minimum and 5 % larger than the refused one. That is only as good as the
//! minimum OctoBot reports. On 29 Dec 2026 the overlay tried to re-buy
//! $1.22 and then $2.21 of ZEC/USDT on Bitget. OctoBot rounded the $2.21
//! order down to 0.002 ZEC (Bitget's `quantityPrecision` for the pair is 3),
//! a cost of 1.69 USDT, and Bitget refused it with code 45110, "less than the
//! minimum amount 1 USDT". OctoBot reported Bitget's published minimum,
//! `min_cost` 1, so every larger re-entry counted as clearing it and was sent
//! again. The smallest ZEC buys that filled on Bitget that week were 0.02 and
//! 0.028 ZEC (about 17 and 24 USDT), and the account owner reports a 10 USDT
//! minimum.
//!
//! Gail therefore keeps its own view of each pair's minimum:
//!
//! * **Bitget** `GET /api/v2/spot/public/symbols?symbol=…`: `minTradeUSDT`
//!   (minimum cost), `minTradeAmount` (minimum quantity; `0` means none) and
//!   `quantityPrecision` (decimals of the quantity).
//! * **Binance** `GET /api/v3/exchangeInfo?symbol=…`: the `NOTIONAL` filter's
//!   `minNotional` (`MIN_NOTIONAL` on older listings), which binds market
//!   orders only when `applyMinToMarket` is true, and the `LOT_SIZE` filter's
//!   `minQty` and `stepSize`.
//! * A configured floor per venue (`trading.venue_min_order_cost_usd`) for a
//!   minimum the venue enforces but does not publish: 10 USDT on Bitget.
//!
//! The effective minimum cost is the largest of the published minimum cost,
//! the floor and the minimum quantity at the order's price. An order is held,
//! and OctoBot is never called, when its quantity rounded down to the venue's
//! step (as OctoBot and the venue truncate it) is zero or below the minimum
//! quantity, or when that quantity costs less than the effective minimum.
//!
//! Rules are read per pair when an order needs them and reused for an hour.
//! When a venue cannot be read, the last rules read are kept; with none, only
//! the floor applies. A missing rule never stops an order on its own. This
//! module reads public data only: it holds no credentials and places no
//! orders.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex as StdMutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use super::config::TradingConfig;
use super::octobot::VenueMinimumRejection;
use super::venue_tickers::venue_symbol_key;

/// Reuse one pair's rules for this long. Venues change them rarely.
pub const VENUE_ORDER_RULES_REFRESH_SECONDS: f64 = 3_600.0;

/// After a failed request for a pair, wait this long before asking again.
const VENUE_ORDER_RULES_RETRY_SECONDS: f64 = 120.0;

/// Upper bound on cached pairs; the least recently fetched is dropped.
const VENUE_ORDER_RULES_MAX_PAIRS: usize = 512;

/// Upper bound on remembered held orders (for logging each hold once).
const HELD_ORDERS_MAX: usize = 1_024;

/// Bitget's smallest accepted order cost in USDT. It publishes 1 USDT
/// (`minTradeUSDT`) for most pairs but refused a 1.69 USDT ZEC/USDT order on
/// 29 Dec 2026 (code 45110), its smallest ZEC fills that week cost about 17
/// and 24 USDT, and the account owner reports a 10 USDT minimum.
pub const BITGET_MIN_ORDER_COST_USD: f64 = 10.0;

/// Default `trading.venue_min_order_cost_usd`: Bitget only. Binance publishes
/// the minimum it enforces, so it needs no floor.
pub fn default_venue_min_order_cost_usd() -> HashMap<String, f64> {
    HashMap::from([("bitget".to_string(), BITGET_MIN_ORDER_COST_USD)])
}

/// Lower-case venue names; non-finite or non-positive floors are dropped.
pub fn normalize_venue_min_order_costs(floors: &HashMap<String, f64>) -> HashMap<String, f64> {
    floors
        .iter()
        .filter(|(_, floor)| floor.is_finite() && **floor > 0.0)
        .map(|(venue, floor)| (venue.trim().to_ascii_lowercase(), *floor))
        .filter(|(venue, _)| !venue.is_empty())
        .collect()
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn json_number(value: Option<&Value>) -> Option<f64> {
    let value = value?;
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse::<f64>().ok())
        .filter(|number| number.is_finite())
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite() && *number > 0.0)
}

fn max_of(left: Option<f64>, right: Option<f64>) -> Option<f64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.max(right)),
        (left, right) => left.or(right),
    }
}

/// A venue's published order rules for one pair.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VenueOrderRule {
    /// Smallest order cost in the quote currency (USDT for a `/USDT` pair).
    pub min_cost: Option<f64>,
    /// Whether `min_cost` binds market orders too (Binance's
    /// `applyMinToMarket`; always true on Bitget).
    pub min_cost_applies_to_market: bool,
    /// Smallest order quantity in the base asset.
    pub min_quantity: Option<f64>,
    /// Quantity increment: a quantity is truncated to a whole number of steps.
    pub quantity_step: Option<f64>,
}

/// `quantityPrecision` 3 -> step 0.001.
fn step_from_precision(precision: Option<f64>) -> Option<f64> {
    let precision = precision?;
    (precision.fract() == 0.0 && (0.0..=18.0).contains(&precision))
        .then(|| 10f64.powi(-(precision as i32)))
}

/// Parse Bitget `GET /api/v2/spot/public/symbols` (one pair or all), keyed
/// by the venue's symbol (`ZECUSDT`).
pub fn parse_bitget_order_rules(body: &Value) -> Result<HashMap<String, VenueOrderRule>, String> {
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "00000"
    {
        let message = body.get("msg").and_then(Value::as_str).unwrap_or_default();
        return Err(format!("bitget symbols response code {code} {message}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "bitget symbols response has no data array".to_string())?;
    Ok(rows
        .iter()
        .filter_map(|row| {
            let symbol = row.get("symbol")?.as_str()?.trim().to_ascii_uppercase();
            let rule = VenueOrderRule {
                min_cost: positive(json_number(row.get("minTradeUSDT"))),
                min_cost_applies_to_market: true,
                min_quantity: positive(json_number(row.get("minTradeAmount"))),
                quantity_step: step_from_precision(json_number(row.get("quantityPrecision"))),
            };
            Some((symbol, rule))
        })
        .collect())
}

/// Parse Binance `GET /api/v3/exchangeInfo` (one pair or several), keyed by
/// the venue's symbol (`ZECUSDT`).
pub fn parse_binance_order_rules(body: &Value) -> Result<HashMap<String, VenueOrderRule>, String> {
    if let Some(code) = body.get("code").and_then(Value::as_i64) {
        let message = body.get("msg").and_then(Value::as_str).unwrap_or_default();
        return Err(format!("binance exchangeInfo error {code} {message}"));
    }
    let rows = body
        .get("symbols")
        .and_then(Value::as_array)
        .ok_or_else(|| "binance exchangeInfo response has no symbols array".to_string())?;
    Ok(rows
        .iter()
        .filter_map(|row| {
            let symbol = row.get("symbol")?.as_str()?.trim().to_ascii_uppercase();
            let filters = row
                .get("filters")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let filter = |kind: &str| {
                filters
                    .iter()
                    .find(|filter| filter.get("filterType").and_then(Value::as_str) == Some(kind))
            };
            let notional = |filter: &Value, market_flag: &str| {
                (
                    positive(json_number(filter.get("minNotional"))),
                    filter
                        .get(market_flag)
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                )
            };
            let (min_cost, min_cost_applies_to_market) = filter("NOTIONAL")
                .map(|filter| notional(filter, "applyMinToMarket"))
                .or_else(|| filter("MIN_NOTIONAL").map(|filter| notional(filter, "applyToMarket")))
                .unwrap_or((None, true));
            let lot = filter("LOT_SIZE");
            let rule = VenueOrderRule {
                min_cost,
                min_cost_applies_to_market,
                min_quantity: positive(json_number(lot.and_then(|lot| lot.get("minQty")))),
                quantity_step: positive(json_number(lot.and_then(|lot| lot.get("stepSize")))),
            };
            Some((symbol, rule))
        })
        .collect())
}

/// `quantity` truncated to a whole number of `step`s, as OctoBot and the
/// venue truncate it. Without a step it is unchanged; a non-positive or
/// non-finite quantity is zero.
pub fn round_down_to_step(quantity: f64, step: Option<f64>) -> f64 {
    if !(quantity.is_finite() && quantity > 0.0) {
        return 0.0;
    }
    match step.filter(|step| step.is_finite() && *step > 0.0) {
        // The tolerance keeps 0.012 / 0.001 = 11.999... at 12 steps.
        Some(step) => ((quantity / step) + 1e-9).floor() * step,
        None => quantity,
    }
}

/// The minimum an order must meet on one venue pair.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct OrderMinimum {
    /// Largest of [`Self::published_min_cost`], [`Self::floor_min_cost`] and
    /// the minimum quantity at the order's price.
    pub min_cost: Option<f64>,
    pub min_quantity: Option<f64>,
    pub quantity_step: Option<f64>,
    /// The venue's published minimum cost, when it binds this order type.
    pub published_min_cost: Option<f64>,
    /// `trading.venue_min_order_cost_usd` for the venue.
    pub floor_min_cost: Option<f64>,
    /// Whether the venue's published rules for the pair were known.
    pub rules_known: bool,
}

/// Combine a pair's published rules (if known) with the venue floor at
/// `price`. `market_order` drops a published minimum cost that binds limit
/// orders only.
pub fn effective_minimum(
    rule: Option<&VenueOrderRule>,
    floor: Option<f64>,
    price: Option<f64>,
    market_order: bool,
) -> OrderMinimum {
    let published_min_cost = rule
        .filter(|rule| !market_order || rule.min_cost_applies_to_market)
        .and_then(|rule| positive(rule.min_cost));
    let min_quantity = rule.and_then(|rule| positive(rule.min_quantity));
    let quantity_cost = min_quantity
        .zip(positive(price))
        .map(|(quantity, price)| quantity * price);
    let floor_min_cost = positive(floor);
    OrderMinimum {
        min_cost: max_of(max_of(published_min_cost, floor_min_cost), quantity_cost),
        min_quantity,
        quantity_step: rule.and_then(|rule| positive(rule.quantity_step)),
        published_min_cost,
        floor_min_cost,
        rules_known: rule.is_some(),
    }
}

/// How an order is sized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrderSize {
    /// A market order in quote currency (OctoBot's `amount_usd`), at the
    /// reference price when one is known.
    Notional { amount_usd: f64, price: Option<f64> },
    /// A limit order: base quantity at the limit price.
    Limit { quantity: f64, price: f64 },
}

impl OrderSize {
    fn is_market(self) -> bool {
        matches!(self, Self::Notional { .. })
    }

    fn price(self) -> Option<f64> {
        match self {
            Self::Notional { price, .. } => positive(price),
            Self::Limit { price, .. } => positive(Some(price)),
        }
    }
}

/// The result of checking one order against an [`OrderMinimum`].
#[derive(Clone, Debug, PartialEq)]
pub struct OrderCheck {
    pub minimum: OrderMinimum,
    /// Quantity after rounding down to the venue's step; `None` for a market
    /// order without a price.
    pub quantity: Option<f64>,
    /// What that quantity costs at the price (the amount itself without one).
    pub cost: f64,
    /// Why the venue would refuse the order; `None` when it may be sent.
    pub shortfall: Option<String>,
    /// The first hold of this order key since it last passed or its minimum
    /// changed: log it then, and only at debug level afterwards.
    pub newly_held: bool,
}

/// Check one order against `minimum`. Pure; [`VenueOrderRules::check`] adds
/// the rules lookup and logging.
pub fn check_order(size: OrderSize, minimum: OrderMinimum) -> OrderCheck {
    let (quantity, cost) = match size {
        OrderSize::Notional { amount_usd, price } => match positive(price) {
            Some(price) => {
                let quantity = round_down_to_step(amount_usd / price, minimum.quantity_step);
                (Some(quantity), quantity * price)
            }
            None => (None, amount_usd),
        },
        OrderSize::Limit { quantity, price } => {
            let quantity = round_down_to_step(quantity, minimum.quantity_step);
            (Some(quantity), quantity * price)
        }
    };
    // A relative tolerance keeps an order exactly at the minimum acceptable.
    let below = |value: f64, min: f64| value < min * (1.0 - 1e-9);
    let shortfall = if !cost.is_finite() {
        Some("order cost is not finite".to_string())
    } else if quantity.is_some_and(|quantity| quantity <= 0.0) {
        Some(match minimum.quantity_step {
            Some(step) => format!("quantity rounds down to zero at the venue step {step}"),
            None => "quantity is zero".to_string(),
        })
    } else if let Some((quantity, min)) = quantity.zip(minimum.min_quantity)
        && below(quantity, min)
    {
        Some(format!("quantity {quantity} is below the minimum {min}"))
    } else if let Some(min) = minimum.min_cost
        && below(cost, min)
    {
        Some(format!("cost {cost:.4} is below the minimum {min:.4}"))
    } else {
        None
    };
    OrderCheck {
        minimum,
        quantity,
        cost,
        shortfall,
        newly_held: false,
    }
}

impl OrderCheck {
    /// The order as a below-minimum refusal, `checked_by: "gail"`, when the
    /// venue would refuse it. Callers treat it exactly like OctoBot's refusal:
    /// nothing was created and the same order would be refused again.
    pub fn rejection(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
    ) -> Option<VenueMinimumRejection> {
        let shortfall = self.shortfall.as_ref()?;
        let quantity = self
            .quantity
            .map(|quantity| format!("{quantity} at "))
            .unwrap_or_default();
        Some(VenueMinimumRejection {
            min_cost: self.minimum.min_cost,
            min_amount: self.minimum.min_quantity,
            order_quantity: self.quantity,
            order_cost: Some(self.cost),
            checked_by: Some("gail".to_string()),
            message: format!(
                "Gail held {side} order for {exchange} {symbol} ({quantity}cost {:.4}): {shortfall}; not sent to OctoBot",
                self.cost
            ),
        })
    }
}

/// Raise an OctoBot refusal's minimum to the venue rules' where they are
/// larger: the hold that follows must not let through an order the rules
/// already know the venue refuses.
pub fn merge_minimum(rejection: &mut VenueMinimumRejection, minimum: &OrderMinimum) {
    rejection.min_cost = max_of(rejection.min_cost, minimum.min_cost);
    rejection.min_amount = max_of(rejection.min_amount, minimum.min_quantity);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RulesApi {
    Binance,
    Bitget,
}

impl RulesApi {
    fn for_exchange(exchange: &str) -> Option<Self> {
        match exchange {
            "binance" => Some(Self::Binance),
            "bitget" => Some(Self::Bitget),
            _ => None,
        }
    }

    fn path(self, venue_symbol: &str) -> String {
        match self {
            Self::Binance => format!("/api/v3/exchangeInfo?symbol={venue_symbol}"),
            Self::Bitget => format!("/api/v2/spot/public/symbols?symbol={venue_symbol}"),
        }
    }

    fn parse(self, body: &Value) -> Result<HashMap<String, VenueOrderRule>, String> {
        match self {
            Self::Binance => parse_binance_order_rules(body),
            Self::Bitget => parse_bitget_order_rules(body),
        }
    }
}

#[derive(Default)]
struct RuleCacheEntry {
    /// Whether the venue has answered for this pair since startup.
    loaded: bool,
    /// Its rules; `None` when it answered without the pair.
    rule: Option<VenueOrderRule>,
    fetched_at: f64,
    retry_after: f64,
}

/// Cached per-pair venue order rules and the configured floors.
#[derive(Clone)]
pub struct VenueOrderRules {
    client: Client,
    endpoints: Arc<HashMap<String, (RulesApi, String)>>,
    floors: Arc<HashMap<String, f64>>,
    /// One lock per pair, so concurrent orders share a refresh.
    cache: Arc<StdMutex<HashMap<String, Arc<Mutex<RuleCacheEntry>>>>>,
    /// Held order keys and the minimum cost they were last logged with.
    held: Arc<StdMutex<HashMap<String, Option<u64>>>>,
}

impl VenueOrderRules {
    /// `endpoints` maps an OctoBot exchange name to the venue's public API
    /// base URL; venues without a parser are ignored, and none are read when
    /// `read_venue_apis` is false. `floors` apply either way.
    pub fn new(
        read_venue_apis: bool,
        endpoints: &HashMap<String, String>,
        floors: &HashMap<String, f64>,
        timeout_seconds: f64,
    ) -> Self {
        let endpoints = if read_venue_apis {
            endpoints
                .iter()
                .filter_map(|(exchange, base_url)| {
                    let exchange = exchange.trim().to_ascii_lowercase();
                    let api = RulesApi::for_exchange(&exchange)?;
                    let base_url = base_url.trim().trim_end_matches('/').to_string();
                    (!base_url.is_empty()).then_some((exchange, (api, base_url)))
                })
                .collect()
        } else {
            HashMap::new()
        };
        // An order waits for at most one rules request per pair and hour.
        let timeout = if timeout_seconds.is_finite() {
            timeout_seconds.clamp(1.0, 10.0)
        } else {
            5.0
        };
        let client = Client::builder()
            .timeout(Duration::from_secs_f64(timeout))
            .build()
            .unwrap_or_default();
        Self {
            client,
            endpoints: Arc::new(endpoints),
            floors: Arc::new(normalize_venue_min_order_costs(floors)),
            cache: Arc::new(StdMutex::new(HashMap::new())),
            held: Arc::new(StdMutex::new(HashMap::new())),
        }
    }

    /// The bridge's rules: `trading.venue_order_rules_enabled` venue reads
    /// from `trading.venue_ticker_endpoints`, and the configured floors.
    pub fn from_config(config: &TradingConfig) -> Self {
        Self::new(
            config.venue_order_rules_enabled,
            &config.venue_ticker_endpoints,
            &config.venue_min_order_cost_usd,
            config.venue_ticker_timeout_seconds,
        )
    }

    /// No venue reads and no floors: every order passes.
    pub fn disabled() -> Self {
        Self::new(false, &HashMap::new(), &HashMap::new(), 1.0)
    }

    pub fn supports(&self, exchange: &str) -> bool {
        self.endpoints
            .contains_key(&exchange.trim().to_ascii_lowercase())
    }

    /// The configured minimum order cost on `exchange`.
    pub fn floor(&self, exchange: &str) -> Option<f64> {
        self.floors
            .get(&exchange.trim().to_ascii_lowercase())
            .copied()
    }

    fn entry(&self, key: &str) -> Arc<Mutex<RuleCacheEntry>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !cache.contains_key(key) && cache.len() >= VENUE_ORDER_RULES_MAX_PAIRS {
            // Drop an entry nobody is refreshing right now; try_lock keeps
            // this non-blocking and a busy entry is kept.
            let victim = cache
                .iter()
                .filter_map(|(key, entry)| Some((key.clone(), entry.try_lock().ok()?.fetched_at)))
                .min_by(|left, right| left.1.total_cmp(&right.1))
                .map(|(key, _)| key);
            if let Some(victim) = victim {
                cache.remove(&victim);
            }
        }
        cache
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(RuleCacheEntry::default())))
            .clone()
    }

    /// The venue's published rules for `symbol` (`ZEC/USDT`), refreshed when
    /// older than [`VENUE_ORDER_RULES_REFRESH_SECONDS`]. A failed refresh
    /// keeps the last rules read. `None` for an unsupported venue or pair, or
    /// before the venue has answered once.
    pub async fn rule(&self, exchange: &str, symbol: &str) -> Option<VenueOrderRule> {
        let venue = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self.endpoints.get(&venue)?.clone();
        let pair = venue_symbol_key(symbol)?;
        let entry = self.entry(&format!("{venue}|{pair}"));
        let mut entry = entry.lock().await;
        let now = now_ts();
        let fresh = entry.loaded && now - entry.fetched_at < VENUE_ORDER_RULES_REFRESH_SECONDS;
        if fresh || now < entry.retry_after {
            return entry.rule.clone();
        }
        match self.fetch(api, &base_url, &pair).await {
            Ok(rule) => {
                debug!(exchange = %venue, %pair, ?rule, "trading: venue order rules refreshed");
                entry.loaded = true;
                entry.rule = rule;
                entry.fetched_at = now;
                entry.retry_after = 0.0;
            }
            Err(error) => {
                warn!(
                    exchange = %venue,
                    %pair,
                    %error,
                    known = entry.loaded,
                    "trading: venue order rules refresh failed; using the last rules read and the configured floor"
                );
                entry.retry_after = now + VENUE_ORDER_RULES_RETRY_SECONDS;
            }
        }
        entry.rule.clone()
    }

    async fn fetch(
        &self,
        api: RulesApi,
        base_url: &str,
        pair: &str,
    ) -> Result<Option<VenueOrderRule>, String> {
        let url = format!("{base_url}{}", api.path(pair));
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|error| format!("request failed: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("HTTP {status}"));
        }
        let body = response
            .json::<Value>()
            .await
            .map_err(|error| format!("invalid JSON: {error}"))?;
        Ok(api.parse(&body)?.remove(pair))
    }

    /// The minimum an order on `exchange` `symbol` must meet at `price`.
    pub async fn minimum(
        &self,
        exchange: &str,
        symbol: &str,
        price: Option<f64>,
        market_order: bool,
    ) -> OrderMinimum {
        let rule = self.rule(exchange, symbol).await;
        effective_minimum(rule.as_ref(), self.floor(exchange), price, market_order)
    }

    /// The check without its bookkeeping, for an order that will not be sent.
    pub async fn preview(&self, exchange: &str, symbol: &str, size: OrderSize) -> OrderCheck {
        let minimum = self
            .minimum(exchange, symbol, size.price(), size.is_market())
            .await;
        check_order(size, minimum)
    }

    /// Check an order before it is sent. A hold is logged at info level the
    /// first time for its exchange, pair and side (and again if its minimum
    /// changes); repeats are debug only, until an order for the key passes.
    pub async fn check(
        &self,
        exchange: &str,
        symbol: &str,
        side: &str,
        size: OrderSize,
    ) -> OrderCheck {
        let mut check = self.preview(exchange, symbol, size).await;
        let key = format!(
            "{}|{}|{}",
            exchange.trim().to_ascii_lowercase(),
            symbol.trim().to_ascii_uppercase(),
            side.trim().to_ascii_lowercase()
        );
        let mut held = self
            .held
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let Some(shortfall) = check.shortfall.as_ref() else {
            held.remove(&key);
            return check;
        };
        let logged_minimum = check.minimum.min_cost.map(f64::to_bits);
        if held.len() >= HELD_ORDERS_MAX && !held.contains_key(&key) {
            held.clear();
        }
        check.newly_held = held.insert(key, logged_minimum) != Some(logged_minimum);
        if check.newly_held {
            info!(
                exchange = %exchange,
                symbol = %symbol,
                side = %side,
                quantity = ?check.quantity,
                cost = check.cost,
                min_cost = ?check.minimum.min_cost,
                min_quantity = ?check.minimum.min_quantity,
                quantity_step = ?check.minimum.quantity_step,
                published_min_cost = ?check.minimum.published_min_cost,
                floor_min_cost = ?check.minimum.floor_min_cost,
                rules_known = check.minimum.rules_known,
                %shortfall,
                "trading: order held below the venue minimum order size; not sent to OctoBot"
            );
        } else {
            debug!(
                exchange = %exchange,
                symbol = %symbol,
                side = %side,
                cost = check.cost,
                min_cost = ?check.minimum.min_cost,
                "trading: order still below the venue minimum order size"
            );
        }
        check
    }
}

/// Real-shaped public venue payloads from 29 Dec 2026, shared with the
/// trading regression tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use serde_json::{Value, json};

    /// `GET /api/v2/spot/public/symbols?symbol=ZECUSDT` on Bitget, 29 Dec
    /// 2026 (complete).
    pub fn bitget_zec_symbols_payload() -> Value {
        json!({"code":"00000","msg":"success","requestTime":1798578275414_u64,"data":[
            {"symbol":"ZECUSDT","baseCoin":"ZEC","quoteCoin":"USDT","minTradeAmount":"0",
             "maxTradeAmount":"900000000000000000000","takerFeeRate":"0.002","makerFeeRate":"0.002",
             "pricePrecision":"2","quantityPrecision":"3","quotePrecision":"5","status":"online",
             "minTradeUSDT":"1","buyLimitPriceRatio":"0.02","sellLimitPriceRatio":"0.02",
             "areaSymbol":"no","orderQuantity":"200","openTime":"1764759600000","offTime":"",
             "maxLimitOrderValue":"20000000","maxMarketOrderValue":"1000000"}
        ]})
    }

    /// `GET /api/v3/exchangeInfo?symbol=ZECUSDT` on Binance, 29 Dec 2026
    /// (rate limits, order types and the 155 permission groups trimmed).
    pub fn binance_zec_exchange_info_payload() -> Value {
        json!({"timezone":"UTC","serverTime":1798578275691_u64,"exchangeFilters":[],"symbols":[
            {"symbol":"ZECUSDT","status":"TRADING","baseAsset":"ZEC","baseAssetPrecision":8,
             "quoteAsset":"USDT","quotePrecision":8,"quoteAssetPrecision":8,
             "isSpotTradingAllowed":true,"isMarginTradingAllowed":true,"filters":[
                {"filterType":"PRICE_FILTER","minPrice":"0.10000000","maxPrice":"100000.00000000","tickSize":"0.10000000"},
                {"filterType":"LOT_SIZE","minQty":"0.00100000","maxQty":"90000.00000000","stepSize":"0.00100000"},
                {"filterType":"ICEBERG_PARTS","limit":100},
                {"filterType":"MARKET_LOT_SIZE","minQty":"0.00000000","maxQty":"3431.00485833","stepSize":"0.00000000"},
                {"filterType":"TRAILING_DELTA","minTrailingAboveDelta":10,"maxTrailingAboveDelta":2000,"minTrailingBelowDelta":10,"maxTrailingBelowDelta":2000},
                {"filterType":"PERCENT_PRICE_BY_SIDE","bidMultiplierUp":"1.2","bidMultiplierDown":"0.5","askMultiplierUp":"2","askMultiplierDown":"0.8","avgPriceMins":5},
                {"filterType":"NOTIONAL","minNotional":"5.00000000","applyMinToMarket":true,"maxNotional":"9000000.00000000","applyMaxToMarket":false,"avgPriceMins":5},
                {"filterType":"MAX_NUM_ORDERS","maxNumOrders":200},
                {"filterType":"MAX_NUM_ORDER_LISTS","maxNumOrderLists":20},
                {"filterType":"MAX_NUM_ALGO_ORDERS","maxNumAlgoOrders":5},
                {"filterType":"MAX_NUM_ORDER_AMENDS","maxNumOrderAmends":10}
             ],"permissions":[],"permissionSets":[["SPOT","MARGIN"]],
             "defaultSelfTradePreventionMode":"EXPIRE_MAKER"}
        ]})
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{binance_zec_exchange_info_payload, bitget_zec_symbols_payload};
    use super::*;
    use serde_json::json;

    /// ZEC/USDT on 29 Dec 2026, about $845.
    const ZEC_PRICE: f64 = 845.0;

    fn bitget_zec() -> VenueOrderRule {
        parse_bitget_order_rules(&bitget_zec_symbols_payload())
            .unwrap()
            .remove("ZECUSDT")
            .unwrap()
    }

    fn bitget_zec_minimum(price: f64) -> OrderMinimum {
        effective_minimum(
            Some(&bitget_zec()),
            Some(BITGET_MIN_ORDER_COST_USD),
            Some(price),
            true,
        )
    }

    fn approx(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-9
    }

    #[test]
    fn bitget_rules_read_the_published_minimum_cost_and_quantity_precision() {
        let rule = bitget_zec();
        assert_eq!(rule.min_cost, Some(1.0), "minTradeUSDT");
        assert_eq!(rule.min_quantity, None, "minTradeAmount 0 means none");
        assert!(
            approx(rule.quantity_step.unwrap(), 0.001),
            "quantityPrecision 3"
        );
        assert!(rule.min_cost_applies_to_market);

        let error = parse_bitget_order_rules(
            &json!({"code":"40034","msg":"Parameter does not exist","data":null}),
        )
        .unwrap_err();
        assert!(error.contains("40034"), "{error}");
        assert!(parse_bitget_order_rules(&json!({"code":"00000"})).is_err());
    }

    #[test]
    fn binance_rules_read_notional_and_lot_size() {
        let rules = parse_binance_order_rules(&binance_zec_exchange_info_payload()).unwrap();
        let zec = &rules["ZECUSDT"];
        assert_eq!(zec.min_cost, Some(5.0), "NOTIONAL minNotional");
        assert!(zec.min_cost_applies_to_market, "applyMinToMarket");
        assert!(approx(zec.min_quantity.unwrap(), 0.001), "LOT_SIZE minQty");
        assert!(
            approx(zec.quantity_step.unwrap(), 0.001),
            "LOT_SIZE stepSize"
        );

        // The older MIN_NOTIONAL filter name and a minimum that binds limit
        // orders only.
        let rules = parse_binance_order_rules(&json!({"symbols":[
            {"symbol":"OLDUSDT","filters":[
                {"filterType":"MIN_NOTIONAL","minNotional":"10.00000000","applyToMarket":true,"avgPriceMins":5},
                {"filterType":"LOT_SIZE","minQty":"1.00000000","maxQty":"9000000.00000000","stepSize":"1.00000000"}]},
            {"symbol":"LIMUSDT","filters":[
                {"filterType":"NOTIONAL","minNotional":"5.00000000","applyMinToMarket":false}]},
            {"symbol":"BAREUSDT"}
        ]}))
        .unwrap();
        assert_eq!(rules["OLDUSDT"].min_cost, Some(10.0));
        assert_eq!(rules["OLDUSDT"].quantity_step, Some(1.0));
        assert!(!rules["LIMUSDT"].min_cost_applies_to_market);
        assert_eq!(rules["BAREUSDT"].min_cost, None);
        assert_eq!(rules["BAREUSDT"].quantity_step, None);

        let error =
            parse_binance_order_rules(&json!({"code":-1121,"msg":"Invalid symbol."})).unwrap_err();
        assert!(error.contains("-1121"), "{error}");
    }

    #[test]
    fn quantities_round_down_to_the_venue_step() {
        // $2.21 of ZEC at $845 is 0.002615 ZEC; Bitget takes 0.002.
        assert!(approx(
            round_down_to_step(2.21 / ZEC_PRICE, Some(0.001)),
            0.002
        ));
        assert!(
            approx(round_down_to_step(0.012, Some(0.001)), 0.012),
            "an exact multiple stays"
        );
        assert!(approx(round_down_to_step(0.0149, Some(0.001)), 0.014));
        assert_eq!(round_down_to_step(0.0009, Some(0.001)), 0.0);
        assert_eq!(round_down_to_step(7.5, Some(1.0)), 7.0);
        assert_eq!(
            round_down_to_step(0.0026, None),
            0.0026,
            "no step: unchanged"
        );
        assert_eq!(round_down_to_step(0.0026, Some(0.0)), 0.0026);
        assert_eq!(round_down_to_step(-1.0, Some(0.001)), 0.0);
        assert_eq!(round_down_to_step(f64::NAN, Some(0.001)), 0.0);
    }

    #[test]
    fn the_effective_minimum_is_the_largest_of_published_floor_and_quantity() {
        // Bitget ZEC: published 1, floor 10, no minimum quantity.
        let minimum = bitget_zec_minimum(ZEC_PRICE);
        assert_eq!(minimum.min_cost, Some(10.0));
        assert_eq!(minimum.published_min_cost, Some(1.0));
        assert_eq!(minimum.floor_min_cost, Some(10.0));
        assert!(minimum.rules_known);

        // Binance ZEC: published 5 beats 0.001 ZEC x $845 = $0.85; no floor.
        let binance = parse_binance_order_rules(&binance_zec_exchange_info_payload()).unwrap();
        let minimum = effective_minimum(Some(&binance["ZECUSDT"]), None, Some(ZEC_PRICE), true);
        assert_eq!(minimum.min_cost, Some(5.0));
        assert!(approx(minimum.min_quantity.unwrap(), 0.001));

        // A large minimum quantity at the price beats both.
        let lot = VenueOrderRule {
            min_cost: Some(5.0),
            min_cost_applies_to_market: true,
            min_quantity: Some(0.1),
            quantity_step: Some(0.001),
        };
        let minimum = effective_minimum(Some(&lot), Some(10.0), Some(ZEC_PRICE), true);
        assert!(approx(minimum.min_cost.unwrap(), 84.5));
        let unpriced = effective_minimum(Some(&lot), Some(10.0), None, true);
        assert_eq!(unpriced.min_cost, Some(10.0), "no price: no quantity cost");

        // A limit-only minimum does not bind a market order.
        let limit_only = VenueOrderRule {
            min_cost_applies_to_market: false,
            min_quantity: None,
            ..lot
        };
        assert_eq!(
            effective_minimum(Some(&limit_only), None, Some(1.0), true).min_cost,
            None
        );
        assert_eq!(
            effective_minimum(Some(&limit_only), None, Some(1.0), false).min_cost,
            Some(5.0)
        );

        // Rules unknown: the floor alone; nothing known: no minimum.
        let floor_only = effective_minimum(None, Some(10.0), Some(ZEC_PRICE), true);
        assert_eq!(floor_only.min_cost, Some(10.0));
        assert!(!floor_only.rules_known);
        assert_eq!(
            effective_minimum(None, None, Some(ZEC_PRICE), true),
            OrderMinimum::default()
        );
        assert_eq!(
            effective_minimum(None, Some(f64::NAN), None, true).min_cost,
            None
        );
    }

    /// Regression: on 29 Dec 2026 the overlay re-entry of $2.21 of ZEC/USDT
    /// became 0.002 ZEC (1.69 USDT) and Bitget refused it (45110).
    #[test]
    fn the_zec_reentry_of_29_dec_is_held_below_the_bitget_minimum() {
        let check = check_order(
            OrderSize::Notional {
                amount_usd: 2.21,
                price: Some(ZEC_PRICE),
            },
            bitget_zec_minimum(ZEC_PRICE),
        );
        assert!(approx(check.quantity.unwrap(), 0.002));
        assert!(approx(check.cost, 1.69), "{}", check.cost);
        assert!(check.shortfall.is_some());
        let rejection = check.rejection("bitget", "ZEC/USDT", "buy").unwrap();
        assert_eq!(rejection.min_cost, Some(10.0));
        assert_eq!(rejection.min_amount, None);
        assert_eq!(rejection.checked_by.as_deref(), Some("gail"));
        assert!(approx(rejection.order_quantity.unwrap(), 0.002));
        assert!(approx(rejection.order_cost.unwrap(), 1.69));
        assert!(
            rejection.message.contains("not sent to OctoBot"),
            "{}",
            rejection.message
        );

        // The $1.22 attempt rounds to 0.001 ZEC and is held too.
        let first = check_order(
            OrderSize::Notional {
                amount_usd: 1.22,
                price: Some(ZEC_PRICE),
            },
            bitget_zec_minimum(ZEC_PRICE),
        );
        assert!(approx(first.quantity.unwrap(), 0.001));
        assert!(first.shortfall.is_some());
    }

    #[test]
    fn an_order_at_the_minimum_after_rounding_passes() {
        // $12 at $845 is 0.0142 ZEC -> 0.014 ZEC = $11.83.
        let check = check_order(
            OrderSize::Notional {
                amount_usd: 12.0,
                price: Some(ZEC_PRICE),
            },
            bitget_zec_minimum(ZEC_PRICE),
        );
        assert!(approx(check.quantity.unwrap(), 0.014));
        assert_eq!(check.shortfall, None);
        assert_eq!(check.rejection("bitget", "ZEC/USDT", "buy"), None);

        // $10.05 rounds down to 0.011 ZEC = $9.30: below 10 after rounding.
        let rounded_below = check_order(
            OrderSize::Notional {
                amount_usd: 10.05,
                price: Some(ZEC_PRICE),
            },
            bitget_zec_minimum(ZEC_PRICE),
        );
        assert!(approx(rounded_below.quantity.unwrap(), 0.011));
        assert!(rounded_below.shortfall.is_some());

        // Exactly the minimum is accepted.
        let exact = check_order(
            OrderSize::Limit {
                quantity: 0.02,
                price: 500.0,
            },
            bitget_zec_minimum(500.0),
        );
        assert_eq!(exact.shortfall, None, "{exact:?}");

        // Without a price only the cost is checked.
        let unpriced = check_order(
            OrderSize::Notional {
                amount_usd: 9.99,
                price: None,
            },
            effective_minimum(None, Some(10.0), None, true),
        );
        assert_eq!(unpriced.quantity, None);
        assert!(unpriced.shortfall.is_some());
        let unpriced = check_order(
            OrderSize::Notional {
                amount_usd: 10.0,
                price: None,
            },
            effective_minimum(None, Some(10.0), None, true),
        );
        assert_eq!(unpriced.shortfall, None);
    }

    #[test]
    fn a_zero_or_too_small_quantity_is_held_whatever_the_cost() {
        let lot = VenueOrderRule {
            min_cost: None,
            min_cost_applies_to_market: true,
            min_quantity: Some(1.0),
            quantity_step: Some(1.0),
        };
        // 0.9 units round to zero.
        let zero = check_order(
            OrderSize::Limit {
                quantity: 0.9,
                price: 100.0,
            },
            effective_minimum(Some(&lot), None, Some(100.0), false),
        );
        assert_eq!(zero.quantity, Some(0.0));
        assert!(zero.shortfall.unwrap().contains("rounds down to zero"));

        let small = VenueOrderRule {
            min_quantity: Some(2.0),
            ..lot
        };
        let below = check_order(
            OrderSize::Limit {
                quantity: 1.5,
                price: 100.0,
            },
            effective_minimum(Some(&small), None, None, false),
        );
        assert_eq!(below.quantity, Some(1.0));
        assert!(below.shortfall.unwrap().contains("below the minimum 2"));
    }

    #[test]
    fn an_octobot_refusal_keeps_the_larger_minimum() {
        // OctoBot reports Bitget's published 1 USDT; the floor is 10.
        let mut rejection = VenueMinimumRejection {
            min_cost: Some(1.0),
            min_amount: None,
            checked_by: Some("exchange".into()),
            ..VenueMinimumRejection::default()
        };
        merge_minimum(&mut rejection, &bitget_zec_minimum(ZEC_PRICE));
        assert_eq!(rejection.min_cost, Some(10.0));
        assert_eq!(rejection.min_amount, None);
        assert_eq!(rejection.checked_by.as_deref(), Some("exchange"));

        // OctoBot's larger figures are kept.
        let mut larger = VenueMinimumRejection {
            min_cost: Some(25.0),
            min_amount: Some(0.01),
            ..VenueMinimumRejection::default()
        };
        let binance = parse_binance_order_rules(&binance_zec_exchange_info_payload()).unwrap();
        merge_minimum(
            &mut larger,
            &effective_minimum(Some(&binance["ZECUSDT"]), None, Some(ZEC_PRICE), true),
        );
        assert_eq!(larger.min_cost, Some(25.0));
        assert_eq!(larger.min_amount, Some(0.01));

        // Nothing known on either side stays unknown.
        let mut unknown = VenueMinimumRejection::default();
        merge_minimum(&mut unknown, &OrderMinimum::default());
        assert_eq!((unknown.min_cost, unknown.min_amount), (None, None));
    }

    #[test]
    fn floors_are_normalised_and_apply_without_venue_reads() {
        let floors = normalize_venue_min_order_costs(&HashMap::from([
            (" Bitget ".to_string(), 10.0),
            ("binance".to_string(), 0.0),
            ("kucoin".to_string(), f64::NAN),
        ]));
        assert_eq!(floors, HashMap::from([("bitget".to_string(), 10.0)]));
        assert_eq!(
            default_venue_min_order_cost_usd(),
            HashMap::from([("bitget".to_string(), 10.0)])
        );
        let rules = VenueOrderRules::new(
            false,
            &HashMap::from([("bitget".to_string(), "https://example.invalid".to_string())]),
            &default_venue_min_order_cost_usd(),
            5.0,
        );
        assert!(!rules.supports("bitget"), "venue reads are off");
        assert_eq!(rules.floor("BITGET"), Some(10.0));
        assert_eq!(rules.floor("binance"), None);
        assert!(!VenueOrderRules::disabled().supports("binance"));
        assert_eq!(VenueOrderRules::disabled().floor("bitget"), None);
    }

    #[tokio::test]
    async fn rules_are_read_once_per_refresh_and_holds_are_logged_once() {
        use wiremock::matchers::{method, path, query_param};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/public/symbols"))
            .and(query_param("symbol", "ZECUSDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(bitget_zec_symbols_payload()))
            .expect(1)
            .mount(&server)
            .await;
        let rules = VenueOrderRules::new(
            true,
            &HashMap::from([("bitget".to_string(), server.uri())]),
            &default_venue_min_order_cost_usd(),
            5.0,
        );
        let held = OrderSize::Notional {
            amount_usd: 2.21,
            price: Some(ZEC_PRICE),
        };
        let first = rules.check("bitget", "ZEC/USDT", "buy", held).await;
        assert!(first.minimum.rules_known);
        assert!(approx(first.minimum.quantity_step.unwrap(), 0.001));
        assert!(first.shortfall.is_some());
        assert!(first.newly_held, "the first hold is reported");
        let repeat = rules.check("bitget", "ZEC/USDT", "buy", held).await;
        assert!(repeat.shortfall.is_some());
        assert!(!repeat.newly_held, "a repeat is not reported again");
        let sell = rules.check("bitget", "ZEC/USDT", "sell", held).await;
        assert!(sell.newly_held, "another side is another order");

        let passing = OrderSize::Notional {
            amount_usd: 12.0,
            price: Some(ZEC_PRICE),
        };
        assert_eq!(
            rules
                .check("bitget", "ZEC/USDT", "buy", passing)
                .await
                .shortfall,
            None
        );
        let again = rules.check("bitget", "ZEC/USDT", "buy", held).await;
        assert!(
            again.newly_held,
            "reported again after an order went through"
        );
        // Every check above reused one request (expect(1)).
        server.verify().await;
    }

    #[tokio::test]
    async fn an_unreachable_venue_falls_back_to_the_floor_and_never_blocks_on_its_own() {
        // A reserved, unresolvable name: every request fails.
        let rules = VenueOrderRules::new(
            true,
            &HashMap::from([
                ("bitget".to_string(), "https://example.invalid".to_string()),
                ("binance".to_string(), "https://example.invalid".to_string()),
            ]),
            &default_venue_min_order_cost_usd(),
            1.0,
        );
        assert!(rules.supports("bitget"));
        let bitget = rules
            .check(
                "bitget",
                "ZEC/USDT",
                "buy",
                OrderSize::Notional {
                    amount_usd: 2.21,
                    price: Some(ZEC_PRICE),
                },
            )
            .await;
        assert!(!bitget.minimum.rules_known);
        assert_eq!(
            bitget.minimum.min_cost,
            Some(10.0),
            "the floor still applies"
        );
        assert!(bitget.shortfall.is_some());
        // Without rules or a floor nothing is known, so nothing is held.
        let binance = rules
            .check(
                "binance",
                "ZEC/USDT",
                "buy",
                OrderSize::Notional {
                    amount_usd: 2.21,
                    price: Some(ZEC_PRICE),
                },
            )
            .await;
        assert_eq!(binance.minimum, OrderMinimum::default());
        assert_eq!(binance.shortfall, None);
        // An unsupported venue or a derivative symbol has no rules either.
        assert_eq!(rules.rule("kucoin", "ZEC/USDT").await, None);
        assert_eq!(rules.rule("bitget", "ZEC/USDT:USDT").await, None);
    }
}
