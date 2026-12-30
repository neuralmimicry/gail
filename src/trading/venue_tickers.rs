//! Bulk rolling-24h tickers read from the venues' public market-data APIs.
//!
//! OctoBot is Gail's only order path, but it is a poor source of market-wide
//! statistics. Its `/api/market/ticker` route returns a mark price and nothing
//! else, and its dashboard graph carries 24h statistics only for the handful of
//! pairs OctoBot actively watches. On 1 Dec 2026 that left 24h change and volume
//! null for 11 of 20 discovery scorecards and every rotating-universe market,
//! and it left discovery no way to rank the listed universe by liquidity.
//!
//! One unauthenticated request per venue returns the rolling 24h statistics of
//! every pair. This module only reads public market data: it holds no
//! credentials and has no order path. It never supplies a price, spread or depth
//! to execution; OctoBot's mark price stays the reference price, and a ticker
//! whose last price disagrees with it is rejected as a different market.

use std::{
    cmp::Ordering,
    collections::HashMap,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use reqwest::Client;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::{debug, warn};

use super::octobot::MarketSnapshot;

/// A ticker older than this is not used. It is twice the longest refresh
/// interval, so one failed refresh does not blank every statistic, while a
/// venue that stopped updating a delisted pair is excluded.
pub const VENUE_TICKER_MAX_AGE_SECONDS: f64 = 600.0;

/// Largest accepted relative gap between the venue's last price and OctoBot's
/// mark price for the same pair. Spot venues and OctoBot normally agree to a
/// few basis points. A larger gap means the ticker belongs to a different
/// market (a symbol collision or relisting) or one side is stale, so its 24h
/// statistics must not be attributed to this pair.
pub const VENUE_TICKER_MAX_PRICE_DIVERGENCE: f64 = 0.05;

/// After a failed refresh, wait this long before asking the venue again.
const VENUE_TICKER_RETRY_SECONDS: f64 = 60.0;

/// Default largest plausible 24h quote volume of one pair, as a multiple of
/// the same venue's BTC/USDT quote volume (`trading.venue_max_quote_volume_btc_multiple`).
/// BTC/USDT is the most liquid crypto pair on every supported venue: on
/// 2 Dec 2026 no other non-stablecoin pair on Binance or Bitget exceeded its
/// quote volume (ETH/USDT came closest at 0.81x on Bitget; Binance's
/// USDC/USDT stablecoin pair reached 1.28x). On Bitget, 250 of the 3,093
/// tokenized-stock pairs reported more than 2x, up to 91x (RQQQ/USDT).
pub const DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE: f64 = 2.0;

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// Rolling 24h statistics of one venue pair, in the venue's own units.
#[derive(Clone, Debug, PartialEq)]
pub struct VenueTicker {
    pub last_price: f64,
    /// Percent, measured from the price 24h ago to the last price.
    pub price_change_pct_24h: Option<f64>,
    /// Base-asset units, the same unit as OHLCV candle volume.
    pub base_volume_24h: Option<f64>,
    /// Quote-currency units (USDT for a `/USDT` pair).
    pub quote_volume_24h: Option<f64>,
    pub high_24h: Option<f64>,
    pub low_24h: Option<f64>,
    /// Unix seconds of the venue's statistics window end.
    pub observed_at: f64,
}

/// Every pair's ticker from one venue response.
#[derive(Clone, Debug, Default)]
pub struct VenueTickerBook {
    pub fetched_at: f64,
    /// Keyed by the venue's concatenated symbol, e.g. `BTCUSDT`.
    tickers: HashMap<String, VenueTicker>,
}

impl VenueTickerBook {
    /// Look up a unified `BASE/QUOTE` symbol. Derivative symbols such as
    /// `BTC/USDT:USDT` never match a spot ticker.
    pub fn get(&self, symbol: &str) -> Option<&VenueTicker> {
        self.tickers.get(&venue_symbol_key(symbol)?)
    }

    /// Whether the venue trades `symbol`. A pair whose name cannot be matched
    /// to a venue symbol counts as listed.
    pub fn lists(&self, symbol: &str) -> bool {
        venue_symbol_key(symbol).is_none_or(|key| self.tickers.contains_key(&key))
    }

    pub fn len(&self) -> usize {
        self.tickers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tickers.is_empty()
    }

    /// The venue's BTC/USDT 24h quote volume, or BTC/USDC's when it lists no
    /// BTC/USDT: the scale against which other pairs' volume is judged.
    pub fn btc_quote_volume(&self) -> Option<f64> {
        ["BTC/USDT", "BTC/USDC"].iter().find_map(|symbol| {
            self.get(symbol)?
                .quote_volume_24h
                .filter(|volume| volume.is_finite() && *volume > 0.0)
        })
    }

    /// Largest plausible 24h quote volume on this venue: `multiple` times
    /// BTC's. `None` when the check is disabled (`multiple <= 0`) or the venue
    /// has no BTC reference, in which case no volume is rejected.
    pub fn quote_volume_cap(&self, multiple: f64) -> Option<f64> {
        if !(multiple.is_finite() && multiple > 0.0) {
            return None;
        }
        self.btc_quote_volume().map(|btc| btc * multiple)
    }

    #[cfg(test)]
    pub(crate) fn from_entries(
        fetched_at: f64,
        entries: impl IntoIterator<Item = (String, VenueTicker)>,
    ) -> Self {
        Self {
            fetched_at,
            tickers: entries
                .into_iter()
                .filter_map(|(symbol, ticker)| Some((venue_symbol_key(&symbol)?, ticker)))
                .collect(),
        }
    }
}

/// `BTC/USDT` -> `BTCUSDT`. Binance and Bitget spot APIs both name pairs this
/// way. Anything that is not a plain alphanumeric spot pair is rejected.
pub(crate) fn venue_symbol_key(symbol: &str) -> Option<String> {
    let (base, quote) = symbol.trim().split_once('/')?;
    let plain = |part: &str| !part.is_empty() && part.chars().all(|ch| ch.is_ascii_alphanumeric());
    (plain(base) && plain(quote)).then(|| format!("{base}{quote}").to_ascii_uppercase())
}

fn json_number(value: Option<&Value>) -> Option<f64> {
    let value = value?;
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse::<f64>().ok())
        .filter(|number| number.is_finite())
}

fn non_negative(value: Option<f64>) -> Option<f64> {
    value.filter(|number| *number >= 0.0)
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|number| *number > 0.0)
}

/// Venue timestamps are milliseconds.
fn millis_to_seconds(value: Option<f64>) -> Option<f64> {
    value
        .map(|millis| millis / 1_000.0)
        .filter(|seconds| *seconds > 0.0)
}

/// The change is computed from the 24h-ago price on every venue. Bitget's own
/// `change24h` is a ratio and Binance's `priceChangePercent` is a percent;
/// deriving both from open and last keeps one unit without relying on either.
fn change_pct(open: Option<f64>, last: f64) -> Option<f64> {
    positive(open).map(|open| (last - open) / open * 100.0)
}

fn build_ticker(
    last: Option<f64>,
    open: Option<f64>,
    base_volume: Option<f64>,
    quote_volume: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
    observed_at: Option<f64>,
) -> Option<VenueTicker> {
    let last_price = positive(last)?;
    Some(VenueTicker {
        last_price,
        price_change_pct_24h: change_pct(open, last_price),
        base_volume_24h: non_negative(base_volume),
        quote_volume_24h: non_negative(quote_volume),
        high_24h: positive(high),
        low_24h: positive(low),
        observed_at: observed_at?,
    })
}

/// Parse `GET /api/v3/ticker/24hr?type=MINI` (no symbol: every pair) from
/// Binance spot.
pub fn parse_binance_tickers(body: &Value, fetched_at: f64) -> Result<VenueTickerBook, String> {
    let rows = body
        .as_array()
        .ok_or_else(|| "binance ticker response is not an array".to_string())?;
    let tickers = rows
        .iter()
        .filter_map(|row| {
            let symbol = row.get("symbol")?.as_str()?.trim().to_ascii_uppercase();
            let ticker = build_ticker(
                json_number(row.get("lastPrice")),
                json_number(row.get("openPrice")),
                json_number(row.get("volume")),
                json_number(row.get("quoteVolume")),
                json_number(row.get("highPrice")),
                json_number(row.get("lowPrice")),
                millis_to_seconds(json_number(row.get("closeTime"))),
            )?;
            Some((symbol, ticker))
        })
        .collect();
    Ok(VenueTickerBook {
        fetched_at,
        tickers,
    })
}

/// Parse `GET /api/v2/spot/market/tickers` (no symbol: every pair) from Bitget.
pub fn parse_bitget_tickers(body: &Value, fetched_at: f64) -> Result<VenueTickerBook, String> {
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "00000"
    {
        return Err(format!("bitget ticker response code {code}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "bitget ticker response has no data array".to_string())?;
    let tickers = rows
        .iter()
        .filter_map(|row| {
            let symbol = row.get("symbol")?.as_str()?.trim().to_ascii_uppercase();
            let ticker = build_ticker(
                json_number(row.get("lastPr")),
                json_number(row.get("open")),
                json_number(row.get("baseVolume")),
                json_number(row.get("quoteVolume")),
                json_number(row.get("high24h")),
                json_number(row.get("low24h")),
                millis_to_seconds(json_number(row.get("ts"))),
            )?;
            Some((symbol, ticker))
        })
        .collect();
    Ok(VenueTickerBook {
        fetched_at,
        tickers,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VenueApi {
    Binance,
    Bitget,
}

impl VenueApi {
    fn for_exchange(exchange: &str) -> Option<Self> {
        match exchange.trim().to_ascii_lowercase().as_str() {
            "binance" => Some(Self::Binance),
            "bitget" => Some(Self::Bitget),
            _ => None,
        }
    }

    fn path(self) -> &'static str {
        match self {
            // MINI carries every field parsed here at about half the size.
            Self::Binance => "/api/v3/ticker/24hr?type=MINI",
            Self::Bitget => "/api/v2/spot/market/tickers",
        }
    }

    fn parse(self, body: &Value, fetched_at: f64) -> Result<VenueTickerBook, String> {
        match self {
            Self::Binance => parse_binance_tickers(body, fetched_at),
            Self::Bitget => parse_bitget_tickers(body, fetched_at),
        }
    }
}

/// Default public endpoints. Overridable per exchange in configuration.
pub fn default_venue_ticker_endpoints() -> HashMap<String, String> {
    HashMap::from([
        ("binance".to_string(), "https://api.binance.com".to_string()),
        ("bitget".to_string(), "https://api.bitget.com".to_string()),
    ])
}

/// Whether a quote volume is within `cap` (see
/// [`VenueTickerBook::quote_volume_cap`]); always true without a cap.
pub fn quote_volume_is_plausible(quote_volume: f64, cap: Option<f64>) -> bool {
    cap.is_none_or(|cap| quote_volume <= cap)
}

/// Why a ticker did or did not fill a snapshot's missing statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VenueEnrichment {
    Filled,
    /// Price statistics were filled, but the quote volume exceeded the venue's
    /// plausibility cap, so neither volume was copied.
    FilledWithoutVolume,
    /// The ticker is older than [`VENUE_TICKER_MAX_AGE_SECONDS`] or in the future.
    Stale,
    /// The ticker's last price is not this market's price, or the snapshot has
    /// no reference price to check it against.
    PriceMismatch,
}

/// Fill a snapshot's missing 24h statistics from a venue ticker.
///
/// Values OctoBot already supplied are kept; only gaps are filled, and missing
/// venue fields stay missing rather than becoming zero. The ticker is accepted
/// only when it is fresh and its last price agrees with OctoBot's price, so a
/// mismatched pair or old price cannot leak another market's statistics into
/// this row. Bid, ask and depth are deliberately not copied: they feed the
/// execution cost model, which stays on OctoBot data and its fallbacks.
/// A quote volume above `quote_volume_cap` is not copied (nor the base volume
/// it came with), so an implausible figure cannot inflate a liquidity score.
pub fn enrich_snapshot_with_ticker(
    snapshot: &mut MarketSnapshot,
    ticker: &VenueTicker,
    now: f64,
    quote_volume_cap: Option<f64>,
) -> VenueEnrichment {
    let age = now - ticker.observed_at;
    if !(-60.0..=VENUE_TICKER_MAX_AGE_SECONDS).contains(&age) {
        return VenueEnrichment::Stale;
    }
    if !(snapshot.price.is_finite() && snapshot.price > 0.0) {
        return VenueEnrichment::PriceMismatch;
    }
    // A NaN divergence fails this check too, so it is rejected.
    let divergence = (ticker.last_price / snapshot.price - 1.0).abs();
    if !matches!(
        divergence.partial_cmp(&VENUE_TICKER_MAX_PRICE_DIVERGENCE),
        Some(Ordering::Less | Ordering::Equal)
    ) {
        return VenueEnrichment::PriceMismatch;
    }
    snapshot.price_change_pct_24h = snapshot
        .price_change_pct_24h
        .or(ticker.price_change_pct_24h);
    snapshot.high_24h = snapshot.high_24h.or(ticker.high_24h);
    snapshot.low_24h = snapshot.low_24h.or(ticker.low_24h);
    let volume_plausible = ticker
        .quote_volume_24h
        .is_none_or(|volume| quote_volume_is_plausible(volume, quote_volume_cap));
    if !volume_plausible {
        return VenueEnrichment::FilledWithoutVolume;
    }
    snapshot.volume_24h = snapshot.volume_24h.or(ticker.base_volume_24h);
    snapshot.microstructure.quote_volume_24h = snapshot
        .microstructure
        .quote_volume_24h
        .or(ticker.quote_volume_24h);
    VenueEnrichment::Filled
}

/// Counts from one enrichment pass, logged so operators can see coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct VenueEnrichmentSummary {
    pub snapshots: usize,
    pub filled: usize,
    /// Filled rows whose venue quote volume exceeded the plausibility cap
    /// and was therefore not copied (also counted in `filled`).
    pub implausible_volume: usize,
    pub unsupported_venue: usize,
    /// The venue's ticker list could not be fetched (or is too old).
    pub venue_unavailable: usize,
    pub not_listed: usize,
    pub stale: usize,
    pub price_mismatch: usize,
}

#[derive(Default)]
struct VenueCacheEntry {
    book: Option<Arc<VenueTickerBook>>,
    retry_after: f64,
}

/// Cached, per-venue bulk ticker reader.
#[derive(Clone)]
pub struct VenueTickerClient {
    client: Client,
    endpoints: Arc<HashMap<String, (VenueApi, String)>>,
    ttl_seconds: f64,
    /// See [`DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE`]; `0` disables the check.
    max_quote_volume_btc_multiple: f64,
    /// One lock per venue: concurrent callers share a single refresh instead of
    /// each downloading the full ticker list.
    cache: Arc<HashMap<String, Arc<Mutex<VenueCacheEntry>>>>,
}

impl VenueTickerClient {
    /// `endpoints` maps an OctoBot exchange name to the venue API base URL.
    /// Exchanges without a supported public API are ignored.
    pub fn new(
        enabled: bool,
        endpoints: &HashMap<String, String>,
        ttl_seconds: f64,
        timeout_seconds: f64,
        max_quote_volume_btc_multiple: f64,
    ) -> Self {
        let endpoints = if enabled {
            endpoints
                .iter()
                .filter_map(|(exchange, base_url)| {
                    let exchange = exchange.trim().to_ascii_lowercase();
                    let api = VenueApi::for_exchange(&exchange)?;
                    let base_url = base_url.trim().trim_end_matches('/').to_string();
                    (!base_url.is_empty()).then_some((exchange, (api, base_url)))
                })
                .collect::<HashMap<_, _>>()
        } else {
            HashMap::new()
        };
        let cache = endpoints
            .keys()
            .map(|exchange| {
                (
                    exchange.clone(),
                    Arc::new(Mutex::new(VenueCacheEntry::default())),
                )
            })
            .collect();
        let client = Client::builder()
            .timeout(Duration::from_secs_f64(timeout_seconds.max(1.0)))
            .build()
            .unwrap_or_default();
        Self {
            client,
            endpoints: Arc::new(endpoints),
            ttl_seconds: ttl_seconds.max(1.0),
            max_quote_volume_btc_multiple,
            cache: Arc::new(cache),
        }
    }

    pub fn disabled() -> Self {
        Self::new(false, &HashMap::new(), 1.0, 1.0, 0.0)
    }

    pub fn supports(&self, exchange: &str) -> bool {
        self.endpoints
            .contains_key(&exchange.trim().to_ascii_lowercase())
    }

    /// Current ticker book for a venue, refreshed when older than the TTL.
    /// Returns `None` for an unsupported venue or when no fresh book exists.
    pub async fn book(&self, exchange: &str) -> Option<Arc<VenueTickerBook>> {
        let key = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self.endpoints.get(&key)?.clone();
        let entry = self.cache.get(&key)?.clone();
        let mut entry = entry.lock().await;
        let now = now_ts();
        let cached_age = entry.book.as_ref().map(|book| now - book.fetched_at);
        if cached_age.is_some_and(|age| age < self.ttl_seconds) || now < entry.retry_after {
            return entry
                .book
                .clone()
                .filter(|book| now - book.fetched_at <= VENUE_TICKER_MAX_AGE_SECONDS);
        }
        match self.fetch(api, &base_url).await {
            Ok(book) => {
                debug!(exchange = %key, tickers = book.len(), "trading: venue tickers refreshed");
                entry.book = Some(Arc::new(book));
                entry.retry_after = 0.0;
            }
            Err(error) => {
                warn!(exchange = %key, %error, "trading: venue ticker refresh failed");
                entry.retry_after = now + VENUE_TICKER_RETRY_SECONDS;
            }
        }
        entry
            .book
            .clone()
            .filter(|book| now - book.fetched_at <= VENUE_TICKER_MAX_AGE_SECONDS)
    }

    async fn fetch(&self, api: VenueApi, base_url: &str) -> Result<VenueTickerBook, String> {
        let url = format!("{base_url}{}", api.path());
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
        let book = api.parse(&body, now_ts())?;
        if book.is_empty() {
            return Err("response contained no usable tickers".to_string());
        }
        Ok(book)
    }

    /// Fill missing 24h statistics on every snapshot whose venue is supported.
    pub async fn enrich_snapshots(
        &self,
        snapshots: &mut [MarketSnapshot],
    ) -> VenueEnrichmentSummary {
        let mut summary = VenueEnrichmentSummary {
            snapshots: snapshots.len(),
            ..Default::default()
        };
        let mut books: HashMap<String, Option<Arc<VenueTickerBook>>> = HashMap::new();
        let now = now_ts();
        for snapshot in snapshots.iter_mut() {
            let exchange = snapshot.exchange.trim().to_ascii_lowercase();
            if !self.supports(&exchange) {
                summary.unsupported_venue += 1;
                continue;
            }
            if !books.contains_key(&exchange) {
                let book = self.book(&exchange).await;
                books.insert(exchange.clone(), book);
            }
            let Some(book) = books.get(&exchange).and_then(Option::as_ref) else {
                summary.venue_unavailable += 1;
                continue;
            };
            let Some(ticker) = book.get(&snapshot.symbol) else {
                summary.not_listed += 1;
                continue;
            };
            let cap = book.quote_volume_cap(self.max_quote_volume_btc_multiple);
            match enrich_snapshot_with_ticker(snapshot, ticker, now, cap) {
                VenueEnrichment::Filled => summary.filled += 1,
                VenueEnrichment::FilledWithoutVolume => {
                    summary.filled += 1;
                    summary.implausible_volume += 1;
                }
                VenueEnrichment::Stale => summary.stale += 1,
                VenueEnrichment::PriceMismatch => summary.price_mismatch += 1,
            }
        }
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn snapshot(symbol: &str, price: f64) -> MarketSnapshot {
        MarketSnapshot {
            exchange: "bitget".to_string(),
            symbol: symbol.to_string(),
            price,
            fetched_at: 1_000.0,
            ..Default::default()
        }
    }

    fn ticker(last_price: f64, observed_at: f64) -> VenueTicker {
        VenueTicker {
            last_price,
            price_change_pct_24h: Some(2.5),
            base_volume_24h: Some(4_787.7),
            quote_volume_24h: Some(289_305_747.1),
            high_24h: Some(61_493.17),
            low_24h: Some(58_662.76),
            observed_at,
        }
    }

    #[test]
    fn bitget_tickers_use_open_and_last_not_the_change_ratio() {
        // Shape and values from the public Bitget v2 response on 1 Dec 2026.
        let body = json!({"code": "00000", "msg": "success", "data": [
            {"open": "58745.79", "symbol": "BTCUSDT", "high24h": "61493.17", "low24h": "58662.76",
             "lastPr": "60289.08", "quoteVolume": "289305747.112469", "baseVolume": "4787.744591",
             "ts": "1796159708077", "change24h": "0.02627"},
            {"symbol": "DEADUSDT", "lastPr": "0", "open": "1", "ts": "1796159708077"}
        ]});
        let book = parse_bitget_tickers(&body, 1_796_159_710.0).unwrap();
        assert_eq!(book.len(), 1, "a zero last price is not a usable ticker");
        let btc = book.get("BTC/USDT").unwrap();
        let expected = (60_289.08 - 58_745.79) / 58_745.79 * 100.0;
        assert!((btc.price_change_pct_24h.unwrap() - expected).abs() < 1e-9);
        assert!(
            (btc.price_change_pct_24h.unwrap() - 2.627).abs() < 0.001,
            "the change is a percent, not Bitget's 0.026 ratio"
        );
        assert_eq!(btc.base_volume_24h, Some(4_787.744591));
        assert_eq!(btc.quote_volume_24h, Some(289_305_747.112469));
        assert!((btc.observed_at - 1_796_159_708.077).abs() < 1e-6);
        assert!(
            book.get("BTC/USDT:USDT").is_none(),
            "derivatives never match"
        );
    }

    #[test]
    fn binance_tickers_parse_every_pair_and_keep_missing_fields_missing() {
        let body = json!([
            {"symbol": "XRPUSDT", "openPrice": "0.93250000", "lastPrice": "0.95710000",
             "highPrice": "0.96420000", "lowPrice": "0.93040000", "volume": "79484774.3",
             "quoteVolume": "75640829.98", "closeTime": 1796159707313_u64},
            {"symbol": "NEWUSDT", "lastPrice": "1.5", "closeTime": 1796159707313_u64}
        ]);
        let book = parse_binance_tickers(&body, 1_796_159_710.0).unwrap();
        let xrp = book.get("xrp/usdt").unwrap();
        assert!((xrp.price_change_pct_24h.unwrap() - 2.638_069_705).abs() < 1e-6);
        assert_eq!(xrp.quote_volume_24h, Some(75_640_829.98));
        let new = book.get("NEW/USDT").unwrap();
        assert_eq!(new.price_change_pct_24h, None);
        assert_eq!(new.base_volume_24h, None);
        assert_eq!(
            new.quote_volume_24h, None,
            "missing volume is not zero volume"
        );
        assert!(parse_binance_tickers(&json!({"code": -1}), 0.0).is_err());
    }

    #[test]
    fn enrichment_fills_only_gaps_and_never_execution_inputs() {
        let mut row = snapshot("BTC/USDT", 60_280.0);
        row.price_change_pct_24h = Some(3.7);
        let outcome =
            enrich_snapshot_with_ticker(&mut row, &ticker(60_289.0, 1_000.0), 1_030.0, None);
        assert_eq!(outcome, VenueEnrichment::Filled);
        assert_eq!(
            row.price_change_pct_24h,
            Some(3.7),
            "OctoBot's value is kept"
        );
        assert_eq!(row.volume_24h, Some(4_787.7));
        assert_eq!(row.microstructure.quote_volume_24h, Some(289_305_747.1));
        assert_eq!(row.high_24h, Some(61_493.17));
        assert_eq!(
            row.price, 60_280.0,
            "OctoBot's mark price stays the reference"
        );
        assert_eq!(row.microstructure.best_bid, None);
        assert_eq!(row.microstructure.best_ask, None);
        assert_eq!(
            row.spread_bps(),
            None,
            "the cost model inputs are untouched"
        );
    }

    #[test]
    fn enrichment_rejects_a_mismatched_pair_or_an_old_price() {
        // A ticker priced 35 % away is another market or an old price; its
        // statistics must not be attributed to this pair.
        let mut row = snapshot("XRP/USDT", 0.95);
        let outcome = enrich_snapshot_with_ticker(&mut row, &ticker(1.47, 1_000.0), 1_030.0, None);
        assert_eq!(outcome, VenueEnrichment::PriceMismatch);
        assert_eq!(row.volume_24h, None);
        assert_eq!(row.price_change_pct_24h, None);

        let mut row = snapshot("BTC/USDT", 60_280.0);
        let outcome = enrich_snapshot_with_ticker(
            &mut row,
            &ticker(60_289.0, 1_000.0),
            1_000.0 + VENUE_TICKER_MAX_AGE_SECONDS + 1.0,
            None,
        );
        assert_eq!(outcome, VenueEnrichment::Stale);
        assert_eq!(row.microstructure.quote_volume_24h, None);

        let mut unpriced = snapshot("BTC/USDT", 0.0);
        assert_eq!(
            enrich_snapshot_with_ticker(&mut unpriced, &ticker(60_289.0, 1_000.0), 1_030.0, None),
            VenueEnrichment::PriceMismatch,
            "without a reference price the ticker cannot be checked"
        );
    }

    /// Regression: on 2 Dec 2026 Bitget reported $21.8 billion of 24h volume
    /// for its tokenized NVIDIA stock (rNVDA) against $0.26 billion for
    /// BTC/USDT. Such a figure must not reach a snapshot's liquidity inputs.
    #[test]
    fn enrichment_withholds_volume_above_the_btc_multiple_cap() {
        use crate::trading::venue_assets::fixtures::{DEC_2_NOW, bitget_tickers_payload};

        let book = parse_bitget_tickers(&bitget_tickers_payload(), DEC_2_NOW).unwrap();
        assert_eq!(book.btc_quote_volume(), Some(260_184_651.199971));
        let cap = book.quote_volume_cap(DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE);
        assert_eq!(cap, Some(2.0 * 260_184_651.199971));
        assert_eq!(book.quote_volume_cap(0.0), None, "0 disables the check");
        assert_eq!(book.quote_volume_cap(f64::NAN), None);

        let mut stock = MarketSnapshot {
            fetched_at: DEC_2_NOW,
            ..snapshot("RNVDA/USDT", 156.4)
        };
        let ticker = book.get("RNVDA/USDT").unwrap();
        assert_eq!(
            enrich_snapshot_with_ticker(&mut stock, ticker, DEC_2_NOW, cap),
            VenueEnrichment::FilledWithoutVolume
        );
        assert_eq!(stock.microstructure.quote_volume_24h, None);
        assert_eq!(stock.volume_24h, None, "the base volume is withheld too");
        assert!(
            stock.price_change_pct_24h.is_some(),
            "price statistics are still filled"
        );

        let mut eth = MarketSnapshot {
            fetched_at: DEC_2_NOW,
            ..snapshot("ETH/USDT", 1_663.0)
        };
        assert_eq!(
            enrich_snapshot_with_ticker(&mut eth, book.get("ETH/USDT").unwrap(), DEC_2_NOW, cap),
            VenueEnrichment::Filled
        );
        assert_eq!(eth.microstructure.quote_volume_24h, Some(211_369_697.345_8));
    }

    #[test]
    fn btc_reference_falls_back_to_usdc_and_is_optional() {
        let usdc_only = VenueTickerBook::from_entries(
            1_000.0,
            [("BTC/USDC".to_string(), ticker(60_000.0, 1_000.0))],
        );
        assert_eq!(usdc_only.btc_quote_volume(), Some(289_305_747.1));
        let no_btc = VenueTickerBook::from_entries(
            1_000.0,
            [("ETH/USDT".to_string(), ticker(1_600.0, 1_000.0))],
        );
        assert_eq!(no_btc.btc_quote_volume(), None);
        assert_eq!(
            no_btc.quote_volume_cap(DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE),
            None,
            "without a reference no volume is rejected"
        );
        assert!(quote_volume_is_plausible(9.0e12, None));
        assert!(!quote_volume_is_plausible(3.0, Some(2.0)));
    }

    #[tokio::test]
    async fn client_ignores_unsupported_venues_and_disabled_configuration() {
        let disabled = VenueTickerClient::disabled();
        assert!(!disabled.supports("binance"));
        assert!(disabled.book("binance").await.is_none());

        let client = VenueTickerClient::new(
            true,
            &HashMap::from([
                (
                    "Binance".to_string(),
                    "https://example.invalid/".to_string(),
                ),
                ("kucoin".to_string(), "https://example.invalid".to_string()),
            ]),
            120.0,
            1.0,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        assert!(client.supports("binance"));
        assert!(
            !client.supports("kucoin"),
            "no parser exists for this venue"
        );
        let mut rows = vec![MarketSnapshot {
            exchange: "kucoin".to_string(),
            ..snapshot("BTC/USDT", 1.0)
        }];
        let summary = client.enrich_snapshots(&mut rows).await;
        assert_eq!(summary.unsupported_venue, 1);
        assert_eq!(summary.filled, 0);

        // An unreachable venue is reported as unavailable, not as unlisted
        // pairs, and leaves the statistics missing.
        let mut rows = vec![MarketSnapshot {
            exchange: "binance".to_string(),
            ..snapshot("BTC/USDT", 60_280.0)
        }];
        let summary = client.enrich_snapshots(&mut rows).await;
        assert_eq!(summary.venue_unavailable, 1);
        assert_eq!(summary.not_listed, 0);
        assert_eq!(rows[0].price_change_pct_24h, None);
    }

    #[tokio::test]
    async fn client_fetches_once_per_ttl_and_enriches_from_a_live_book() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let close_time = (now_ts() * 1_000.0) as u64;
        Mock::given(method("GET"))
            .and(path("/api/v3/ticker/24hr"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "ADAUSDT", "openPrice": "0.14", "lastPrice": "0.147",
                 "volume": "86000000", "quoteVolume": "12600000", "closeTime": close_time}
            ])))
            .expect(1)
            .mount(&server)
            .await;
        let client = VenueTickerClient::new(
            true,
            &HashMap::from([("binance".to_string(), server.uri())]),
            120.0,
            5.0,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        let mut rows = vec![
            MarketSnapshot {
                exchange: "binance".to_string(),
                ..snapshot("ADA/USDT", 0.1471)
            },
            MarketSnapshot {
                exchange: "binance".to_string(),
                ..snapshot("UNLISTED/USDT", 1.0)
            },
        ];
        let summary = client.enrich_snapshots(&mut rows).await;
        assert_eq!(summary.filled, 1);
        assert_eq!(summary.not_listed, 1);
        assert_eq!(rows[0].microstructure.quote_volume_24h, Some(12_600_000.0));
        assert!((rows[0].price_change_pct_24h.unwrap() - 5.0).abs() < 1e-9);
        // A second pass inside the TTL reuses the cached book (expect(1) above).
        assert!(client.book("binance").await.is_some());
    }
}
