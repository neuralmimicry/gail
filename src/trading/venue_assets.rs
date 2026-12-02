//! Which listed spot assets Gail must never buy, from the venues' public
//! listing metadata and the configured denylist.
//!
//! Gail is a crypto spot trader. Bitget and Binance also list tokenized stocks
//! and ETFs as ordinary `/USDT` spot pairs, and OctoBot (ccxt) reports them in
//! the same upper-case `BASE/QUOTE` form as crypto: Bitget's `rNVDA` becomes
//! `RNVDA/USDT` and its 3x-leveraged semiconductor ETF `rSOXL` becomes
//! `RSOXL/USDT`, next to the crypto pair `RSR/USDT`. On 2 Dec 2026 the first
//! venue-ranked discovery review put six of them at the top (RSOXL, RAMD, RANT,
//! RMU, RAVGO, RNVDA), and quant-shadow targets had included Binance's
//! TQQQB/USDT. Neither the symbol nor the ticker distinguishes them from
//! crypto; each venue's listing metadata does:
//!
//! * **Bitget** `GET /api/v2/spot/public/symbols` keeps the venue's own case
//!   in `baseCoin` and flags region-restricted listings `areaSymbol: "yes"`.
//!   Every tokenized equity has a lower-case issuer prefix and that flag:
//!   `rNVDA`, `rSOXL`, and the pre-IPO `preSPCX` and `preOPAI`, 3,093 of the
//!   3,657 pairs on 2 Dec 2026. The flag alone is not enough, because it also
//!   marks the crypto coins PI and SOPH, the USDGO stablecoin and fiat pairs,
//!   and no crypto base has a lower-case letter.
//! * **Binance** has no asset class in `/api/v3/exchangeInfo`. Its public
//!   product listing (`GET /bapi/asset/v2/public/asset-service/product/get-products`
//!   on www.binance.com) tags every tokenized stock or ETF `bStocks`: `NVDAB`
//!   ("NVIDIA (bStocks)"), `TQQQB` ("ProShares UltraPro QQQ (bStocks)"), 122
//!   pairs on 2 Dec 2026. These are exactly the pairs in exchangeInfo's
//!   `TRD_GRP_261` permission group, but that group ID is undocumented.
//!   The `*B` suffix is not a usable pattern: BNB, ARB and SHIB end in B too.
//!
//! A venue that publishes this metadata fails closed: until its listing has
//! loaded once since startup, nothing on that venue may be bought. The last
//! good listing is then kept, so a later failed refresh never re-opens it.
//! Venues without a metadata parser are governed by the denylist and the
//! leveraged-token rule alone.
//!
//! This module reads public listing metadata only. It holds no credentials and
//! has no order path.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use futures::future::join_all;
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::{debug, warn};

/// Listings change a few times a day at most; refresh this often.
pub const VENUE_ASSET_REFRESH_SECONDS: f64 = 3_600.0;

/// After a failed refresh, wait this long before asking the venue again.
const VENUE_ASSET_RETRY_SECONDS: f64 = 120.0;

/// Binance product tag of its tokenized stocks and ETFs.
pub const BINANCE_TOKENIZED_EQUITY_TAG: &str = "bStocks";

/// Most base assets accepted in `trading.excluded_base_assets`.
pub const MAX_EXCLUDED_BASE_ASSETS: usize = 2_000;

/// Longest base-asset code accepted in `trading.excluded_base_assets`.
const MAX_BASE_ASSET_LEN: usize = 32;

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// Why a base asset must not be bought.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetExclusionReason {
    /// Listed in `trading.excluded_base_assets`.
    Denylisted,
    /// The venue's listing metadata marks it as a tokenized stock or ETF.
    TokenizedEquity,
    /// A leveraged or inverse token (`BTC3L`, `ETH5S`, `*BULL`, `*BEAR`,
    /// `*DOWN`, and `*UP` when its `*DOWN` twin is listed).
    LeveragedToken,
    /// The venue publishes asset-class metadata, but none has loaded since
    /// startup, so its stocks cannot be told apart from its crypto.
    VenueMetadataUnavailable,
}

impl AssetExclusionReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Denylisted => "denylisted",
            Self::TokenizedEquity => "tokenized_equity",
            Self::LeveragedToken => "leveraged_token",
            Self::VenueMetadataUnavailable => "venue_metadata_unavailable",
        }
    }
}

impl fmt::Display for AssetExclusionReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Excluded markets by reason, logged where a universe is filtered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ExclusionCounts {
    pub denylisted: usize,
    pub tokenized_equity: usize,
    pub leveraged_token: usize,
    pub venue_metadata_unavailable: usize,
}

impl ExclusionCounts {
    pub fn record(&mut self, reason: AssetExclusionReason) {
        match reason {
            AssetExclusionReason::Denylisted => self.denylisted += 1,
            AssetExclusionReason::TokenizedEquity => self.tokenized_equity += 1,
            AssetExclusionReason::LeveragedToken => self.leveraged_token += 1,
            AssetExclusionReason::VenueMetadataUnavailable => {
                self.venue_metadata_unavailable += 1;
            }
        }
    }

    pub fn total(&self) -> usize {
        self.denylisted
            + self.tokenized_equity
            + self.leveraged_token
            + self.venue_metadata_unavailable
    }
}

/// Normalise `trading.excluded_base_assets`: trimmed, upper-case, unique,
/// alphanumeric base-asset codes. Returns the accepted list and the rejected
/// entries. A pair such as `RNVDA/USDT` is rejected rather than reduced to its
/// base, because the list names assets on every venue and quote.
pub fn normalize_excluded_base_assets(entries: &[String]) -> (Vec<String>, Vec<String>) {
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    let mut seen = HashSet::new();
    for entry in entries {
        let asset = entry.trim().to_ascii_uppercase();
        if asset.is_empty() {
            continue;
        }
        let valid =
            asset.len() <= MAX_BASE_ASSET_LEN && asset.chars().all(|ch| ch.is_ascii_alphanumeric());
        if !valid || accepted.len() >= MAX_EXCLUDED_BASE_ASSETS {
            rejected.push(entry.trim().to_string());
            continue;
        }
        if seen.insert(asset.clone()) {
            accepted.push(asset);
        }
    }
    (accepted, rejected)
}

/// One venue's listing metadata, by upper-case base asset (OctoBot's form).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VenueAssetBook {
    pub fetched_at: f64,
    /// Every base asset the venue lists.
    pub listed_bases: HashSet<String>,
    /// Bases the venue marks as tokenized stocks or ETFs.
    pub tokenized_equity_bases: HashSet<String>,
}

impl VenueAssetBook {
    fn insert(&mut self, base: &str, tokenized_equity: bool) {
        let base = base.trim().to_ascii_uppercase();
        if base.is_empty() {
            return;
        }
        if tokenized_equity {
            self.tokenized_equity_bases.insert(base.clone());
        }
        self.listed_bases.insert(base);
    }
}

/// Parse Bitget `GET /api/v2/spot/public/symbols` (every spot pair).
///
/// A pair is a tokenized equity when `areaSymbol` is `"yes"` and its
/// case-preserved `baseCoin` contains a lower-case letter (`rNVDA`,
/// `preSPCX`). See the module documentation for the evidence.
pub fn parse_bitget_symbols(body: &Value, fetched_at: f64) -> Result<VenueAssetBook, String> {
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "00000"
    {
        return Err(format!("bitget symbols response code {code}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "bitget symbols response has no data array".to_string())?;
    let mut book = VenueAssetBook {
        fetched_at,
        ..Default::default()
    };
    for row in rows {
        let Some(base) = row.get("baseCoin").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        let area_listing = row
            .get("areaSymbol")
            .and_then(Value::as_str)
            .is_some_and(|flag| flag.trim().eq_ignore_ascii_case("yes"));
        let issuer_prefixed = base.chars().any(|ch| ch.is_ascii_lowercase());
        book.insert(base, area_listing && issuer_prefixed);
    }
    if book.listed_bases.is_empty() {
        return Err("bitget symbols response listed no pairs".to_string());
    }
    Ok(book)
}

/// Parse Binance's public product listing,
/// `GET /bapi/asset/v2/public/asset-service/product/get-products`.
///
/// A base is a tokenized equity when any of its products carries the
/// [`BINANCE_TOKENIZED_EQUITY_TAG`] tag.
pub fn parse_binance_products(body: &Value, fetched_at: f64) -> Result<VenueAssetBook, String> {
    if body.get("success").and_then(Value::as_bool) == Some(false) {
        return Err("binance products response reported failure".to_string());
    }
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "000000"
    {
        return Err(format!("binance products response code {code}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "binance products response has no data array".to_string())?;
    let mut book = VenueAssetBook {
        fetched_at,
        ..Default::default()
    };
    for row in rows {
        let Some(base) = row.get("b").and_then(Value::as_str) else {
            continue;
        };
        let tokenized_equity = row
            .get("tags")
            .and_then(Value::as_array)
            .is_some_and(|tags| {
                tags.iter().filter_map(Value::as_str).any(|tag| {
                    tag.trim()
                        .eq_ignore_ascii_case(BINANCE_TOKENIZED_EQUITY_TAG)
                })
            });
        book.insert(base, tokenized_equity);
    }
    if book.listed_bases.is_empty() {
        return Err("binance products response listed no products".to_string());
    }
    Ok(book)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VenueAssetApi {
    Binance,
    Bitget,
}

impl VenueAssetApi {
    fn for_exchange(exchange: &str) -> Option<Self> {
        match exchange.trim().to_ascii_lowercase().as_str() {
            "binance" => Some(Self::Binance),
            "bitget" => Some(Self::Bitget),
            _ => None,
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::Binance => "/bapi/asset/v2/public/asset-service/product/get-products",
            Self::Bitget => "/api/v2/spot/public/symbols",
        }
    }

    fn parse(self, body: &Value, fetched_at: f64) -> Result<VenueAssetBook, String> {
        match self {
            Self::Binance => parse_binance_products(body, fetched_at),
            Self::Bitget => parse_bitget_symbols(body, fetched_at),
        }
    }
}

/// Default public listing endpoints. Binance's product listing is served from
/// www.binance.com, not the api.binance.com market-data host.
pub fn default_venue_asset_endpoints() -> HashMap<String, String> {
    HashMap::from([
        ("binance".to_string(), "https://www.binance.com".to_string()),
        ("bitget".to_string(), "https://api.bitget.com".to_string()),
    ])
}

/// Assets no path may buy, for one evaluation or review.
#[derive(Clone, Debug, Default)]
pub struct AssetExclusions {
    denylist: HashSet<String>,
    /// Union over venues: a base a venue lists as an equity is never crypto
    /// elsewhere (no collision on 2 Dec 2026), and the union also covers an
    /// execution rerouted to another venue.
    tokenized_equity_bases: HashSet<String>,
    /// Union of every venue listing, for the `*UP`/`*DOWN` twin rule.
    listed_bases: HashSet<String>,
    /// Tokenized-equity bases per venue whose metadata loaded.
    loaded_venues: BTreeMap<String, usize>,
    unavailable_venues: BTreeSet<String>,
}

/// Logged view of [`AssetExclusions`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AssetExclusionSummary {
    pub denylisted_assets: usize,
    /// Tokenized-equity bases per venue whose listing metadata loaded.
    pub tokenized_equity_assets: BTreeMap<String, usize>,
    /// Venues where nothing may be bought until their metadata loads.
    pub unavailable_venues: Vec<String>,
}

impl AssetExclusions {
    /// The configured denylist and the leveraged-token rule, without venue
    /// metadata.
    pub fn from_denylist(denylist: &[String]) -> Self {
        let (accepted, _) = normalize_excluded_base_assets(denylist);
        Self {
            denylist: accepted.into_iter().collect(),
            ..Default::default()
        }
    }

    pub fn add_venue_book(&mut self, venue: &str, book: &VenueAssetBook) {
        let venue = venue.trim().to_ascii_lowercase();
        self.tokenized_equity_bases
            .extend(book.tokenized_equity_bases.iter().cloned());
        self.listed_bases.extend(book.listed_bases.iter().cloned());
        self.unavailable_venues.remove(&venue);
        self.loaded_venues
            .insert(venue, book.tokenized_equity_bases.len());
    }

    pub fn mark_venue_unavailable(&mut self, venue: &str) {
        let venue = venue.trim().to_ascii_lowercase();
        if !self.loaded_venues.contains_key(&venue) {
            self.unavailable_venues.insert(venue);
        }
    }

    pub fn unavailable_venues(&self) -> impl Iterator<Item = &str> {
        self.unavailable_venues.iter().map(String::as_str)
    }

    /// Why `base` must not be bought on any venue.
    pub fn asset_block_reason(&self, base: &str) -> Option<AssetExclusionReason> {
        let base = base.trim().to_ascii_uppercase();
        if base.is_empty() {
            return None;
        }
        if self.denylist.contains(&base) {
            Some(AssetExclusionReason::Denylisted)
        } else if self.tokenized_equity_bases.contains(&base) {
            Some(AssetExclusionReason::TokenizedEquity)
        } else if super::is_leveraged_token(&base, &self.listed_bases) {
            Some(AssetExclusionReason::LeveragedToken)
        } else {
            None
        }
    }

    /// Why `base` must not be bought on `exchange`.
    pub fn buy_block_reason(&self, exchange: &str, base: &str) -> Option<AssetExclusionReason> {
        self.asset_block_reason(base).or_else(|| {
            self.unavailable_venues
                .contains(&exchange.trim().to_ascii_lowercase())
                .then_some(AssetExclusionReason::VenueMetadataUnavailable)
        })
    }

    /// [`Self::buy_block_reason`] for a unified `BASE/QUOTE` market.
    pub fn market_block_reason(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Option<AssetExclusionReason> {
        let base = symbol.split('/').next().unwrap_or_default();
        self.buy_block_reason(exchange, base)
    }

    /// Why an adviser's free-form target must not be bought: `RNVDA/USDT`,
    /// `rNVDA`, `RNVDA-USDT` or `RNVDAUSDT`. The venue is unknown here, so only
    /// asset-level reasons apply.
    pub fn target_block_reason(&self, target: &str) -> Option<AssetExclusionReason> {
        let target = target
            .trim()
            .trim_matches(['"', '\'', '`'])
            .to_ascii_uppercase();
        let base = target
            .split(['/', '-', '_', ':'])
            .next()
            .unwrap_or_default()
            .trim();
        self.asset_block_reason(base).or_else(|| {
            ["USDT", "USDC"]
                .iter()
                .filter_map(|quote| base.strip_suffix(quote))
                .filter(|stripped| !stripped.is_empty())
                .find_map(|stripped| self.asset_block_reason(stripped))
        })
    }

    pub fn summary(&self) -> AssetExclusionSummary {
        AssetExclusionSummary {
            denylisted_assets: self.denylist.len(),
            tokenized_equity_assets: self.loaded_venues.clone(),
            unavailable_venues: self.unavailable_venues.iter().cloned().collect(),
        }
    }
}

#[derive(Default)]
struct VenueAssetCacheEntry {
    book: Option<Arc<VenueAssetBook>>,
    retry_after: f64,
}

/// Cached, per-venue listing-metadata reader.
#[derive(Clone)]
pub struct VenueAssetClient {
    client: Client,
    endpoints: Arc<HashMap<String, (VenueAssetApi, String)>>,
    /// One lock per venue, so concurrent callers share a single refresh.
    cache: Arc<HashMap<String, Arc<Mutex<VenueAssetCacheEntry>>>>,
}

impl VenueAssetClient {
    /// `endpoints` maps an OctoBot exchange name to the venue's listing API
    /// base URL. Exchanges without a parser, or with an empty URL, are ignored.
    pub fn new(endpoints: &HashMap<String, String>, timeout_seconds: f64) -> Self {
        let endpoints = endpoints
            .iter()
            .filter_map(|(exchange, base_url)| {
                let exchange = exchange.trim().to_ascii_lowercase();
                let api = VenueAssetApi::for_exchange(&exchange)?;
                let base_url = base_url.trim().trim_end_matches('/').to_string();
                (!base_url.is_empty()).then_some((exchange, (api, base_url)))
            })
            .collect::<HashMap<_, _>>();
        let cache = endpoints
            .keys()
            .map(|exchange| {
                (
                    exchange.clone(),
                    Arc::new(Mutex::new(VenueAssetCacheEntry::default())),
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
            cache: Arc::new(cache),
        }
    }

    pub fn disabled() -> Self {
        Self::new(&HashMap::new(), 1.0)
    }

    pub fn supports(&self, exchange: &str) -> bool {
        self.endpoints
            .contains_key(&exchange.trim().to_ascii_lowercase())
    }

    /// The venue's listing metadata, refreshed when older than
    /// [`VENUE_ASSET_REFRESH_SECONDS`]. The last good listing never expires:
    /// a stock does not become crypto, and dropping it would re-open buys.
    /// `None` for an unsupported venue or before the first successful fetch.
    pub async fn book(&self, exchange: &str) -> Option<Arc<VenueAssetBook>> {
        let key = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self.endpoints.get(&key)?.clone();
        let entry = self.cache.get(&key)?.clone();
        let mut entry = entry.lock().await;
        let now = now_ts();
        let fresh = entry
            .book
            .as_ref()
            .is_some_and(|book| now - book.fetched_at < VENUE_ASSET_REFRESH_SECONDS);
        if fresh || now < entry.retry_after {
            return entry.book.clone();
        }
        match self.fetch(api, &base_url).await {
            Ok(book) => {
                debug!(
                    exchange = %key,
                    listed = book.listed_bases.len(),
                    tokenized_equity = book.tokenized_equity_bases.len(),
                    "trading: venue listing metadata refreshed"
                );
                entry.book = Some(Arc::new(book));
                entry.retry_after = 0.0;
            }
            Err(error) => {
                warn!(exchange = %key, %error, "trading: venue listing metadata refresh failed");
                entry.retry_after = now + VENUE_ASSET_RETRY_SECONDS;
            }
        }
        entry.book.clone()
    }

    async fn fetch(&self, api: VenueAssetApi, base_url: &str) -> Result<VenueAssetBook, String> {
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
        api.parse(&body, now_ts())
    }

    /// The configured denylist with every supported venue closed: the state
    /// before any listing metadata has been read. Makes no request.
    pub fn unloaded_exclusions(&self, denylist: &[String]) -> AssetExclusions {
        let mut exclusions = AssetExclusions::from_denylist(denylist);
        for venue in self.endpoints.keys() {
            exclusions.mark_venue_unavailable(venue);
        }
        exclusions
    }

    /// The configured denylist plus every supported venue's metadata. A
    /// supported venue whose metadata has never loaded is marked unavailable.
    pub async fn exclusions(&self, denylist: &[String]) -> AssetExclusions {
        let mut exclusions = AssetExclusions::from_denylist(denylist);
        let mut venues = self.endpoints.keys().cloned().collect::<Vec<_>>();
        venues.sort();
        let books = join_all(venues.iter().map(|venue| self.book(venue))).await;
        for (venue, book) in venues.iter().zip(books) {
            match book {
                Some(book) => exclusions.add_venue_book(venue, &book),
                None => exclusions.mark_venue_unavailable(venue),
            }
        }
        exclusions
    }
}

/// Real-shaped public venue payloads from 2 Dec 2026, shared with the
/// trading regression tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use serde_json::{Value, json};

    /// Unix seconds just after the Bitget tickers below were captured.
    pub const DEC_2_NOW: f64 = 1_796_177_010.0;

    /// Rows from the public Bitget v2 response on 2 Dec 2026 (fields trimmed):
    /// the six tokenized stocks discovery ranked first, a pre-IPO token, the
    /// area-flagged crypto PI and stablecoin USDGO, and ordinary crypto.
    pub fn bitget_symbols_payload() -> Value {
        json!({"code": "00000", "msg": "success", "requestTime": 1796176967699_u64, "data": [
            {"symbol": "RSOXLUSDT", "baseCoin": "rSOXL", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1792464916224"},
            {"symbol": "RAMDUSDT", "baseCoin": "rAMD", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1780383311140"},
            {"symbol": "RANTUSDT", "baseCoin": "rANT", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1795096968558"},
            {"symbol": "RMUUSDT", "baseCoin": "rMU", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1792464915742"},
            {"symbol": "RAVGOUSDT", "baseCoin": "rAVGO", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1780322400000"},
            {"symbol": "RNVDAUSDT", "baseCoin": "rNVDA", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "10", "openTime": "1776914552903"},
            {"symbol": "PRESPCXUSDT", "baseCoin": "preSPCX", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "1", "openTime": "1779958800000"},
            {"symbol": "PIUSDT", "baseCoin": "PI", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "1", "openTime": "1740038400000"},
            {"symbol": "USDGOUSDT", "baseCoin": "USDGO", "quoteCoin": "USDT", "status": "online", "areaSymbol": "yes", "minTradeUSDT": "1", "openTime": "1772611200000"},
            {"symbol": "RSRUSDT", "baseCoin": "RSR", "quoteCoin": "USDT", "status": "online", "areaSymbol": "no", "minTradeUSDT": "1", "openTime": "1622712600000"},
            {"symbol": "BTCUSDT", "baseCoin": "BTC", "quoteCoin": "USDT", "status": "online", "areaSymbol": "no", "minTradeUSDT": "1", "openTime": "1532454360000"},
            {"symbol": "ETHUSDT", "baseCoin": "ETH", "quoteCoin": "USDT", "status": "online", "areaSymbol": "no", "minTradeUSDT": "1", "openTime": "1532450400000"}
        ]})
    }

    /// Rows from Binance's public product listing on 2 Dec 2026 (fields
    /// trimmed): tokenized stocks and a 3x ETF, and crypto ending in "B".
    pub fn binance_products_payload() -> Value {
        json!({"code": "000000", "message": null, "messageDetail": null, "success": true, "data": [
            {"s": "NVDABUSDT", "st": "TRADING", "b": "NVDAB", "q": "USDT", "an": "NVIDIA (bStocks)", "c": "156.64", "qv": "59805739.63974", "tags": ["bStocks"], "etf": false},
            {"s": "TQQQBUSDT", "st": "TRADING", "b": "TQQQB", "q": "USDT", "an": "ProShares UltraPro QQQ (bStocks)", "c": "52.62", "qv": "6581155.9554", "tags": ["bStocks"], "etf": false},
            {"s": "SOXLBUSDT", "st": "TRADING", "b": "SOXLB", "q": "USDT", "an": "Semicon Bull 3X ETF (bStocks)", "c": "43.65", "qv": "45471899.1959", "tags": ["bStocks"], "etf": false},
            {"s": "BTCUSDT", "st": "TRADING", "b": "BTC", "q": "USDT", "an": "Bitcoin", "c": "59800.77", "qv": "1422422156.2048072", "tags": ["Payments", "mining-zone"], "etf": false},
            {"s": "BNBUSDT", "st": "TRADING", "b": "BNB", "q": "USDT", "an": "BNB", "c": "565.92", "qv": "92803736.8405", "tags": ["Layer1_Layer2", "pos", "BSC"], "etf": false},
            {"s": "ARBUSDT", "st": "TRADING", "b": "ARB", "q": "USDT", "an": "Arbitrum", "c": "0.1158", "qv": "9414807.35776", "tags": ["Layer1_Layer2"], "etf": false},
            {"s": "FRAXUSDT", "st": "TRADING", "b": "FRAX", "q": "USDT", "an": "Frax Finance", "c": "0.1908", "qv": "81232.9039", "tags": ["defi"], "etf": false}
        ]})
    }

    /// Bitget `GET /api/v2/spot/market/tickers` rows for the same pairs on
    /// 2 Dec 2026: the stocks report 22-84 times BTC/USDT's quote volume.
    pub fn bitget_tickers_payload() -> Value {
        json!({"code": "00000", "msg": "success", "data": [
            {"symbol": "RSOXLUSDT", "open": "40.43", "lastPr": "43.55", "high24h": "46.39", "low24h": "42.87", "baseVolume": "126861885.8897", "quoteVolume": "5698076327.3479", "ts": "1796177003389"},
            {"symbol": "RAMDUSDT", "open": "429.51", "lastPr": "455", "high24h": "467.66", "low24h": "454", "baseVolume": "19249880.6786", "quoteVolume": "8897208526.6381", "ts": "1796177003966"},
            {"symbol": "RANTUSDT", "open": "104.45", "lastPr": "108.63", "high24h": "113.17", "low24h": "105.78", "baseVolume": "114553113.5576", "quoteVolume": "12669728439.9432", "ts": "1796177004043"},
            {"symbol": "RMUUSDT", "open": "698.97", "lastPr": "723.81", "high24h": "738.3", "low24h": "708.04", "baseVolume": "23466210.85835", "quoteVolume": "17016162780.58386", "ts": "1796177003965"},
            {"symbol": "RAVGOUSDT", "open": "326.49", "lastPr": "338.38", "high24h": "346.06", "low24h": "333", "baseVolume": "20872626.4149", "quoteVolume": "7151343182.3572", "ts": "1796177003383"},
            {"symbol": "RNVDAUSDT", "open": "152.36", "lastPr": "156.46", "high24h": "159.16", "low24h": "155.07", "baseVolume": "138698717.4602", "quoteVolume": "21773980905.765", "ts": "1796177003964"},
            {"symbol": "PRESPCXUSDT", "open": "136.35", "lastPr": "135.46", "high24h": "140.33", "low24h": "134.44", "baseVolume": "144.747", "quoteVolume": "19921.1609", "ts": "1796177003966"},
            {"symbol": "PIUSDT", "open": "0.048655", "lastPr": "0.048033", "high24h": "0.049995", "low24h": "0.045253", "baseVolume": "11746201.8", "quoteVolume": "567919.51", "ts": "1796177003375"},
            {"symbol": "USDGOUSDT", "open": "1.0012", "lastPr": "1.0009", "high24h": "1.0012", "low24h": "1.0008", "baseVolume": "7746587.1388", "quoteVolume": "7754898.9769", "ts": "1796177004601"},
            {"symbol": "RSRUSDT", "open": "0.001241", "lastPr": "0.001216", "high24h": "0.001266", "low24h": "0.001216", "baseVolume": "14964279.4406", "quoteVolume": "18524.5332", "ts": "1796177004580"},
            {"symbol": "BTCUSDT", "open": "59452.38", "lastPr": "59770.99", "high24h": "61493.17", "low24h": "59450.37", "baseVolume": "4293.090169", "quoteVolume": "260184651.199971", "ts": "1796177004252"},
            {"symbol": "ETHUSDT", "open": "1660.83", "lastPr": "1663.04", "high24h": "1725.93", "low24h": "1649.48", "baseVolume": "124925.6702", "quoteVolume": "211369697.3458", "ts": "1796177003956"}
        ]})
    }

    /// Binance `GET /api/v3/ticker/24hr?type=MINI` rows on 2 Dec 2026. Its
    /// stocks report plausible volume, so only the metadata excludes them.
    /// Captured 14 minutes after the Bitget rows; `closeTime` is moved back
    /// to the Bitget capture so both books are fresh at [`DEC_2_NOW`].
    pub fn binance_tickers_payload() -> Value {
        json!([
            {"symbol": "BTCUSDT", "openPrice": "59928.03000000", "highPrice": "61500.00000000", "lowPrice": "59550.00000000", "lastPrice": "59756.00000000", "volume": "22757.68437000", "quoteVolume": "1378816302.70132000", "closeTime": 1796177004011_u64},
            {"symbol": "NVDABUSDT", "openPrice": "152.69000000", "highPrice": "160.79000000", "lowPrice": "151.50000000", "lastPrice": "156.39000000", "volume": "381873.71600000", "quoteVolume": "59838500.74230000", "closeTime": 1796177004483_u64},
            {"symbol": "SOXLBUSDT", "openPrice": "41.05000000", "highPrice": "46.42000000", "lowPrice": "39.03000000", "lastPrice": "43.14000000", "volume": "1060115.94800000", "quoteVolume": "45371378.82233000", "closeTime": 1796177004629_u64},
            {"symbol": "TQQQBUSDT", "openPrice": "50.93000000", "highPrice": "53.41000000", "lowPrice": "50.22000000", "lastPrice": "52.39000000", "volume": "130624.45000000", "quoteVolume": "6819532.73000000", "closeTime": 1796177004691_u64},
            {"symbol": "BNBUSDT", "openPrice": "556.75000000", "highPrice": "572.94000000", "lowPrice": "556.73000000", "lastPrice": "565.20000000", "volume": "163145.37300000", "quoteVolume": "92235755.11022000", "closeTime": 1796177004087_u64},
            {"symbol": "ARBUSDT", "openPrice": "0.11560000", "highPrice": "0.12150000", "lowPrice": "0.11520000", "lastPrice": "0.11540000", "volume": "78702220.40000000", "quoteVolume": "9275951.51103000", "closeTime": 1796177002102_u64},
            {"symbol": "FRAXUSDT", "openPrice": "0.19440000", "highPrice": "0.19670000", "lowPrice": "0.18990000", "lastPrice": "0.19080000", "volume": "408222.20000000", "quoteVolume": "79201.18614000", "closeTime": 1796176992048_u64}
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{binance_products_payload, bitget_symbols_payload};
    use super::*;
    use serde_json::json;

    fn strings(values: &[&str]) -> HashSet<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn bitget_metadata_marks_issuer_prefixed_area_listings_as_equities() {
        let book = parse_bitget_symbols(&bitget_symbols_payload(), 1_796_176_970.0).unwrap();
        assert_eq!(
            book.tokenized_equity_bases,
            strings(&["RSOXL", "RAMD", "RANT", "RMU", "RAVGO", "RNVDA", "PRESPCX"]),
            "the six top-ranked symbols of 2 Dec and the pre-IPO token are equities"
        );
        for crypto in ["PI", "USDGO", "RSR", "BTC", "ETH"] {
            assert!(
                !book.tokenized_equity_bases.contains(crypto),
                "{crypto} is not an equity, although PI and USDGO are area-flagged"
            );
            assert!(book.listed_bases.contains(crypto));
        }
        assert!(parse_bitget_symbols(&json!({"code": "40001", "data": []}), 0.0).is_err());
        assert!(
            parse_bitget_symbols(&json!({"code": "00000", "data": []}), 0.0).is_err(),
            "an empty listing must not replace a good one"
        );
    }

    #[test]
    fn binance_metadata_marks_bstocks_products_as_equities() {
        let book = parse_binance_products(&binance_products_payload(), 1_796_176_970.0).unwrap();
        assert_eq!(
            book.tokenized_equity_bases,
            strings(&["NVDAB", "TQQQB", "SOXLB"])
        );
        for crypto in ["BTC", "BNB", "ARB", "FRAX"] {
            assert!(!book.tokenized_equity_bases.contains(crypto));
            assert!(book.listed_bases.contains(crypto));
        }
        assert!(
            parse_binance_products(
                &json!({"code": "000000", "success": false, "data": []}),
                0.0
            )
            .is_err()
        );
        assert!(parse_binance_products(&json!({"code": "100001", "data": []}), 0.0).is_err());
    }

    fn venue_exclusions(denylist: &[&str]) -> AssetExclusions {
        let denylist = denylist
            .iter()
            .map(|asset| asset.to_string())
            .collect::<Vec<_>>();
        let mut exclusions = AssetExclusions::from_denylist(&denylist);
        exclusions.add_venue_book(
            "bitget",
            &parse_bitget_symbols(&bitget_symbols_payload(), 0.0).unwrap(),
        );
        exclusions.add_venue_book(
            "binance",
            &parse_binance_products(&binance_products_payload(), 0.0).unwrap(),
        );
        exclusions
    }

    #[test]
    fn exclusions_block_equities_leveraged_and_denylisted_assets_on_every_venue() {
        let exclusions = venue_exclusions(&[" frax ", "DOGE"]);
        for symbol in [
            "RSOXL/USDT",
            "RAMD/USDT",
            "RANT/USDT",
            "RMU/USDT",
            "RAVGO/USDT",
            "RNVDA/USDT",
            "NVDAB/USDT",
            "TQQQB/USDT",
        ] {
            for venue in ["bitget", "binance"] {
                assert_eq!(
                    exclusions.market_block_reason(venue, symbol),
                    Some(AssetExclusionReason::TokenizedEquity),
                    "{symbol} on {venue}"
                );
            }
        }
        assert_eq!(
            exclusions.market_block_reason("binance", "FRAX/USDT"),
            Some(AssetExclusionReason::Denylisted)
        );
        assert_eq!(
            exclusions.market_block_reason("kucoin", "BTC3L/USDT"),
            Some(AssetExclusionReason::LeveragedToken)
        );
        for crypto in [
            "BTC/USDT", "ETH/USDT", "RSR/USDT", "PI/USDT", "BNB/USDT", "ARB/USDT",
        ] {
            assert_eq!(exclusions.market_block_reason("bitget", crypto), None);
            assert_eq!(exclusions.market_block_reason("binance", crypto), None);
        }
        assert_eq!(
            exclusions.summary(),
            AssetExclusionSummary {
                denylisted_assets: 2,
                tokenized_equity_assets: BTreeMap::from([
                    ("binance".to_string(), 3),
                    ("bitget".to_string(), 7)
                ]),
                unavailable_venues: Vec::new(),
            }
        );
    }

    #[test]
    fn adviser_targets_are_matched_in_every_spelling() {
        let exclusions = venue_exclusions(&[]);
        for target in [
            "RNVDA/USDT",
            "rNVDA",
            "\"RNVDA-USDT\"",
            "RNVDAUSDT",
            "rnvda_usdc",
            "TQQQB",
        ] {
            assert_eq!(
                exclusions.target_block_reason(target),
                Some(AssetExclusionReason::TokenizedEquity),
                "{target}"
            );
        }
        for target in ["BTC/USDT", "BTCUSDT", "ETH", "RSR-USDT", ""] {
            assert_eq!(exclusions.target_block_reason(target), None, "{target}");
        }
    }

    #[test]
    fn a_venue_without_metadata_fails_closed_until_it_loads() {
        let mut exclusions = AssetExclusions::from_denylist(&[]);
        exclusions.mark_venue_unavailable("Bitget");
        assert_eq!(
            exclusions.buy_block_reason("bitget", "BTC"),
            Some(AssetExclusionReason::VenueMetadataUnavailable)
        );
        assert_eq!(
            exclusions.buy_block_reason("binance", "BTC"),
            None,
            "only the venue without metadata is closed"
        );
        assert_eq!(
            exclusions.asset_block_reason("BTC"),
            None,
            "the asset itself is not excluded"
        );
        exclusions.add_venue_book(
            "bitget",
            &parse_bitget_symbols(&bitget_symbols_payload(), 0.0).unwrap(),
        );
        assert_eq!(exclusions.buy_block_reason("bitget", "BTC"), None);
    }

    #[test]
    fn denylist_entries_are_normalised_and_pairs_rejected() {
        let (accepted, rejected) = normalize_excluded_base_assets(&[
            " rnvda ".to_string(),
            "RNVDA".to_string(),
            "".to_string(),
            "RNVDA/USDT".to_string(),
            "BRK.B".to_string(),
            "X".repeat(33),
            "1000SATS".to_string(),
        ]);
        assert_eq!(accepted, vec!["RNVDA", "1000SATS"]);
        assert_eq!(
            rejected,
            vec![
                "RNVDA/USDT".to_string(),
                "BRK.B".to_string(),
                "X".repeat(33)
            ]
        );
    }

    #[tokio::test]
    async fn client_keeps_the_last_good_listing_and_closes_a_venue_never_loaded() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/public/symbols"))
            .respond_with(ResponseTemplate::new(200).set_body_json(bitget_symbols_payload()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(
                "/bapi/asset/v2/public/asset-service/product/get-products",
            ))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        let client = VenueAssetClient::new(
            &HashMap::from([
                ("Bitget".to_string(), format!("{}/", server.uri())),
                ("binance".to_string(), server.uri()),
                ("kucoin".to_string(), server.uri()),
                ("okx".to_string(), String::new()),
            ]),
            5.0,
        );
        assert!(client.supports("bitget"));
        assert!(
            !client.supports("kucoin"),
            "no parser exists for this venue"
        );
        assert!(!client.supports("okx"));

        // Before anything is fetched, both supported venues are closed.
        let unloaded = client.unloaded_exclusions(&[]);
        assert_eq!(
            unloaded.summary().unavailable_venues,
            vec!["binance", "bitget"]
        );
        assert_eq!(
            unloaded.market_block_reason("bitget", "BTC/USDT"),
            Some(AssetExclusionReason::VenueMetadataUnavailable)
        );
        assert_eq!(unloaded.market_block_reason("kucoin", "BTC/USDT"), None);
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "installing the startup exclusions makes no request"
        );

        let exclusions = client.exclusions(&["DOGE".to_string()]).await;
        assert_eq!(
            exclusions.market_block_reason("bitget", "RNVDA/USDT"),
            Some(AssetExclusionReason::TokenizedEquity)
        );
        assert_eq!(exclusions.market_block_reason("bitget", "BTC/USDT"), None);
        assert_eq!(
            exclusions.market_block_reason("binance", "BTC/USDT"),
            Some(AssetExclusionReason::VenueMetadataUnavailable),
            "binance metadata failed to load, so nothing there may be bought"
        );
        assert_eq!(exclusions.market_block_reason("kucoin", "BTC/USDT"), None);
        assert_eq!(exclusions.summary().unavailable_venues, vec!["binance"]);

        // Within the refresh interval and the retry back-off neither venue is
        // asked again (expect(1) above), and the bitget listing is reused.
        let again = client.exclusions(&[]).await;
        assert_eq!(
            again.market_block_reason("bitget", "RSOXL/USDT"),
            Some(AssetExclusionReason::TokenizedEquity)
        );
        assert_eq!(
            VenueAssetClient::disabled().exclusions(&[]).await.summary(),
            AssetExclusionSummary::default(),
            "with metadata disabled no venue is closed"
        );
    }
}
