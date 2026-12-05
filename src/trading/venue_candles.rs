//! Daily candles read from the venues' public market-data APIs, for the
//! book-level regime overlay (`quantitative::regime`).
//!
//! Like [`super::venue_tickers`], this module holds no credentials and has no
//! order path. It never supplies an execution price: OctoBot's mark price stays
//! the reference for orders. One small request per (venue, pair) returns the
//! last few months of daily candles; a series is downloaded again only after a
//! new daily bar has completed, or after a failed request once a retry delay
//! has passed, so steady-state traffic is one request per held asset per day.
//!
//! Bitget's `1day` candles open and close at 16:00 UTC (midnight UTC+8), the
//! bars the research used. Binance's `1d` klines close at 00:00 UTC. Both
//! include the day in progress as the newest row; the rule drops it
//! ([`super::quantitative::regime::completed_daily_bars`]).

use std::{
    collections::HashMap,
    sync::{Arc, Mutex as StdMutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use reqwest::Client;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::{debug, warn};

use super::quantitative::maker_grid::{MINUTE_SECONDS, MinuteBar};
use super::quantitative::regime::{DAY_SECONDS, DailyBar};

/// After a failed request for a series, wait this long before asking again.
const CANDLE_RETRY_SECONDS: f64 = 300.0;

/// Re-download a cached series at least this often, even if no new bar is
/// due, so a venue correction is picked up.
const CANDLE_MAX_CACHE_AGE_SECONDS: f64 = 6.0 * 3_600.0;

/// Wait this long after a daily close before asking for the new bar, so the
/// venue has published it.
const CANDLE_CLOSE_SETTLE_SECONDS: f64 = 120.0;

/// Upper bound on cached series; the least recently fetched is dropped.
const CANDLE_CACHE_MAX_SERIES: usize = 256;

/// Largest `limit` both venues accept for one candle request.
const CANDLE_REQUEST_MAX_LIMIT: usize = 1_000;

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

/// Parse `GET /api/v2/spot/market/candles?granularity=1day`.
///
/// Rows are `[open time ms, open, high, low, close, base volume, USDT volume,
/// quote volume]`, oldest first, the last one in progress. A daily bar closes
/// one day after it opens.
pub fn parse_bitget_daily_candles(body: &Value) -> Result<Vec<DailyBar>, String> {
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "00000"
    {
        let message = body.get("msg").and_then(Value::as_str).unwrap_or_default();
        return Err(format!("bitget candle response code {code} {message}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "bitget candle response has no data array".to_string())?;
    Ok(rows
        .iter()
        .filter_map(|row| {
            let row = row.as_array()?;
            let open_time = json_number(row.first())? / 1_000.0;
            let close = json_number(row.get(4))?;
            (open_time > 0.0 && close > 0.0).then_some(DailyBar {
                open_time,
                close_time: open_time + DAY_SECONDS,
                close,
            })
        })
        .collect())
}

/// Parse `GET /api/v3/klines?interval=1d`.
///
/// Rows are `[open time ms, open, high, low, close, volume, close time ms,
/// quote volume, trades, taker base, taker quote, ignore]`, oldest first, the
/// last one in progress. Binance's close time is the bar's last millisecond.
pub fn parse_binance_daily_klines(body: &Value) -> Result<Vec<DailyBar>, String> {
    let rows = body
        .as_array()
        .ok_or_else(|| "binance kline response is not an array".to_string())?;
    Ok(rows
        .iter()
        .filter_map(|row| {
            let row = row.as_array()?;
            let open_time = json_number(row.first())? / 1_000.0;
            let close = json_number(row.get(4))?;
            let close_time = (json_number(row.get(6))? + 1.0) / 1_000.0;
            // Only daily bars: a different interval would silently change the rule.
            ((close_time - open_time - DAY_SECONDS).abs() < 1.0 && open_time > 0.0 && close > 0.0)
                .then_some(DailyBar {
                    open_time,
                    close_time,
                    close,
                })
        })
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandleApi {
    Binance,
    Bitget,
}

impl CandleApi {
    fn for_exchange(exchange: &str) -> Option<Self> {
        match exchange.trim().to_ascii_lowercase().as_str() {
            "binance" => Some(Self::Binance),
            "bitget" => Some(Self::Bitget),
            _ => None,
        }
    }

    fn path(self, pair: &str, limit: usize) -> String {
        match self {
            Self::Binance => format!("/api/v3/klines?symbol={pair}&interval=1d&limit={limit}"),
            Self::Bitget => {
                format!("/api/v2/spot/market/candles?symbol={pair}&granularity=1day&limit={limit}")
            }
        }
    }

    fn parse(self, body: &Value) -> Result<Vec<DailyBar>, String> {
        match self {
            Self::Binance => parse_binance_daily_klines(body),
            Self::Bitget => parse_bitget_daily_candles(body),
        }
    }
}

/// `SOL` -> `SOLUSDT`. Anything that is not a plain alphanumeric asset is
/// rejected, so a symbol can never inject query parameters.
fn usdt_pair(asset: &str) -> Option<String> {
    let asset = asset.trim();
    (!asset.is_empty() && asset.chars().all(|ch| ch.is_ascii_alphanumeric()))
        .then(|| format!("{}USDT", asset.to_ascii_uppercase()))
}

/// Daily bars for one asset's USDT pair on one venue.
#[derive(Clone, Debug)]
pub struct DailyBarSeries {
    pub exchange: String,
    pub asset: String,
    pub fetched_at: f64,
    /// Oldest first, as returned (the in-progress bar included).
    pub bars: Vec<DailyBar>,
}

impl DailyBarSeries {
    /// When a newer completed bar can be expected: the close of the bar in
    /// progress at fetch time, plus a settling delay.
    fn next_bar_due_at(&self) -> f64 {
        let newest_close = self
            .bars
            .iter()
            .map(|bar| bar.close_time)
            .fold(f64::NEG_INFINITY, f64::max);
        let next_close = if newest_close > self.fetched_at {
            newest_close
        } else if newest_close.is_finite() {
            newest_close + DAY_SECONDS
        } else {
            self.fetched_at
        };
        next_close + CANDLE_CLOSE_SETTLE_SECONDS
    }

    fn is_fresh(&self, now: f64, bars_wanted: usize) -> bool {
        self.bars.len() >= bars_wanted.min(CANDLE_REQUEST_MAX_LIMIT)
            && now < self.next_bar_due_at()
            && now - self.fetched_at < CANDLE_MAX_CACHE_AGE_SECONDS
    }
}

#[derive(Default)]
struct CandleCacheEntry {
    series: Option<Arc<DailyBarSeries>>,
    retry_after: f64,
    last_error: Option<String>,
}

/// Cached, per-(venue, asset) daily candle reader.
#[derive(Clone)]
pub struct VenueCandleClient {
    client: Client,
    endpoints: Arc<HashMap<String, (CandleApi, String)>>,
    /// One lock per series, so concurrent callers share a refresh while
    /// different assets are fetched in parallel.
    cache: Arc<StdMutex<HashMap<String, Arc<Mutex<CandleCacheEntry>>>>>,
}

impl VenueCandleClient {
    /// `endpoints` maps an OctoBot exchange name to the venue API base URL
    /// (the same map as `venue_ticker_endpoints`). Venues without a parser are
    /// ignored.
    pub fn new(enabled: bool, endpoints: &HashMap<String, String>, timeout_seconds: f64) -> Self {
        let endpoints = if enabled {
            endpoints
                .iter()
                .filter_map(|(exchange, base_url)| {
                    let exchange = exchange.trim().to_ascii_lowercase();
                    let api = CandleApi::for_exchange(&exchange)?;
                    let base_url = base_url.trim().trim_end_matches('/').to_string();
                    (!base_url.is_empty()).then_some((exchange, (api, base_url)))
                })
                .collect::<HashMap<_, _>>()
        } else {
            HashMap::new()
        };
        let timeout = if timeout_seconds.is_finite() {
            timeout_seconds.clamp(1.0, 60.0)
        } else {
            10.0
        };
        let client = Client::builder()
            .timeout(Duration::from_secs_f64(timeout))
            .build()
            .unwrap_or_default();
        Self {
            client,
            endpoints: Arc::new(endpoints),
            cache: Arc::new(StdMutex::new(HashMap::new())),
        }
    }

    pub fn disabled() -> Self {
        Self::new(false, &HashMap::new(), 1.0)
    }

    pub fn is_enabled(&self) -> bool {
        !self.endpoints.is_empty()
    }

    pub fn supports(&self, exchange: &str) -> bool {
        self.endpoints
            .contains_key(&exchange.trim().to_ascii_lowercase())
    }

    /// Venues to try for a holding: the one that holds it first, then the
    /// other supported venues in a fixed order (Bitget, the research source,
    /// before Binance).
    pub fn venues_for(&self, preferred: Option<&str>) -> Vec<String> {
        let mut venues = Vec::new();
        if let Some(preferred) = preferred.map(|venue| venue.trim().to_ascii_lowercase())
            && self.endpoints.contains_key(&preferred)
        {
            venues.push(preferred);
        }
        let mut others = self
            .endpoints
            .keys()
            .filter(|venue| !venues.contains(venue))
            .cloned()
            .collect::<Vec<_>>();
        others.sort_by_key(|venue| (venue != "bitget", venue.clone()));
        venues.extend(others);
        venues
    }

    fn entry(&self, key: &str) -> Arc<Mutex<CandleCacheEntry>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !cache.contains_key(key) && cache.len() >= CANDLE_CACHE_MAX_SERIES {
            // Drop an entry nobody is refreshing right now. try_lock keeps
            // this non-blocking; a busy entry is simply kept.
            let victim = cache
                .iter()
                .filter_map(|(key, entry)| {
                    let fetched = entry
                        .try_lock()
                        .ok()?
                        .series
                        .as_ref()
                        .map(|series| series.fetched_at);
                    Some((key.clone(), fetched.unwrap_or(0.0)))
                })
                .min_by(|left, right| left.1.total_cmp(&right.1))
                .map(|(key, _)| key);
            if let Some(victim) = victim {
                cache.remove(&victim);
            }
        }
        cache
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(CandleCacheEntry::default())))
            .clone()
    }

    /// Daily bars for `asset`/USDT on `exchange`, from cache when no newer
    /// bar is due. `bars_wanted` includes the in-progress bar.
    pub async fn daily_bars(
        &self,
        exchange: &str,
        asset: &str,
        bars_wanted: usize,
    ) -> Result<Arc<DailyBarSeries>, String> {
        let venue = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self
            .endpoints
            .get(&venue)
            .cloned()
            .ok_or_else(|| format!("no public candle API configured for {venue:?}"))?;
        let pair = usdt_pair(asset).ok_or_else(|| format!("unsupported asset {asset:?}"))?;
        let limit = bars_wanted.clamp(2, CANDLE_REQUEST_MAX_LIMIT);
        let entry = self.entry(&format!("{venue}|{pair}"));
        let mut entry = entry.lock().await;
        let now = now_ts();
        if let Some(series) = entry
            .series
            .as_ref()
            .filter(|series| series.is_fresh(now, limit))
        {
            return Ok(series.clone());
        }
        if now < entry.retry_after {
            return Err(entry
                .last_error
                .clone()
                .unwrap_or_else(|| "waiting to retry".to_string()));
        }
        match self.fetch(api, &base_url, &pair, limit).await {
            Ok(bars) => {
                debug!(exchange = %venue, %pair, bars = bars.len(), "trading: daily candles refreshed");
                let series = Arc::new(DailyBarSeries {
                    exchange: venue,
                    asset: asset.trim().to_ascii_uppercase(),
                    fetched_at: now_ts(),
                    bars,
                });
                entry.series = Some(series.clone());
                entry.retry_after = 0.0;
                entry.last_error = None;
                Ok(series)
            }
            Err(error) => {
                warn!(exchange = %venue, %pair, %error, "trading: daily candle refresh failed");
                entry.retry_after = now + CANDLE_RETRY_SECONDS;
                entry.last_error = Some(error.clone());
                // Never serve an old series after a failure: the rule would act
                // on a close that is no longer the latest.
                entry.series = None;
                Err(error)
            }
        }
    }

    /// Try the holding's venue first, then the others. Returns the series
    /// from the first venue that answers with bars, or every venue's error.
    pub async fn daily_bars_any_venue(
        &self,
        preferred: Option<&str>,
        asset: &str,
        bars_wanted: usize,
    ) -> Result<Arc<DailyBarSeries>, String> {
        let venues = self.venues_for(preferred);
        if venues.is_empty() {
            return Err("no public candle venue is configured".to_string());
        }
        let mut errors = Vec::new();
        for venue in venues {
            match self.daily_bars(&venue, asset, bars_wanted).await {
                Ok(series) => return Ok(series),
                Err(error) => errors.push(format!("{venue}: {error}")),
            }
        }
        Err(errors.join("; "))
    }

    async fn fetch(
        &self,
        api: CandleApi,
        base_url: &str,
        pair: &str,
        limit: usize,
    ) -> Result<Vec<DailyBar>, String> {
        let url = format!("{base_url}{}", api.path(pair, limit));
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
        let bars = api.parse(&body)?;
        if bars.is_empty() {
            return Err("response contained no usable daily bars".to_string());
        }
        Ok(bars)
    }
}

// ---------------------------------------------------------------------------
// One-minute candles and price ticks (maker grid)
// ---------------------------------------------------------------------------

/// Most one-minute bars one request may ask for (both venues accept 1000;
/// the grid needs about 61 for one hour of returns).
pub const MINUTE_REQUEST_MAX_LIMIT: usize = 1_000;

fn minute_bar_from(open_ms: Option<&Value>, row: &[Value]) -> Option<MinuteBar> {
    let bar = MinuteBar {
        open_time: json_number(open_ms)? / 1_000.0,
        open: json_number(row.get(1))?,
        high: json_number(row.get(2))?,
        low: json_number(row.get(3))?,
        close: json_number(row.get(4))?,
    };
    bar.is_valid().then_some(bar)
}

/// Keep completed bars only (closed by `now`), oldest first, one per minute.
fn completed_minute_bars(mut bars: Vec<MinuteBar>, now: f64) -> Vec<MinuteBar> {
    bars.retain(|bar| bar.close_time() <= now);
    bars.sort_by(|left, right| left.open_time.total_cmp(&right.open_time));
    bars.dedup_by(|later, earlier| (later.open_time - earlier.open_time).abs() < 1.0);
    bars
}

/// Parse `GET /api/v2/spot/market/candles?granularity=1min`. Rows are
/// `[open time ms, open, high, low, close, base volume, USDT volume, quote
/// volume]`; the newest is in progress and is dropped.
pub fn parse_bitget_minute_candles(body: &Value, now: f64) -> Result<Vec<MinuteBar>, String> {
    if let Some(code) = body.get("code").and_then(Value::as_str)
        && code != "00000"
    {
        let message = body.get("msg").and_then(Value::as_str).unwrap_or_default();
        return Err(format!("bitget candle response code {code} {message}"));
    }
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "bitget candle response has no data array".to_string())?;
    let bars = rows
        .iter()
        .filter_map(|row| {
            let row = row.as_array()?;
            minute_bar_from(row.first(), row)
        })
        .collect();
    Ok(completed_minute_bars(bars, now))
}

/// Parse `GET /api/v3/klines?interval=1m`; only one-minute rows count.
pub fn parse_binance_minute_klines(body: &Value, now: f64) -> Result<Vec<MinuteBar>, String> {
    let rows = body
        .as_array()
        .ok_or_else(|| "binance kline response is not an array".to_string())?;
    let bars = rows
        .iter()
        .filter_map(|row| {
            let row = row.as_array()?;
            let bar = minute_bar_from(row.first(), row)?;
            let close_time = (json_number(row.get(6))? + 1.0) / 1_000.0;
            ((close_time - bar.open_time - MINUTE_SECONDS).abs() < 1.0).then_some(bar)
        })
        .collect();
    Ok(completed_minute_bars(bars, now))
}

/// Price tick of a Bitget spot pair from `GET /api/v2/spot/public/symbols`.
pub fn parse_bitget_price_tick(body: &Value, pair: &str) -> Option<f64> {
    let row = body
        .get("data")?
        .as_array()?
        .iter()
        .find(|row| row.get("symbol").and_then(Value::as_str) == Some(pair))?;
    let precision = json_number(row.get("pricePrecision"))?;
    (0.0..=18.0)
        .contains(&precision)
        .then(|| 10f64.powi(-(precision as i32)))
}

/// Price tick of a Binance spot pair from `GET /api/v3/exchangeInfo`.
pub fn parse_binance_price_tick(body: &Value, pair: &str) -> Option<f64> {
    let row = body
        .get("symbols")?
        .as_array()?
        .iter()
        .find(|row| row.get("symbol").and_then(Value::as_str) == Some(pair))?;
    row.get("filters")?
        .as_array()?
        .iter()
        .find(|filter| filter.get("filterType").and_then(Value::as_str) == Some("PRICE_FILTER"))
        .and_then(|filter| json_number(filter.get("tickSize")))
        .filter(|tick| *tick > 0.0)
}

impl VenueCandleClient {
    /// The latest completed one-minute bars of `asset`/USDT, oldest first.
    /// Never cached: every call reads the venue.
    pub async fn minute_bars(
        &self,
        exchange: &str,
        asset: &str,
        limit: usize,
    ) -> Result<Vec<MinuteBar>, String> {
        let venue = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self
            .endpoints
            .get(&venue)
            .cloned()
            .ok_or_else(|| format!("no public candle API configured for {venue:?}"))?;
        let pair = usdt_pair(asset).ok_or_else(|| format!("unsupported asset {asset:?}"))?;
        let limit = limit.clamp(2, MINUTE_REQUEST_MAX_LIMIT);
        let path = match api {
            CandleApi::Binance => format!("/api/v3/klines?symbol={pair}&interval=1m&limit={limit}"),
            CandleApi::Bitget => {
                format!("/api/v2/spot/market/candles?symbol={pair}&granularity=1min&limit={limit}")
            }
        };
        let body = self.get_body(&format!("{base_url}{path}")).await?;
        let now = now_ts();
        let bars = match api {
            CandleApi::Binance => parse_binance_minute_klines(&body, now)?,
            CandleApi::Bitget => parse_bitget_minute_candles(&body, now)?,
        };
        if bars.is_empty() {
            return Err("response contained no completed one-minute bars".to_string());
        }
        Ok(bars)
    }

    /// The venue's price tick for `asset`/USDT.
    pub async fn price_tick(&self, exchange: &str, asset: &str) -> Result<f64, String> {
        let venue = exchange.trim().to_ascii_lowercase();
        let (api, base_url) = self
            .endpoints
            .get(&venue)
            .cloned()
            .ok_or_else(|| format!("no public candle API configured for {venue:?}"))?;
        let pair = usdt_pair(asset).ok_or_else(|| format!("unsupported asset {asset:?}"))?;
        let (path, parse): (String, fn(&Value, &str) -> Option<f64>) = match api {
            CandleApi::Binance => (
                format!("/api/v3/exchangeInfo?symbol={pair}"),
                parse_binance_price_tick,
            ),
            CandleApi::Bitget => (
                format!("/api/v2/spot/public/symbols?symbol={pair}"),
                parse_bitget_price_tick,
            ),
        };
        let body = self.get_body(&format!("{base_url}{path}")).await?;
        parse(&body, &pair).ok_or_else(|| format!("no price tick for {pair} on {venue}"))
    }

    async fn get_body(&self, url: &str) -> Result<Value, String> {
        let response = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|error| format!("request failed: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("HTTP {status}"));
        }
        response
            .json::<Value>()
            .await
            .map_err(|error| format!("invalid JSON: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::quantitative::regime::{
        RegimeCadence, RegimeRule, RegimeSignal, completed_daily_bars, evaluate_regime,
    };
    use serde_json::json;

    /// Public Bitget v2 response for SOLUSDT, 1day, limit 5, fetched at
    /// 1796164288 (1 Dec 2026 22:31 UTC). The last row opened at 16:00 UTC
    /// and is still in progress.
    fn bitget_sol() -> Value {
        json!({"code":"00000","msg":"success","requestTime":1796164287985_u64,"data":[
            ["1795795200000","72.15","72.65","70.13","70.7","835709.4099","59746640.707218","59746640.707218"],
            ["1795881600000","70.7","72.3","69.12","72.08","773428.0006","54600441.671883","54600441.671883"],
            ["1795968000000","72.08","72.89","69.75","70.73","753809.8693","53784609.677939","53784609.677939"],
            ["1796054400000","70.73","74.25","70.2","73.45","878697.351","63824747.54082","63824747.54082"],
            ["1796140800000","73.45","73.97","72.92","73.02","190180.6216","13971004.618468","13971004.618468"]
        ]})
    }

    /// Public Binance response for SOLUSDT, 1d, limit 3, fetched at the same
    /// time. The last row is the UTC day in progress.
    fn binance_sol() -> Value {
        json!([
            [
                1795910400000_u64,
                "70.53000000",
                "72.89000000",
                "69.12000000",
                "71.39000000",
                "2089660.72200000",
                1795996799999_u64,
                "148270640.85423000",
                464511,
                "1098715.39400000",
                "77957550.92914000",
                "0"
            ],
            [
                1795996800000_u64,
                "71.39000000",
                "72.86000000",
                "70.16000000",
                "72.57000000",
                "1861227.28200000",
                1796083199999_u64,
                "132938275.42263000",
                526551,
                "973006.61000000",
                "69494018.87646000",
                "0"
            ],
            [
                1796083200000_u64,
                "72.57000000",
                "74.25000000",
                "71.96000000",
                "73.02000000",
                "1979813.95300000",
                1796169599999_u64,
                "145229820.76915000",
                506136,
                "1016899.15300000",
                "74614160.68730000",
                "0"
            ]
        ])
    }

    const FETCHED_AT: f64 = 1_796_164_288.0;

    #[test]
    fn bitget_daily_candles_parse_and_drop_the_day_in_progress() {
        let bars = parse_bitget_daily_candles(&bitget_sol()).unwrap();
        assert_eq!(bars.len(), 5);
        assert_eq!(bars[0].open_time, 1_795_795_200.0);
        assert_eq!(bars[0].close_time, 1_795_881_600.0, "16:00 UTC close");
        assert_eq!(bars[0].close, 70.7);
        let completed = completed_daily_bars(&bars, FETCHED_AT);
        assert_eq!(
            completed.len(),
            4,
            "the 16:00 UTC bar of 1 Dec is in progress"
        );
        assert_eq!(completed.last().unwrap().close, 73.45);
        // SMA(3) of 72.08, 70.73, 73.45 = 72.0867; 73.45 is above it.
        let evaluation = evaluate_regime(
            &bars,
            FETCHED_AT,
            &RegimeRule::CloseAboveSma,
            3,
            &RegimeCadence::Daily,
        );
        assert_eq!(evaluation.signal, RegimeSignal::On);
        assert!((evaluation.sma.unwrap() - (72.08 + 70.73 + 73.45) / 3.0).abs() < 1e-9);

        let error =
            parse_bitget_daily_candles(&json!({"code":"40034","msg":"Parameter does not exist"}))
                .unwrap_err();
        assert!(error.contains("40034"));
        assert!(parse_bitget_daily_candles(&json!({"code":"00000"})).is_err());
        let partial = parse_bitget_daily_candles(
            &json!({"code":"00000","data":[["x"],["1795795200000","1","1","1","0"]]}),
        )
        .unwrap();
        assert!(
            partial.is_empty(),
            "malformed rows and zero closes are skipped"
        );
    }

    #[test]
    fn binance_daily_klines_parse_and_drop_the_day_in_progress() {
        let bars = parse_binance_daily_klines(&binance_sol()).unwrap();
        assert_eq!(bars.len(), 3);
        assert_eq!(bars[2].open_time, 1_796_083_200.0);
        assert_eq!(bars[2].close_time, 1_796_169_600.0, "00:00 UTC close");
        assert_eq!(bars[1].close, 72.57);
        let completed = completed_daily_bars(&bars, FETCHED_AT);
        assert_eq!(completed.len(), 2);
        assert_eq!(completed.last().unwrap().close, 72.57);

        // Non-daily rows (a 4h kline) never enter the series.
        let four_hour = json!([[
            1796083200000_u64,
            "1",
            "1",
            "1",
            "2",
            "1",
            1796097599999_u64,
            "1",
            1,
            "1",
            "1",
            "0"
        ]]);
        assert!(parse_binance_daily_klines(&four_hour).unwrap().is_empty());
        assert!(
            parse_binance_daily_klines(&json!({"code":-1121,"msg":"Invalid symbol."})).is_err()
        );
    }

    #[test]
    fn pairs_are_plain_alphanumeric() {
        assert_eq!(usdt_pair(" sol "), Some("SOLUSDT".to_string()));
        assert_eq!(usdt_pair("SOL&limit=1"), None);
        assert_eq!(usdt_pair(""), None);
        assert!(
            CandleApi::Bitget
                .path("SOLUSDT", 62)
                .ends_with("granularity=1day&limit=62")
        );
        assert!(
            CandleApi::Binance
                .path("SOLUSDT", 62)
                .ends_with("interval=1d&limit=62")
        );
    }

    #[test]
    fn venue_order_prefers_the_holding_venue_then_bitget() {
        let client = VenueCandleClient::new(
            true,
            &HashMap::from([
                ("binance".to_string(), "https://example.invalid".to_string()),
                ("bitget".to_string(), "https://example.invalid".to_string()),
                ("kucoin".to_string(), "https://example.invalid".to_string()),
            ]),
            5.0,
        );
        assert_eq!(
            client.venues_for(Some("Binance")),
            vec!["binance", "bitget"]
        );
        assert_eq!(client.venues_for(None), vec!["bitget", "binance"]);
        assert_eq!(client.venues_for(Some("kucoin")), vec!["bitget", "binance"]);
        assert!(!VenueCandleClient::disabled().is_enabled());
    }

    #[test]
    fn a_cached_series_expires_when_the_next_bar_is_due() {
        let series = DailyBarSeries {
            exchange: "bitget".into(),
            asset: "SOL".into(),
            fetched_at: FETCHED_AT,
            bars: parse_bitget_daily_candles(&bitget_sol()).unwrap(),
        };
        // The in-progress bar closes at 1796227200 (2 Dec 16:00 UTC).
        assert!(series.is_fresh(FETCHED_AT + 3_600.0, 5));
        assert!(!series.is_fresh(1_796_227_200.0 + CANDLE_CLOSE_SETTLE_SECONDS, 5));
        assert!(
            !series.is_fresh(FETCHED_AT + 60.0, 10),
            "too few bars for this request"
        );
    }

    #[tokio::test]
    async fn client_caches_per_series_and_falls_back_to_another_venue() {
        use wiremock::matchers::{method, path, query_param};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let now = now_ts();
        let day = DAY_SECONDS * 1_000.0;
        // 70 completed Bitget bars plus today's, ending at the current time.
        let in_progress_open = ((now * 1_000.0) / day).floor() * day;
        let rows = (0..71)
            .map(|index| {
                let open = in_progress_open - (70 - index) as f64 * day;
                json!([
                    format!("{open:.0}"),
                    "1",
                    "1",
                    "1",
                    format!("{}", 100 + index),
                    "1",
                    "1",
                    "1"
                ])
            })
            .collect::<Vec<_>>();
        let bitget = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/market/candles"))
            .and(query_param("symbol", "SOLUSDT"))
            .and(query_param("granularity", "1day"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"code":"00000","data":rows})),
            )
            .expect(1)
            .mount(&bitget)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/market/candles"))
            .and(query_param("symbol", "XRPUSDT"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_json(json!({"code":"40034","msg":"symbol not found"})),
            )
            .expect(1)
            .mount(&bitget)
            .await;
        let binance = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v3/klines"))
            .and(query_param("symbol", "XRPUSDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(binance_sol()))
            .expect(1)
            .mount(&binance)
            .await;
        let client = VenueCandleClient::new(
            true,
            &HashMap::from([
                ("bitget".to_string(), bitget.uri()),
                ("binance".to_string(), binance.uri()),
            ]),
            5.0,
        );
        let series = client
            .daily_bars_any_venue(Some("bitget"), "sol", 62)
            .await
            .unwrap();
        assert_eq!(series.exchange, "bitget");
        assert_eq!(series.bars.len(), 71);
        let evaluation = evaluate_regime(
            &series.bars,
            now,
            &RegimeRule::CloseAboveSma,
            50,
            &RegimeCadence::Daily,
        );
        assert_eq!(evaluation.completed_bars, 70);
        assert_eq!(evaluation.signal, RegimeSignal::On, "a rising series is on");
        // Second call is served from cache (expect(1) above).
        client.daily_bars("bitget", "SOL", 62).await.unwrap();

        // Bitget fails for XRP, so Binance answers; the failure is cached
        // and not retried immediately (expect(1) on both).
        let series = client
            .daily_bars_any_venue(Some("bitget"), "XRP", 62)
            .await
            .unwrap();
        assert_eq!(series.exchange, "binance");
        let error = client.daily_bars("bitget", "XRP", 62).await.unwrap_err();
        assert!(error.contains("HTTP 400"));
        assert!(client.daily_bars("kucoin", "XRP", 62).await.is_err());
    }

    #[test]
    fn minute_candles_parse_and_drop_the_bar_in_progress() {
        // Bitget rows are newest first; the 22:31 bar is still open at 22:31:30.
        let body = json!({"code":"00000","msg":"success","data":[
            ["1796164260000","73.10","73.20","73.00","73.15","10","731","731"],
            ["1796164200000","73.00","73.12","72.95","73.10","12","876","876"],
            ["1796164140000","73.05","73.08","72.90","73.00","9","657","657"],
            ["1796164080000","bad","73.08","72.90","73.00","9","657","657"]
        ]});
        let bars = parse_bitget_minute_candles(&body, 1_796_164_290.0).unwrap();
        assert_eq!(bars.len(), 2);
        assert!(bars[0].open_time < bars[1].open_time, "oldest first");
        assert_eq!(bars[1].close, 73.10);
        assert!(parse_bitget_minute_candles(&json!({"code":"40034","msg":"x"}), 0.0).is_err());

        let binance = json!([
            [
                1796164140000_u64,
                "73.05",
                "73.08",
                "72.90",
                "73.00",
                "9",
                1796164199999_u64,
                "657",
                1,
                "0",
                "0",
                "0"
            ],
            [
                1796164200000_u64,
                "73.00",
                "73.12",
                "72.95",
                "73.10",
                "9",
                1796164259999_u64,
                "657",
                1,
                "0",
                "0",
                "0"
            ],
            [
                1796164260000_u64,
                "73.10",
                "73.20",
                "73.00",
                "73.15",
                "9",
                1796164319999_u64,
                "657",
                1,
                "0",
                "0",
                "0"
            ],
            [
                1796164260000_u64,
                "73.10",
                "73.20",
                "73.00",
                "73.15",
                "9",
                1796167859999_u64,
                "657",
                1,
                "0",
                "0",
                "0"
            ]
        ]);
        let bars = parse_binance_minute_klines(&binance, 1_796_164_290.0).unwrap();
        assert_eq!(bars.len(), 2, "in-progress and non-minute rows dropped");
        assert_eq!(bars[0].open_time, 1_796_164_140.0);
    }

    #[test]
    fn price_ticks_parse_from_both_venues() {
        let bitget = json!({"code":"00000","data":[{"symbol":"SOLUSDT","pricePrecision":"2"}]});
        assert_eq!(parse_bitget_price_tick(&bitget, "SOLUSDT"), Some(0.01));
        assert_eq!(parse_bitget_price_tick(&bitget, "BTCUSDT"), None);
        let binance = json!({"symbols":[{"symbol":"SOLUSDT","filters":[
            {"filterType":"LOT_SIZE","stepSize":"0.001"},
            {"filterType":"PRICE_FILTER","tickSize":"0.01000000"}
        ]}]});
        assert_eq!(parse_binance_price_tick(&binance, "SOLUSDT"), Some(0.01));
    }
}
