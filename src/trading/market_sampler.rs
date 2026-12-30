//! Dense market sampling of the pairs trading advisories read.
//!
//! The evaluation cycle (every `evaluation_interval_seconds`, 900 s in
//! production) snapshots 20 pairs from a rotating universe, and discovery and
//! pruning reviews add their own candidates every 30 minutes. Each advised pair
//! was therefore observed about once an hour: on 25-29 Dec 2026 the median gap
//! between a pair's lake rows was 3,601 s (p25 1,729 s) across 118 pairs. That
//! left the 60-minute momentum `n/a` in about half of all advisory prompts and
//! dropped 61 % of the one-hour outcome labels for want of a price near the
//! entry or exit time.
//!
//! This loop snapshots every pair an advisory has read in the last
//! `market_sampler_advised_window_seconds`, once every
//! `market_sampler_interval_seconds`. It uses the evaluation cycle's own
//! OctoBot route, freshness filter, venue statistics and lake ingest, so its
//! rows are ordinary full observations, and it never consumes the evaluation's
//! rotation cursor. OctoBot answers these reads from the mark prices its own
//! price workers already keep for these pairs, so the exchanges see no extra
//! requests; the venue statistics come from the shared bulk ticker cache
//! (`venue_ticker_refresh_seconds`).
//!
//! The loop is read-only. It never asks an advisor, decides, or places an
//! order, and a slow tick never delays the evaluation loop.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{sync::watch, task::JoinHandle};
use tracing::{debug, info};

use super::{
    config::TradingConfig,
    datalake::{MarketDataLake, market_feature_key},
    enrich_with_venue_statistics, filter_fresh_market_snapshots, now_ts, observe_risk_samples,
    octobot::{MarketSnapshot, OctobotClient},
    screen_market_observations,
    state::SharedTradingState,
    venue_tickers::VenueTickerClient,
};

/// A market a trading advisory read, and when it last did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdvisedMarket {
    pub exchange: String,
    pub symbol: String,
    pub last_advised_at: f64,
}

/// The markets trading advisories have read, shared by every clone.
///
/// The advisor records the rows of each prompt it builds; the sampler reads
/// the recent ones. The trading state keeps a copy so a restart resumes
/// dense sampling at once instead of waiting for the advisories to name every
/// pair again.
#[derive(Clone, Default)]
pub struct AdvisedMarkets(Arc<Mutex<HashMap<String, AdvisedMarket>>>);

impl AdvisedMarkets {
    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<String, AdvisedMarket>> {
        // The map holds no invariant a panicking writer could break.
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn upsert(entries: &mut HashMap<String, AdvisedMarket>, market: AdvisedMarket) {
        if market.exchange.trim().is_empty()
            || market.symbol.trim().is_empty()
            || !market.last_advised_at.is_finite()
        {
            return;
        }
        let key = market_feature_key(&market.exchange, &market.symbol);
        match entries.get_mut(&key) {
            Some(existing) if existing.last_advised_at >= market.last_advised_at => {}
            Some(existing) => existing.last_advised_at = market.last_advised_at,
            None => {
                entries.insert(key, market);
            }
        }
    }

    /// Record that an advisory prompt is about to carry these markets.
    pub fn record(&self, snapshots: &[MarketSnapshot], at: f64) {
        let mut entries = self.entries();
        for snapshot in snapshots {
            Self::upsert(
                &mut entries,
                AdvisedMarket {
                    exchange: snapshot.exchange.clone(),
                    symbol: snapshot.symbol.clone(),
                    last_advised_at: at,
                },
            );
        }
    }

    /// Restore markets recorded before a restart.
    pub fn seed(&self, markets: impl IntoIterator<Item = AdvisedMarket>) {
        let mut entries = self.entries();
        for market in markets {
            Self::upsert(&mut entries, market);
        }
    }

    /// Markets advised at or after `since`, most recently advised first, at
    /// most `limit` of them. Older entries are forgotten.
    pub fn recent(&self, since: f64, limit: usize) -> Vec<AdvisedMarket> {
        let mut entries = self.entries();
        entries.retain(|_, market| market.last_advised_at >= since);
        let mut markets = entries.values().cloned().collect::<Vec<_>>();
        markets.sort_by(|left, right| {
            right
                .last_advised_at
                .total_cmp(&left.last_advised_at)
                .then_with(|| left.exchange.cmp(&right.exchange))
                .then_with(|| left.symbol.cmp(&right.symbol))
        });
        markets.truncate(limit);
        markets
    }
}

/// What one sampling tick did, for the debug log and tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplerTickSummary {
    pub targets: usize,
    pub fetched: usize,
    pub fresh: usize,
    /// Fresh by fetch time but stale by observation (kept in the lake, flagged).
    pub stale: usize,
    pub persisted: usize,
    pub file_error: Option<String>,
    pub postgres_error: Option<String>,
}

/// Snapshot the recently advised markets once and add them to the lake.
pub(super) async fn sample_once(
    config: &TradingConfig,
    state: &SharedTradingState,
    octobot: &OctobotClient,
    venue_tickers: &VenueTickerClient,
    lake: &MarketDataLake,
    advised: &AdvisedMarkets,
    now: f64,
) -> SamplerTickSummary {
    let since = now - config.market_sampler_advised_window_seconds as f64;
    let markets = advised.recent(since, config.market_sampler_max_pairs);
    let targets = markets
        .iter()
        .map(|market| (market.exchange.clone(), market.symbol.clone()))
        .collect::<Vec<_>>();
    let mut summary = SamplerTickSummary {
        targets: targets.len(),
        ..SamplerTickSummary::default()
    };
    if targets.is_empty() {
        return summary;
    }
    let fetched = octobot.get_market_snapshots_for_targets(&targets).await;
    summary.fetched = fetched.len();
    let snapshots = filter_fresh_market_snapshots(fetched, config.market_snapshot_ttl_seconds);
    if snapshots.is_empty() {
        return summary;
    }
    // The sampler is the densest reader, so it does most of the observation
    // bookkeeping. The lake keeps stale rows too, flagged, as evidence.
    let (fresh, stale, screen) = screen_market_observations(state, venue_tickers, snapshots).await;
    summary.fresh = fresh.len();
    summary.stale = stale.len();
    debug_assert_eq!(screen.screened, fresh.len() + stale.len());
    observe_risk_samples(state, &fresh, config).await;
    let mut snapshots = fresh;
    snapshots.extend(stale);
    enrich_with_venue_statistics(venue_tickers, &mut snapshots).await;
    let ingest = lake.ingest_snapshots(&snapshots).await;
    summary.persisted = ingest.persisted;
    summary.file_error = ingest.file_error;
    summary.postgres_error = ingest.postgres_error;
    summary
}

/// Start the sampling loop, or return `None` when it is disabled
/// (`market_sampler_interval_seconds: 0`) or there is no lake to fill.
pub(super) fn spawn_sampler_loop(
    config: Arc<TradingConfig>,
    state: SharedTradingState,
    octobot: OctobotClient,
    venue_tickers: VenueTickerClient,
    lake: Option<MarketDataLake>,
    advised: AdvisedMarkets,
    mut shutdown: watch::Receiver<()>,
) -> Option<JoinHandle<()>> {
    let lake = lake?;
    if config.market_sampler_interval_seconds == 0 {
        return None;
    }
    let period = Duration::from_secs(config.market_sampler_interval_seconds);
    info!(
        interval_seconds = config.market_sampler_interval_seconds,
        advised_window_seconds = config.market_sampler_advised_window_seconds,
        max_pairs = config.market_sampler_max_pairs,
        "trading: dense sampling of advised markets enabled"
    );
    Some(tokio::spawn(async move {
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                _ = tick.tick() => {},
            }
            let now = now_ts();
            // A tick never runs into the next one: a stalled OctoBot costs
            // one interval's samples, not a backlog.
            let sample = tokio::time::timeout(
                period,
                sample_once(
                    &config,
                    &state,
                    &octobot,
                    &venue_tickers,
                    &lake,
                    &advised,
                    now,
                ),
            );
            let result = tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                result = sample => result,
            };
            // Keep the durable copy current; the evaluation loop persists it.
            let since = now - config.market_sampler_advised_window_seconds as f64;
            let markets = advised.recent(since, usize::MAX);
            state.0.lock().await.advised_markets = markets;
            match result {
                Ok(summary) => {
                    debug!(?summary, "trading: dense market sampling tick");
                    if summary.file_error.is_some() || summary.postgres_error.is_some() {
                        state
                            .log(
                                "warn",
                                "market_datalake",
                                "Dense market sampling could not persist every snapshot",
                                serde_json::json!({
                                    "targets": summary.targets,
                                    "fresh": summary.fresh,
                                    "persisted": summary.persisted,
                                    "file_error": summary.file_error,
                                    "postgres_error": summary.postgres_error,
                                }),
                            )
                            .await;
                    }
                }
                Err(_) => {
                    state
                        .log(
                            "warn",
                            "market_datalake",
                            "Dense market sampling tick exceeded its interval; its samples were dropped",
                            serde_json::json!({
                                "interval_seconds": config.market_sampler_interval_seconds,
                            }),
                        )
                        .await;
                }
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(exchange: &str, symbol: &str) -> MarketSnapshot {
        MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price: 1.0,
            ..MarketSnapshot::default()
        }
    }

    #[test]
    fn recent_lists_the_latest_advisories_first_and_forgets_old_ones() {
        let advised = AdvisedMarkets::default();
        advised.record(&[snapshot("binance", "BTC/USDT")], 100.0);
        advised.record(
            &[
                snapshot("bitget", "ETH/USDT"),
                snapshot("Binance", "btc/usdt"),
            ],
            200.0,
        );
        advised.record(&[snapshot("bitget", "SOL/USDT")], 50.0);

        let recent = advised.recent(60.0, 10);
        let names = recent
            .iter()
            .map(|market| format!("{}/{}", market.exchange, market.symbol))
            .collect::<Vec<_>>();
        // The same market under another spelling is one entry, and its
        // latest advisory time wins.
        assert_eq!(names, ["binance/BTC/USDT", "bitget/ETH/USDT"]);
        assert_eq!(recent[0].last_advised_at, 200.0);
        // SOL was advised before the window and is forgotten for good.
        assert!(
            advised
                .recent(0.0, 10)
                .iter()
                .all(|m| m.symbol != "SOL/USDT")
        );
    }

    #[test]
    fn recent_is_capped_and_an_earlier_record_never_rewinds_a_market() {
        let advised = AdvisedMarkets::default();
        advised.record(&[snapshot("binance", "A/USDT")], 300.0);
        advised.record(&[snapshot("binance", "B/USDT")], 200.0);
        advised.record(&[snapshot("binance", "C/USDT")], 100.0);
        advised.record(&[snapshot("binance", "A/USDT")], 10.0);

        let recent = advised.recent(0.0, 2);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].symbol, "A/USDT");
        assert_eq!(recent[0].last_advised_at, 300.0);
        assert_eq!(recent[1].symbol, "B/USDT");
    }

    #[test]
    fn seeded_markets_survive_a_restart_and_merge_with_new_ones() {
        let before = AdvisedMarkets::default();
        before.record(&[snapshot("bitget", "XRP/USDT")], 500.0);
        let persisted = before.recent(0.0, usize::MAX);
        let restored: Vec<AdvisedMarket> =
            serde_json::from_value(serde_json::to_value(&persisted).unwrap()).unwrap();

        let after = AdvisedMarkets::default();
        after.seed(restored);
        after.record(&[snapshot("bitget", "XRP/USDT")], 400.0);
        after.record(&[snapshot("bitget", "ADA/USDT")], 600.0);
        let recent = after.recent(0.0, usize::MAX);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[1].symbol, "XRP/USDT");
        assert_eq!(recent[1].last_advised_at, 500.0);
    }

    /// One tick asks OctoBot only for listed markets advised inside the
    /// window, and stores each answer in the lake as a full observation.
    #[tokio::test]
    async fn a_tick_samples_recently_advised_listed_markets_into_the_lake() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"exchange_name":"binance","exchange_id":"binance-id"}),
            ))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!([{
                    "name":"binance","exchange_id":"binance-id","enabled":true,
                    "symbols":["BTC/USDT","ETH/USDT"]
                }])),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"last":50000,"timestamp":now_ts()})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance</a>"#,
            ))
            .mount(&server)
            .await;

        let temp = tempfile::tempdir().unwrap();
        let lake_path = temp.path().join("lake.jsonl");
        let mut config = TradingConfig {
            market_datalake_file_path: lake_path.to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        config.normalize();
        let lake = MarketDataLake::new(&config, None, SharedTradingState::new(10, 10)).await;
        let octobot = OctobotClient::new(&server.uri(), None, 5.0);
        let venue_tickers = VenueTickerClient::new(false, &HashMap::new(), 300.0, 5.0, 2.0);

        let now = now_ts();
        let advised = AdvisedMarkets::default();
        advised.record(&[snapshot("binance", "BTC/USDT")], now - 60.0);
        // Not listed on the venue: never probed.
        advised.record(&[snapshot("binance", "DOGE/USDT")], now - 60.0);
        // Listed, but last advised before the window.
        advised.record(
            &[snapshot("binance", "ETH/USDT")],
            now - config.market_sampler_advised_window_seconds as f64 - 60.0,
        );

        let state = SharedTradingState::new(10, 10);
        let summary = sample_once(
            &config,
            &state,
            &octobot,
            &venue_tickers,
            &lake,
            &advised,
            now,
        )
        .await;
        assert_eq!(summary.targets, 2);
        assert_eq!(summary.fetched, 1);
        assert_eq!(summary.fresh, 1);
        assert_eq!(summary.persisted, 1);
        assert_eq!(summary.file_error, None);

        let ticker_queries = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .filter(|request| request.url.path() == "/api/market/ticker")
            .map(|request| request.url.query().unwrap_or_default().to_string())
            .collect::<Vec<_>>();
        assert_eq!(ticker_queries.len(), 1, "{ticker_queries:?}");
        assert!(ticker_queries[0].contains("BTC"), "{ticker_queries:?}");

        let rows = std::fs::read_to_string(&lake_path).unwrap();
        let rows = rows.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 1);
        let row: serde_json::Value = serde_json::from_str(rows[0]).unwrap();
        assert_eq!(row["symbol"], "BTC/USDT");
        assert_eq!(row["price"], 50000.0);
        assert_eq!(row["observation_time_contract"], 4);
    }

    #[test]
    fn blank_or_non_finite_records_are_ignored() {
        let advised = AdvisedMarkets::default();
        advised.record(&[snapshot("", "BTC/USDT"), snapshot("binance", " ")], 1.0);
        advised.record(&[snapshot("binance", "BTC/USDT")], f64::NAN);
        assert!(advised.recent(f64::MIN, usize::MAX).is_empty());
    }
}
