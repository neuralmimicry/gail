//! Incremental market datalake for trading decisions.
//!
//! Gail ingests live OctoBot snapshots each cycle, stores them durably
//! (JSONL + optional Postgres), and derives historical features without
//! re-pulling full historical datasets on every evaluation.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    env,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tokio::{
    fs::{self, OpenOptions},
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    sync::{Mutex, mpsc},
};
use tracing::{debug, warn};

use super::{
    config::TradingConfig,
    octobot::{MarketMicrostructure, MarketSnapshot},
    quantitative::backtest::{NativeBacktestConfig, QuantBacktestFrame},
    state::SharedTradingState,
};

const POSTGRES_PRUNE_INTERVAL_SECONDS: f64 = 3_600.0;
// v4: every `*_24h` field is a trailing-day aggregate. v3 live rows summed the
// dashboard's whole candle series (weeks of candles) and v3 bootstrap rows held
// one candle's volume and range, so neither may feed v4 statistics or replay;
// their price and time still feed price history (see below).
const MARKET_DATALAKE_SCHEMA_VERSION: u32 = 4;
/// Older observation contracts whose price and observation time are sound,
/// listed explicitly: a schema bump must decide whether the outgoing contract
/// joins this list, never demote it by arithmetic. v3 fixed observation
/// times; only its `*_24h` aggregates were wrong. Rows on these contracts
/// feed price history only: their `*_24h` fields and microstructure are
/// dropped when they are loaded, they never become native replay frames,
/// and neither realised volatility nor the sample count includes them.
/// Excluding them outright left every symbol with history only from the v4
/// cut-over (30 Nov 2026), so no 60-day momentum or drawdown existed for any
/// live-sampled symbol.
const MARKET_DATALAKE_PRICE_ONLY_CONTRACTS: [i32; 1] = [3];
// Postgres is an optional mirror for the append-only file lake. Database
// startup, reads and writes all run outside evaluation and decision tasks.
const MARKET_DATALAKE_POSTGRES_OPERATION_TIMEOUT_SECONDS: u64 = 30;
const MARKET_DATALAKE_POSTGRES_MIRROR_QUEUE_CAPACITY: usize = 32;
const MARKET_DATALAKE_POSTGRES_MIRROR_BATCH_SIZE: usize = 500;
const MARKET_DATALAKE_POSTGRES_MIRROR_RETRIES: usize = 2;
const MARKET_DATALAKE_POSTGRES_MIRROR_RETRY_DELAY_SECONDS: u64 = 1;
/// A span-labelled feature (a window's momentum, the drawdown from the window
/// peak) is reported only when the samples inside the window reach back over
/// at least this share of it. Without the check a symbol with 21 hours of
/// history reported a "60-day" momentum and drawdown, while a bootstrapped
/// symbol reported the real 60-day values, so scorecards compared different
/// horizons under one label. The slack admits sparse sampling at the window
/// edge, such as one daily or hourly candle.
const HISTORY_WINDOW_MIN_COVERAGE: f64 = 0.9;
/// Return step of [`realized_volatility_pct`]. One hour was the typical gap
/// between a symbol's samples before the dense sampler (median 3,601 s,
/// 25-29 Dec 2026), so hourly returns keep the volatility on the scale the
/// advisors, quant thresholds and ELM data have seen, whatever the sampling.
const VOLATILITY_RETURN_STEP_SECONDS: f64 = 3_600.0;

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MarketSample {
    /// Version of the observation contract. Pre-v3 history could stamp a
    /// candle close at its open or fabricate a missing time. Pre-v4 rows
    /// labelled whole-series or single-candle aggregates as 24h statistics.
    /// Retain those rows for audit. Pre-v3 rows never reload; v3 rows reload
    /// as price-only history ([`MARKET_DATALAKE_PRICE_ONLY_CONTRACTS`])
    /// and never as native validation frames.
    pub observation_time_contract: i32,
    pub exchange: String,
    pub symbol: String,
    pub captured_ts: f64,
    pub captured_bucket: i64,
    pub price: f64,
    pub price_change_pct_24h: Option<f64>,
    pub volume_24h: Option<f64>,
    pub high_24h: Option<f64>,
    pub low_24h: Option<f64>,
    /// Point-in-time executable-market and derivatives telemetry.  Persisting
    /// this alongside price prevents native replay from silently reverting to
    /// static spread and slippage assumptions.
    pub microstructure: MarketMicrostructure,
}

impl Default for MarketSample {
    fn default() -> Self {
        Self {
            observation_time_contract: 0,
            exchange: String::new(),
            symbol: String::new(),
            captured_ts: 0.0,
            captured_bucket: 0,
            price: 0.0,
            price_change_pct_24h: None,
            volume_24h: None,
            high_24h: None,
            low_24h: None,
            microstructure: MarketMicrostructure::default(),
        }
    }
}

/// Contracts the lake reloads: the current one, then the price-only ones.
fn reloadable_contracts() -> Vec<i32> {
    std::iter::once(MARKET_DATALAKE_SCHEMA_VERSION as i32)
        .chain(MARKET_DATALAKE_PRICE_ONLY_CONTRACTS)
        .collect()
}

impl MarketSample {
    /// A sample on the current contract: every field may be read.
    fn is_full_observation(&self) -> bool {
        self.observation_time_contract == MARKET_DATALAKE_SCHEMA_VERSION as i32
    }

    /// A sample whose contract vouches for its price and time only.
    fn is_price_only(&self) -> bool {
        MARKET_DATALAKE_PRICE_ONLY_CONTRACTS.contains(&self.observation_time_contract)
    }

    /// Whether this sample should hold its bucket in place of `current`: a
    /// full observation over a price-only one, then the later observation.
    fn supersedes(&self, current: &MarketSample) -> bool {
        (self.is_full_observation(), self.captured_ts)
            > (current.is_full_observation(), current.captured_ts)
    }
}

/// A stored row as decision history, or `None` when its contract is not
/// trusted even for its price. Price-only rows keep their contract number,
/// so they stay recognisable, and lose every field their contract got wrong.
fn history_sample(sample: MarketSample) -> Option<MarketSample> {
    if sample.is_full_observation() {
        return Some(sample);
    }
    if !sample.is_price_only() {
        return None;
    }
    Some(MarketSample {
        price_change_pct_24h: None,
        volume_24h: None,
        high_24h: None,
        low_24h: None,
        microstructure: MarketMicrostructure::default(),
        ..sample
    })
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MarketHistoricalFeatures {
    pub samples: usize,
    pub first_ts: Option<f64>,
    pub last_ts: Option<f64>,
    /// Seconds between the oldest and newest sample in the long window. A
    /// windowed feature is `None` when this does not cover that window.
    pub span_seconds: Option<f64>,
    pub freshness_seconds: Option<f64>,
    pub momentum_short_pct: Option<f64>,
    pub momentum_mid_pct: Option<f64>,
    pub momentum_long_pct: Option<f64>,
    /// Standard deviation of one-hour log returns, in percent, over the long
    /// window ([`realized_volatility_pct`]). It does not depend on how often
    /// a symbol is sampled.
    pub volatility_pct: Option<f64>,
    pub drawdown_pct: Option<f64>,
    pub volume_ratio_short_long: Option<f64>,
    /// [`Self::volatility_pct`] over the last day instead of the long window.
    /// Not shown to advisors or models; the risk gate and the reversal shadow
    /// arms read it.
    pub volatility_day_pct: Option<f64>,
    /// Price change over the last four hours, for the reversal shadow arms.
    pub momentum_four_hour_pct: Option<f64>,
}

impl MarketHistoricalFeatures {
    pub fn momentum_signal(&self) -> f64 {
        let mut weighted_sum = 0.0;
        let mut total_weight = 0.0;
        for (weight, value) in [
            (0.55, self.momentum_short_pct),
            (0.30, self.momentum_mid_pct),
            (0.15, self.momentum_long_pct),
        ] {
            if let Some(value) = value {
                weighted_sum += weight * value;
                total_weight += weight;
            }
        }
        if total_weight <= f64::EPSILON {
            0.0
        } else {
            ((weighted_sum / total_weight) / 8.0).clamp(-1.0, 1.0)
        }
    }

    pub fn volume_regime_ratio(&self) -> f64 {
        self.volume_ratio_short_long.unwrap_or(1.0).clamp(0.0, 3.0)
    }

    pub fn risk_pressure(&self) -> f64 {
        let volatility_component = (self.volatility_pct.unwrap_or(0.0).abs() / 8.0).clamp(0.0, 1.0);
        let drawdown_component = (self.drawdown_pct.unwrap_or(0.0).abs() / 15.0).clamp(0.0, 1.0);
        (volatility_component * 0.65 + drawdown_component * 0.35).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MarketIngestSummary {
    pub received: usize,
    pub persisted: usize,
    pub deduplicated: usize,
    pub file_error: Option<String>,
    pub postgres_error: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MarketDataLakeBootstrapReport {
    pub reason: String,
    pub symbols_attempted: usize,
    pub symbols_with_history: usize,
    pub time_frames: Vec<String>,
    pub snapshots_received: usize,
    pub snapshots_persisted: usize,
    pub snapshots_deduplicated: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct MarketDataLakeMetadata {
    pub schema_version: u32,
    pub build_id: String,
    pub last_bootstrap_started_at: Option<f64>,
    pub last_bootstrap_completed_at: Option<f64>,
    pub last_bootstrap_status: Option<String>,
    pub last_bootstrap_reason: Option<String>,
    pub last_bootstrap_error: Option<String>,
    pub bootstrap_symbols_attempted: usize,
    pub bootstrap_symbols_with_history: usize,
    pub bootstrap_snapshots_persisted: usize,
}

#[derive(Clone)]
pub struct MarketDataLake {
    config: Arc<MarketDataLakeConfig>,
    state: Arc<Mutex<MarketDataLakeState>>,
    postgres_mirror_tx: Option<mpsc::Sender<PostgresMirrorTask>>,
    log_state: SharedTradingState,
}

enum PostgresMirrorTask {
    Persist(Vec<MarketSample>),
    PersistMetadata(MarketDataLakeMetadata),
    LoadSymbols {
        symbols: Vec<(String, String)>,
        since_ts: f64,
    },
}

#[derive(Clone)]
struct MarketDataLakeConfig {
    file_path: PathBuf,
    metadata_path: PathBuf,
    postgres_dsn: Option<String>,
    retention_days: u32,
    bucket_seconds: u64,
    short_window_seconds: u64,
    mid_window_seconds: u64,
    long_window_seconds: u64,
    min_samples: usize,
}

impl MarketDataLakeConfig {
    fn from_trading_config(trading_config: &TradingConfig, postgres_dsn: Option<String>) -> Self {
        Self {
            file_path: PathBuf::from(trading_config.market_datalake_file_path.clone()),
            metadata_path: metadata_path_for(Path::new(&trading_config.market_datalake_file_path)),
            postgres_dsn,
            retention_days: trading_config.market_datalake_retention_days,
            bucket_seconds: trading_config.market_datalake_bucket_seconds.max(1),
            short_window_seconds: trading_config.market_datalake_short_window_minutes * 60,
            mid_window_seconds: trading_config.market_datalake_mid_window_hours * 3_600,
            long_window_seconds: trading_config.market_datalake_long_window_days * 86_400,
            min_samples: trading_config.market_datalake_min_samples.max(2),
        }
    }

    fn retention_seconds(&self) -> f64 {
        self.retention_days as f64 * 86_400.0
    }

    fn cache_horizon_seconds(&self) -> f64 {
        let long = self.long_window_seconds as f64;
        let retention = self.retention_seconds();
        (long * 2.0).min(retention).max(long)
    }
}

#[derive(Default)]
struct MarketDataLakeState {
    samples_by_symbol: HashMap<String, VecDeque<MarketSample>>,
    loaded_symbols: HashSet<String>,
    last_postgres_prune_at: f64,
    metadata: MarketDataLakeMetadata,
    current_build_id: String,
    bootstrap_required: bool,
    bootstrap_reason: Option<String>,
}

pub fn market_feature_key(exchange: &str, symbol: &str) -> String {
    format!(
        "{}|{}",
        normalize_exchange(exchange),
        normalize_symbol(symbol)
    )
}

impl MarketDataLake {
    pub async fn new(
        trading_config: &TradingConfig,
        postgres_dsn: Option<String>,
        log_state: SharedTradingState,
    ) -> Self {
        let config = Arc::new(MarketDataLakeConfig::from_trading_config(
            trading_config,
            postgres_dsn,
        ));
        let current_build_id = current_build_id();
        let metadata = load_metadata_from_file(&config).await.unwrap_or_default();
        let bootstrap_reason = compute_bootstrap_reason(&metadata, &current_build_id);
        let state = Arc::new(Mutex::new(MarketDataLakeState {
            samples_by_symbol: HashMap::new(),
            loaded_symbols: HashSet::new(),
            last_postgres_prune_at: 0.0,
            metadata,
            current_build_id,
            bootstrap_required: bootstrap_reason.is_some(),
            bootstrap_reason,
        }));
        let (postgres_mirror_tx, postgres_mirror_rx) = if config.postgres_dsn.is_some() {
            let (sender, receiver) = mpsc::channel(MARKET_DATALAKE_POSTGRES_MIRROR_QUEUE_CAPACITY);
            (Some(sender), Some(receiver))
        } else {
            (None, None)
        };
        let lake = Self {
            config,
            state,
            postgres_mirror_tx,
            log_state,
        };
        if let Some(receiver) = postgres_mirror_rx {
            let worker = Self {
                config: lake.config.clone(),
                state: lake.state.clone(),
                postgres_mirror_tx: None,
                log_state: lake.log_state.clone(),
            };
            tokio::spawn(async move {
                worker.run_postgres_mirror_worker(receiver).await;
            });
        }
        lake
    }

    pub async fn bootstrap_required_reason(&self) -> Option<String> {
        let state = self.state.lock().await;
        state.bootstrap_reason.clone()
    }

    pub async fn mark_bootstrap_completed(&self, report: &MarketDataLakeBootstrapReport) {
        let mut state = self.state.lock().await;
        state.bootstrap_required = false;
        state.bootstrap_reason = None;
        state.metadata.schema_version = MARKET_DATALAKE_SCHEMA_VERSION;
        state.metadata.build_id = state.current_build_id.clone();
        state.metadata.last_bootstrap_completed_at = Some(now_ts());
        state.metadata.last_bootstrap_status = Some("ok".to_string());
        state.metadata.last_bootstrap_error = None;
        state.metadata.last_bootstrap_reason = Some(report.reason.clone());
        state.metadata.bootstrap_symbols_attempted = report.symbols_attempted;
        state.metadata.bootstrap_symbols_with_history = report.symbols_with_history;
        state.metadata.bootstrap_snapshots_persisted = report.snapshots_persisted;
        let metadata = state.metadata.clone();
        drop(state);
        self.persist_metadata(&metadata).await;
    }

    pub async fn mark_bootstrap_started(&self, reason: &str) {
        let mut state = self.state.lock().await;
        state.metadata.schema_version = MARKET_DATALAKE_SCHEMA_VERSION;
        state.metadata.last_bootstrap_started_at = Some(now_ts());
        state.metadata.last_bootstrap_status = Some("running".to_string());
        state.metadata.last_bootstrap_error = None;
        state.metadata.last_bootstrap_reason = Some(reason.to_string());
        let metadata = state.metadata.clone();
        drop(state);
        self.persist_metadata(&metadata).await;
    }

    pub async fn mark_bootstrap_failed(&self, reason: &str, error: &str) {
        let mut state = self.state.lock().await;
        state.bootstrap_required = true;
        state.bootstrap_reason = Some(reason.to_string());
        state.metadata.schema_version = MARKET_DATALAKE_SCHEMA_VERSION;
        state.metadata.last_bootstrap_started_at = Some(now_ts());
        state.metadata.last_bootstrap_status = Some("failed".to_string());
        state.metadata.last_bootstrap_error = Some(truncate(error, 900));
        state.metadata.last_bootstrap_reason = Some(reason.to_string());
        let metadata = state.metadata.clone();
        drop(state);
        self.persist_metadata(&metadata).await;
    }

    async fn persist_metadata(&self, metadata: &MarketDataLakeMetadata) {
        if let Err(error) = persist_metadata_file(&self.config.metadata_path, metadata).await {
            warn!(
                error = %error,
                "trading: failed to persist authoritative market datalake metadata file"
            );
            self.log_state
                .log(
                    "warn",
                    "market_datalake",
                    "Failed to persist authoritative market datalake metadata file",
                    serde_json::json!({ "error": truncate(&error, 700) }),
                )
                .await;
            return;
        }
        if let Some(sender) = &self.postgres_mirror_tx
            && let Err(error) =
                sender.try_send(PostgresMirrorTask::PersistMetadata(metadata.clone()))
        {
            let reason = match error {
                mpsc::error::TrySendError::Full(_) => "queue is full",
                mpsc::error::TrySendError::Closed(_) => "worker is unavailable",
            };
            warn!(
                reason,
                "trading: Postgres metadata mirror was deferred; file metadata remains authoritative"
            );
            self.log_state
                .log(
                    "warn",
                    "market_datalake",
                    "Postgres metadata mirror was deferred; file metadata remains authoritative",
                    serde_json::json!({ "reason": reason }),
                )
                .await;
        }
    }

    pub async fn ingest_snapshots(&self, snapshots: &[MarketSnapshot]) -> MarketIngestSummary {
        if snapshots.is_empty() {
            return MarketIngestSummary::default();
        }

        let mut dedupe: HashMap<String, MarketSample> = HashMap::new();
        let mut received = 0usize;
        for snapshot in snapshots {
            received += 1;
            let Some(sample) = sample_from_snapshot(snapshot, self.config.bucket_seconds) else {
                continue;
            };
            let dedupe_key = format!(
                "{}#{}",
                market_feature_key(&sample.exchange, &sample.symbol),
                sample.captured_bucket
            );
            match dedupe.get(&dedupe_key) {
                Some(previous) if previous.captured_ts >= sample.captured_ts => {}
                _ => {
                    dedupe.insert(dedupe_key, sample);
                }
            }
        }

        let mut samples = dedupe.into_values().collect::<Vec<_>>();
        samples.sort_by(|left, right| {
            market_feature_key(&left.exchange, &left.symbol)
                .cmp(&market_feature_key(&right.exchange, &right.symbol))
                .then_with(|| left.captured_bucket.cmp(&right.captured_bucket))
        });

        let mut summary = MarketIngestSummary {
            received,
            persisted: 0,
            deduplicated: received.saturating_sub(samples.len()),
            file_error: None,
            postgres_error: None,
        };

        if samples.is_empty() {
            return summary;
        }

        self.merge_samples_into_cache(&samples).await;

        let file_persisted = match append_samples_to_file(&self.config.file_path, &samples).await {
            Ok(()) => {
                summary.persisted = samples.len();
                true
            }
            Err(error) => {
                warn!(
                    error = %error,
                    path = %self.config.file_path.display(),
                    "trading: failed to append market datalake file records"
                );
                summary.file_error = Some(error);
                false
            }
        };

        if file_persisted && let Some(sender) = &self.postgres_mirror_tx {
            let batches = samples
                .chunks(MARKET_DATALAKE_POSTGRES_MIRROR_BATCH_SIZE)
                .collect::<Vec<_>>();
            for (index, batch) in batches.iter().enumerate() {
                if let Err(error) = sender.try_send(PostgresMirrorTask::Persist(batch.to_vec())) {
                    let reason = match error {
                        mpsc::error::TrySendError::Full(_) => "queue is full",
                        mpsc::error::TrySendError::Closed(_) => "worker is unavailable",
                    };
                    summary.postgres_error = Some(format!(
                        "market datalake Postgres mirror {reason}; file lake remains authoritative"
                    ));
                    self.log_state
                        .log(
                            "warn",
                            "market_datalake",
                            "Postgres mirror queue rejected a batch; file lake remains authoritative",
                            serde_json::json!({
                                "reason": reason,
                                "samples": batch.len(),
                                "unmirrored_samples": batches[index..].iter().map(|items| items.len()).sum::<usize>(),
                                "queue_capacity": MARKET_DATALAKE_POSTGRES_MIRROR_QUEUE_CAPACITY,
                            }),
                        )
                        .await;
                    break;
                }
            }
        }

        summary
    }

    pub async fn features_for_snapshots(
        &self,
        snapshots: &[MarketSnapshot],
    ) -> HashMap<String, MarketHistoricalFeatures> {
        let symbols = snapshots
            .iter()
            .map(|snapshot| (snapshot.exchange.clone(), snapshot.symbol.clone()))
            .collect::<Vec<_>>();
        self.ensure_symbols_loaded(&symbols).await;

        let mut out = HashMap::new();
        for snapshot in snapshots {
            let key = market_feature_key(&snapshot.exchange, &snapshot.symbol);
            let samples = {
                let state = self.state.lock().await;
                state
                    .samples_by_symbol
                    .get(&key)
                    .map(|items| items.iter().cloned().collect::<Vec<_>>())
            };
            if let Some(samples) = samples
                && let Some(features) = compute_features(&samples, now_ts(), &self.config)
            {
                out.insert(key, features);
            }
        }
        out
    }

    /// Materialise look-ahead-safe frames for Gail's native quant backtester.
    ///
    /// The in-memory sample cache is copied while holding the asynchronous
    /// mutex; feature construction is then moved to a blocking worker and
    /// parallelised by symbol.  The live ingestion path is therefore never
    /// held up by historical replay calculations.
    pub async fn native_backtest_frames(
        &self,
        backtest_config: &NativeBacktestConfig,
    ) -> Result<Vec<QuantBacktestFrame>, String> {
        let samples_by_symbol = {
            let state = self.state.lock().await;
            state
                .samples_by_symbol
                .iter()
                .map(|(key, samples)| (key.clone(), samples.iter().cloned().collect::<Vec<_>>()))
                .collect::<HashMap<_, _>>()
        };
        let lake_config = (*self.config).clone();
        let mut replay_config = backtest_config.clone();
        replay_config.normalise();
        tokio::task::spawn_blocking(move || {
            build_native_backtest_frames(samples_by_symbol, &lake_config, &replay_config)
        })
        .await
        .map_err(|error| format!("native backtest frame worker failed: {error}"))
    }

    pub async fn features_for_symbol(
        &self,
        exchange: &str,
        symbol: &str,
    ) -> Option<MarketHistoricalFeatures> {
        self.ensure_symbols_loaded(&[(exchange.to_string(), symbol.to_string())])
            .await;
        let key = market_feature_key(exchange, symbol);
        let samples = {
            let state = self.state.lock().await;
            state
                .samples_by_symbol
                .get(&key)
                .map(|items| items.iter().cloned().collect::<Vec<_>>())
        }?;
        compute_features(&samples, now_ts(), &self.config)
    }

    async fn ensure_symbols_loaded(&self, symbols: &[(String, String)]) {
        let mut targets = HashMap::<String, (String, String)>::new();
        {
            let mut state = self.state.lock().await;
            for (exchange, symbol) in symbols {
                let exchange = normalize_exchange(exchange);
                let symbol = normalize_symbol(symbol);
                let key = market_feature_key(&exchange, &symbol);
                if state.loaded_symbols.insert(key.clone()) {
                    targets.insert(key, (exchange, symbol));
                }
            }
        }
        if targets.is_empty() {
            return;
        }

        let since_ts = now_ts() - self.config.retention_seconds();
        let target_keys = targets.keys().cloned().collect::<HashSet<_>>();
        match load_samples_from_file(&self.config.file_path, &target_keys, since_ts).await {
            Ok(samples) => {
                if !samples.is_empty() {
                    self.merge_samples_into_cache(&samples).await;
                }
            }
            Err(error) => {
                warn!(
                    error = %error,
                    path = %self.config.file_path.display(),
                    symbols = target_keys.len(),
                    "trading: failed to load market history from file"
                );
            }
        }

        // Postgres is a best-effort history mirror. File-backed samples are
        // immediately available to this decision cycle; the worker can add
        // older mirrored samples to the shared cache for subsequent cycles.
        if let Some(sender) = &self.postgres_mirror_tx {
            let symbols = targets.into_values().collect::<Vec<_>>();
            if let Err(error) = sender.try_send(PostgresMirrorTask::LoadSymbols {
                symbols: symbols.clone(),
                since_ts,
            }) {
                let reason = match error {
                    mpsc::error::TrySendError::Full(_) => "queue is full",
                    mpsc::error::TrySendError::Closed(_) => "worker is unavailable",
                };
                warn!(
                    reason,
                    symbols = symbols.len(),
                    "trading: Postgres history read was deferred; using file lake"
                );
                self.log_state
                    .log(
                        "warn",
                        "market_datalake",
                        "Postgres history read was deferred; using file lake",
                        serde_json::json!({
                            "reason": reason,
                            "symbols": symbols.len(),
                            "since_ts": since_ts,
                        }),
                    )
                    .await;
            }
        }
    }

    async fn run_postgres_mirror_worker(&self, mut receiver: mpsc::Receiver<PostgresMirrorTask>) {
        let mut schema_ready = false;
        while let Some(task) = receiver.recv().await {
            if !schema_ready {
                let Some(dsn) = self.config.postgres_dsn.as_deref() else {
                    break;
                };
                match retry_market_datalake_postgres(|| initialize_postgres_schema(dsn)).await {
                    Ok(()) => schema_ready = true,
                    Err(error) => {
                        warn!(error = %error, "trading: Postgres schema initialisation failed in background mirror worker; file lake remains authoritative");
                        self.log_state
                            .log(
                                "warn",
                                "market_datalake",
                                "Postgres schema initialisation failed in background mirror worker",
                                serde_json::json!({
                                    "error": truncate(&error, 700),
                                    "file_lake_authoritative": true,
                                }),
                            )
                            .await;
                        continue;
                    }
                }
            }
            match task {
                PostgresMirrorTask::Persist(samples) => {
                    let count = samples.len();
                    let dsn = self.config.postgres_dsn.as_deref().unwrap_or_default();
                    let result =
                        retry_market_datalake_postgres(|| persist_samples_postgres(dsn, &samples))
                            .await;
                    match result {
                        Ok(()) => {
                            debug!(
                                samples = count,
                                "trading: mirrored market samples to Postgres"
                            );
                            self.maybe_prune_postgres().await;
                        }
                        Err(error) => {
                            warn!(
                                error = %error,
                                samples = count,
                                retries = MARKET_DATALAKE_POSTGRES_MIRROR_RETRIES,
                                "trading: market sample mirror failed; file lake remains authoritative"
                            );
                            self.log_state
                                .log(
                                    "warn",
                                    "market_datalake",
                                    "Market sample Postgres mirror failed; file lake remains authoritative",
                                    serde_json::json!({
                                        "error": truncate(&error, 700),
                                        "samples": count,
                                        "retries": MARKET_DATALAKE_POSTGRES_MIRROR_RETRIES,
                                    }),
                                )
                                .await;
                        }
                    }
                }
                PostgresMirrorTask::PersistMetadata(metadata) => {
                    let dsn = self.config.postgres_dsn.as_deref().unwrap_or_default();
                    if let Err(error) =
                        retry_market_datalake_postgres(|| persist_metadata_postgres(dsn, &metadata))
                            .await
                    {
                        warn!(error = %error, "trading: market datalake metadata mirror failed; file metadata remains authoritative");
                        self.log_state
                            .log(
                                "warn",
                                "market_datalake",
                                "Postgres metadata mirror failed; file metadata remains authoritative",
                                serde_json::json!({ "error": truncate(&error, 700) }),
                            )
                            .await;
                    }
                }
                PostgresMirrorTask::LoadSymbols { symbols, since_ts } => {
                    let Some(dsn) = self.config.postgres_dsn.as_deref() else {
                        continue;
                    };
                    let mut loaded = Vec::new();
                    for (exchange, symbol) in &symbols {
                        let result = retry_market_datalake_postgres(|| {
                            load_samples_from_postgres(dsn, exchange, symbol, since_ts)
                        })
                        .await;
                        match result {
                            Ok(samples) => loaded.extend(samples),
                            Err(error) => {
                                warn!(
                                    error = %error,
                                    exchange,
                                    symbol,
                                    "trading: failed to load mirrored market history; file lake remains available"
                                );
                                self.log_state
                                    .log(
                                        "warn",
                                        "market_datalake",
                                        "Postgres market-history read failed; file lake remains available",
                                        serde_json::json!({
                                            "error": truncate(&error, 700),
                                            "exchange": exchange,
                                            "symbol": symbol,
                                        }),
                                    )
                                    .await;
                            }
                        }
                    }
                    let loaded = dedupe_samples_by_symbol(loaded);
                    let count = loaded.len();
                    self.merge_mirror_samples_into_cache(&loaded).await;
                    if count > 0 {
                        debug!(
                            symbols = symbols.len(),
                            samples = count,
                            "trading: loaded mirrored market history in background"
                        );
                    }
                }
            }
        }
    }

    async fn merge_samples_into_cache(&self, samples: &[MarketSample]) {
        self.merge_samples_with_precedence(samples, true).await;
    }

    async fn merge_mirror_samples_into_cache(&self, samples: &[MarketSample]) {
        self.merge_samples_with_precedence(samples, false).await;
    }

    async fn merge_samples_with_precedence(
        &self,
        samples: &[MarketSample],
        replace_existing_bucket: bool,
    ) {
        if samples.is_empty() {
            return;
        }
        let cache_horizon_seconds = self.config.cache_horizon_seconds();
        let mut state = self.state.lock().await;
        for sample in samples {
            let key = market_feature_key(&sample.exchange, &sample.symbol);
            let deque = state
                .samples_by_symbol
                .entry(key)
                .or_insert_with(VecDeque::new);

            // The deque is ordered by bucket with one sample per bucket, so a
            // binary search finds the bucket or its insertion point. A linear
            // scan made every reload quadratic in the symbol's history.
            match deque.binary_search_by_key(&sample.captured_bucket, |item| item.captured_bucket) {
                Ok(index) => {
                    let existing = &mut deque[index];
                    // A full observation always takes its bucket from a
                    // price-only row, even from the mirror; a price-only row
                    // never displaces a full observation. Between rows of the
                    // same kind the mirror never replaces the file's row.
                    let replaces = match sample
                        .is_full_observation()
                        .cmp(&existing.is_full_observation())
                    {
                        Ordering::Greater => true,
                        Ordering::Equal => {
                            replace_existing_bucket && sample.captured_ts >= existing.captured_ts
                        }
                        Ordering::Less => false,
                    };
                    if replaces {
                        *existing = sample.clone();
                    }
                }
                Err(index) => deque.insert(index, sample.clone()),
            }

            let cutoff = sample.captured_ts - cache_horizon_seconds;
            while deque
                .front()
                .is_some_and(|front| front.captured_ts + f64::EPSILON < cutoff)
            {
                deque.pop_front();
            }
        }
    }

    async fn maybe_prune_postgres(&self) {
        let Some(dsn) = self.config.postgres_dsn.as_deref() else {
            return;
        };
        let now = now_ts();
        let should_prune = {
            let mut state = self.state.lock().await;
            if now - state.last_postgres_prune_at < POSTGRES_PRUNE_INTERVAL_SECONDS {
                false
            } else {
                state.last_postgres_prune_at = now;
                true
            }
        };
        if !should_prune {
            return;
        }
        match retry_market_datalake_postgres(|| {
            prune_postgres_retention(dsn, self.config.retention_days)
        })
        .await
        {
            Ok(_) => {}
            Err(error) => {
                warn!(
                    error = %error,
                    "trading: failed to prune old market datalake rows from Postgres"
                );
                self.log_state
                    .log(
                        "warn",
                        "market_datalake",
                        "Postgres market-data retention pruning failed; file lake remains authoritative",
                        serde_json::json!({
                            "error": truncate(&error, 700),
                            "retention_days": self.config.retention_days,
                        }),
                    )
                    .await;
            }
        }
    }
}

fn build_native_backtest_frames(
    samples_by_symbol: HashMap<String, Vec<MarketSample>>,
    lake_config: &MarketDataLakeConfig,
    backtest_config: &NativeBacktestConfig,
) -> Vec<QuantBacktestFrame> {
    let mut ranked_symbols = samples_by_symbol.into_iter().collect::<Vec<_>>();
    ranked_symbols.sort_by(|left, right| {
        // Quote-currency volume: base volume is not comparable across symbols.
        let liquidity = |samples: &[MarketSample]| {
            samples
                .last()
                .and_then(|sample| {
                    sample
                        .microstructure
                        .quote_volume_24h
                        .or_else(|| sample.volume_24h.map(|volume| volume * sample.price))
                })
                .filter(|value| value.is_finite())
                .unwrap_or(0.0)
        };
        liquidity(&right.1)
            .partial_cmp(&liquidity(&left.1))
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.0.cmp(&right.0))
    });
    ranked_symbols.truncate(backtest_config.symbol_limit);

    let interval = backtest_config.frame_interval_seconds.max(1) as i64;
    let per_symbol = ranked_symbols
        .par_iter()
        .map(|(_, samples)| {
            let mut rows = Vec::new();
            let mut previous_interval = None;
            for (index, sample) in samples.iter().enumerate() {
                // Price-only rows are history for later frames, never a
                // frame: their 24h statistics and microstructure are unknown.
                if !sample.is_full_observation() {
                    continue;
                }
                let interval_bucket = (sample.captured_ts / interval as f64).floor() as i64;
                if previous_interval == Some(interval_bucket) {
                    continue;
                }
                previous_interval = Some(interval_bucket);
                let Some(features) =
                    compute_features(&samples[..=index], sample.captured_ts, lake_config)
                else {
                    continue;
                };
                rows.push((interval_bucket, replay_snapshot(sample), features));
            }
            rows
        })
        .collect::<Vec<_>>();

    let mut frames: BTreeMap<i64, QuantBacktestFrame> = BTreeMap::new();
    for rows in per_symbol {
        for (interval_bucket, snapshot, features) in rows {
            let frame = frames
                .entry(interval_bucket)
                .or_insert_with(|| QuantBacktestFrame {
                    timestamp: snapshot.fetched_at,
                    ..QuantBacktestFrame::default()
                });
            // A frame cannot precede any contained observation. Flooring to
            // the interval start leaks future data into entries and exits.
            frame.timestamp = frame.timestamp.max(snapshot.fetched_at);
            frame.historical_features.insert(
                market_feature_key(&snapshot.exchange, &snapshot.symbol),
                features,
            );
            frame.snapshots.push(snapshot);
        }
    }
    let mut frames = frames.into_values().collect::<Vec<_>>();
    if frames.len() > backtest_config.maximum_frames {
        frames.drain(..frames.len() - backtest_config.maximum_frames);
    }
    frames
}

/// The market snapshot a replay frame presents for `sample`: exactly the
/// fields the live snapshot carried, as the lake stored them. The lake does
/// not store the 1 h change or the volume change, and the live graph feed
/// never sets them, so replay leaves both `None`, as live does. Filling them
/// from the history features counted the 1 h momentum twice in the quant
/// signal and dropped the 24 h change it falls back to live.
fn replay_snapshot(sample: &MarketSample) -> MarketSnapshot {
    MarketSnapshot {
        exchange: sample.exchange.clone(),
        symbol: sample.symbol.clone(),
        price: sample.price,
        price_change_pct_1h: None,
        price_change_pct_24h: sample.price_change_pct_24h,
        volume_24h: sample.volume_24h,
        volume_change_pct: None,
        high_24h: sample.high_24h,
        low_24h: sample.low_24h,
        fetched_at: sample.captured_ts,
        microstructure: sample.microstructure.clone(),
    }
}

fn sample_from_snapshot(snapshot: &MarketSnapshot, bucket_seconds: u64) -> Option<MarketSample> {
    if !snapshot.price.is_finite() || snapshot.price <= 0.0 {
        return None;
    }
    let captured_ts = snapshot.fetched_at;
    if !captured_ts.is_finite() || captured_ts <= 0.0 || captured_ts > now_ts() {
        return None;
    }
    let captured_bucket = (captured_ts / bucket_seconds as f64).floor() as i64;
    Some(MarketSample {
        observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
        exchange: normalize_exchange(&snapshot.exchange),
        symbol: normalize_symbol(&snapshot.symbol),
        captured_ts,
        captured_bucket,
        price: snapshot.price,
        price_change_pct_24h: snapshot.price_change_pct_24h,
        volume_24h: snapshot.volume_24h,
        high_24h: snapshot.high_24h,
        low_24h: snapshot.low_24h,
        microstructure: snapshot.microstructure.clone(),
    })
}

fn compute_features(
    samples: &[MarketSample],
    now: f64,
    config: &MarketDataLakeConfig,
) -> Option<MarketHistoricalFeatures> {
    if samples.len() < config.min_samples {
        return None;
    }
    let latest = samples.last()?;
    let anchor_ts = latest.captured_ts;
    let short_window = window_slice(samples, anchor_ts, config.short_window_seconds as f64);
    let mid_window = window_slice(samples, anchor_ts, config.mid_window_seconds as f64);
    let long_window = window_slice(samples, anchor_ts, config.long_window_seconds as f64);
    if long_window.len() < config.min_samples {
        return None;
    }
    // Price-only rows add price history only. The sample count, and the
    // minimum it must reach, cover full observations as before they were
    // reloaded, so `samples` (an ELM input under gail-quant-net-edge:v2)
    // keeps the range the model was trained on.
    let full_observations = long_window
        .iter()
        .filter(|sample| sample.is_full_observation())
        .count();
    if full_observations < config.min_samples {
        return None;
    }
    let covers = |window: &[MarketSample], window_seconds: u64| {
        window_covers(window, anchor_ts, window_seconds as f64)
    };
    let short_covered = covers(short_window, config.short_window_seconds);
    let mid_covered = covers(mid_window, config.mid_window_seconds);
    let long_covered = covers(long_window, config.long_window_seconds);

    let short_momentum = window_change_pct(short_window).filter(|_| short_covered);
    let mid_momentum = window_change_pct(mid_window).filter(|_| mid_covered);
    let long_momentum = window_change_pct(long_window).filter(|_| long_covered);
    // Return dispersion does not depend on how far back the series reaches,
    // so it is reported for any long window. Price-only rows are left out so
    // that their sparser cadence does not change the dispersion measured on
    // full observations.
    let volatility_pct = realized_volatility_pct(long_window);
    let drawdown_pct = drawdown_from_peak_pct(long_window).filter(|_| long_covered);
    let short_volume_avg = average_volume(short_window);
    let long_volume_avg = average_volume(long_window);
    let volume_ratio_short_long = match (short_volume_avg, long_volume_avg) {
        (Some(short), Some(long)) if long > f64::EPSILON => Some(short / long),
        _ => None,
    };

    Some(MarketHistoricalFeatures {
        samples: full_observations,
        first_ts: long_window.first().map(|sample| sample.captured_ts),
        last_ts: Some(latest.captured_ts),
        span_seconds: long_window
            .first()
            .map(|sample| (anchor_ts - sample.captured_ts).max(0.0)),
        freshness_seconds: Some((now - latest.captured_ts).max(0.0)),
        momentum_short_pct: short_momentum,
        momentum_mid_pct: mid_momentum,
        momentum_long_pct: long_momentum,
        volatility_pct,
        drawdown_pct,
        volume_ratio_short_long,
        volatility_day_pct: realized_volatility_pct(window_slice(samples, anchor_ts, 86_400.0)),
        momentum_four_hour_pct: {
            let window = window_slice(samples, anchor_ts, 4.0 * 3_600.0);
            window_change_pct(window).filter(|_| window_covers(window, anchor_ts, 4.0 * 3_600.0))
        },
    })
}

/// The samples of the `window_seconds` ending at `anchor_ts`, starting from
/// the sample nearest the window start.
///
/// The window starts at the first sample inside it, unless the sample just
/// before the start is nearer to it and no further outside than the
/// coverage slack (`1 - HISTORY_WINDOW_MIN_COVERAGE` of the window). Without
/// that edge sample a series sampled every 15 minutes covered its 60-minute
/// window only when the sample four cycles back was at most exactly 3,600 s
/// old: cycle jitter put it at 3,601-3,616 s about half the time, the first
/// sample inside was then 2,700 s old (75 %), and the short momentum was
/// "n/a" in about three quarters of live advisory rows (8-24 Dec 2026). A
/// series sampled every 30 minutes had the same problem with the sample two
/// cycles back.
fn window_slice(samples: &[MarketSample], anchor_ts: f64, window_seconds: f64) -> &[MarketSample] {
    if samples.is_empty() {
        return samples;
    }
    let since_ts = anchor_ts - window_seconds;
    let mut idx = samples
        .iter()
        .position(|sample| sample.captured_ts + f64::EPSILON >= since_ts)
        .unwrap_or(samples.len().saturating_sub(1));
    if let Some(previous) = idx.checked_sub(1) {
        let outside = since_ts - samples[previous].captured_ts;
        let inside = samples[idx].captured_ts - since_ts;
        if outside <= window_seconds * (1.0 - HISTORY_WINDOW_MIN_COVERAGE) && outside < inside {
            idx = previous;
        }
    }
    &samples[idx..]
}

/// Whether `window` (samples newest-last, ending at `anchor_ts`) reaches back
/// over [`HISTORY_WINDOW_MIN_COVERAGE`] of `window_seconds`.
fn window_covers(window: &[MarketSample], anchor_ts: f64, window_seconds: f64) -> bool {
    window.first().is_some_and(|first| {
        anchor_ts - first.captured_ts >= window_seconds * HISTORY_WINDOW_MIN_COVERAGE
    })
}

fn window_change_pct(samples: &[MarketSample]) -> Option<f64> {
    if samples.len() < 2 {
        return None;
    }
    let first = samples.first()?.price;
    let last = samples.last()?.price;
    if first.abs() <= f64::EPSILON {
        None
    } else {
        Some(((last - first) / first) * 100.0)
    }
}

/// Standard deviation, in percent, of the full observations' log returns
/// over steps of about [`VOLATILITY_RETURN_STEP_SECONDS`], each scaled to
/// exactly that step by the square root of time.
///
/// Returns between consecutive samples made the figure a property of the
/// sampling: a pair observed every 5 minutes reported about a third of the
/// volatility of the same market observed hourly, and a 30-minute pair about
/// 70 %. Walking back from the newest observation, a sample is used once it
/// is at least the coverage share ([`HISTORY_WINDOW_MIN_COVERAGE`]) of a step
/// older than the last one used, so an hourly series keeps every sample,
/// with its jitter, and a denser one keeps about one an hour. A longer gap
/// is one return, scaled down to an hour.
fn realized_volatility_pct(samples: &[MarketSample]) -> Option<f64> {
    let min_step = VOLATILITY_RETURN_STEP_SECONDS * HISTORY_WINDOW_MIN_COVERAGE;
    let mut points = Vec::new();
    for sample in samples.iter().rev() {
        if !sample.is_full_observation() || sample.price.is_nan() || sample.price <= 0.0 {
            continue;
        }
        if points
            .last()
            .is_none_or(|&(ts, _): &(f64, f64)| ts - sample.captured_ts >= min_step)
        {
            points.push((sample.captured_ts, sample.price));
        }
    }
    if points.len() < 3 {
        return None;
    }
    points.reverse();
    let mut returns = Vec::new();
    for window in points.windows(2) {
        let ((prev_ts, prev), (next_ts, next)) = (window[0], window[1]);
        let step = next_ts - prev_ts;
        returns.push((next / prev).ln() * (VOLATILITY_RETURN_STEP_SECONDS / step).sqrt());
    }
    if returns.len() < 2 {
        return None;
    }
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance = returns
        .iter()
        .map(|value| {
            let delta = *value - mean;
            delta * delta
        })
        .sum::<f64>()
        / returns.len() as f64;
    Some(variance.sqrt() * 100.0)
}

fn drawdown_from_peak_pct(samples: &[MarketSample]) -> Option<f64> {
    let latest = samples.last()?;
    let peak = samples
        .iter()
        .map(|sample| sample.high_24h.unwrap_or(sample.price))
        .fold(0.0_f64, f64::max);
    if peak <= f64::EPSILON {
        None
    } else {
        Some(((latest.price / peak) - 1.0) * 100.0)
    }
}

fn average_volume(samples: &[MarketSample]) -> Option<f64> {
    let mut total = 0.0;
    let mut count = 0usize;
    for sample in samples {
        if let Some(volume) = sample.volume_24h
            && volume.is_finite()
            && volume >= 0.0
        {
            total += volume;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(total / count as f64)
    }
}

async fn append_samples_to_file(path: &Path, samples: &[MarketSample]) -> Result<(), String> {
    if samples.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).await.map_err(|error| {
            format!(
                "failed to create market datalake directory {}: {error}",
                parent.display()
            )
        })?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .map_err(|error| {
            format!(
                "failed to open market datalake file {}: {error}",
                path.display()
            )
        })?;
    for sample in samples {
        let line = serde_json::to_string(sample)
            .map_err(|error| format!("failed to serialize market sample: {error}"))?;
        file.write_all(line.as_bytes()).await.map_err(|error| {
            format!(
                "failed to write market datalake file {}: {error}",
                path.display()
            )
        })?;
        file.write_all(b"\n").await.map_err(|error| {
            format!(
                "failed to write market datalake newline {}: {error}",
                path.display()
            )
        })?;
    }
    file.flush().await.map_err(|error| {
        format!(
            "failed to flush market datalake file {}: {error}",
            path.display()
        )
    })?;
    Ok(())
}

async fn retry_market_datalake_postgres<T, F, Fut>(mut operation: F) -> Result<T, String>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, String>>,
{
    let mut last_error = None;
    for attempt in 0..=MARKET_DATALAKE_POSTGRES_MIRROR_RETRIES {
        let result = tokio::time::timeout(
            Duration::from_secs(MARKET_DATALAKE_POSTGRES_OPERATION_TIMEOUT_SECONDS),
            operation(),
        )
        .await;
        match result {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(error)) => last_error = Some(error),
            Err(_) => {
                last_error = Some(format!(
                    "operation exceeded {} second deadline",
                    MARKET_DATALAKE_POSTGRES_OPERATION_TIMEOUT_SECONDS
                ));
            }
        }
        if attempt < MARKET_DATALAKE_POSTGRES_MIRROR_RETRIES {
            tokio::time::sleep(Duration::from_secs(
                MARKET_DATALAKE_POSTGRES_MIRROR_RETRY_DELAY_SECONDS
                    .saturating_mul(1_u64 << attempt),
            ))
            .await;
        }
    }
    Err(last_error.unwrap_or_else(|| "operation failed without an error".to_string()))
}

async fn load_samples_from_file(
    path: &Path,
    target_keys: &HashSet<String>,
    since_ts: f64,
) -> Result<Vec<MarketSample>, String> {
    let file = match fs::File::open(path).await {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(format!(
                "failed to open market datalake file {}: {error}",
                path.display()
            ));
        }
    };
    let mut reader = BufReader::new(file).lines();
    let mut loaded = Vec::new();
    while let Some(line) = reader.next_line().await.map_err(|error| {
        format!(
            "failed reading market datalake file {}: {error}",
            path.display()
        )
    })? {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(mut sample) = serde_json::from_str::<MarketSample>(&line) else {
            continue;
        };
        if !sample.is_full_observation() && !sample.is_price_only() {
            continue;
        }
        sample.exchange = normalize_exchange(&sample.exchange);
        sample.symbol = normalize_symbol(&sample.symbol);
        if sample.captured_ts + f64::EPSILON < since_ts {
            continue;
        }
        if target_keys.contains(&market_feature_key(&sample.exchange, &sample.symbol))
            && let Some(sample) = history_sample(sample)
        {
            loaded.push(sample);
        }
    }
    // One reload reads every target symbol, and a cycle's symbols share a
    // minute bucket: deduplicating by bucket alone kept one symbol a minute.
    Ok(dedupe_samples_by_symbol(loaded))
}

/// One sample per exchange, symbol (base and quote) and bucket: a full
/// observation over a price-only one, then the latest.
fn dedupe_samples_by_symbol(samples: Vec<MarketSample>) -> Vec<MarketSample> {
    if samples.is_empty() {
        return samples;
    }
    let mut by_symbol_bucket: HashMap<(String, i64), MarketSample> = HashMap::new();
    for sample in samples {
        let key = (
            market_feature_key(&sample.exchange, &sample.symbol),
            sample.captured_bucket,
        );
        match by_symbol_bucket.get(&key) {
            Some(previous) if !sample.supersedes(previous) => {}
            _ => {
                by_symbol_bucket.insert(key, sample);
            }
        }
    }
    let mut deduped = by_symbol_bucket.into_values().collect::<Vec<_>>();
    deduped.sort_by(|left, right| {
        market_feature_key(&left.exchange, &left.symbol)
            .cmp(&market_feature_key(&right.exchange, &right.symbol))
            .then_with(|| left.captured_bucket.cmp(&right.captured_bucket))
            .then_with(|| {
                left.captured_ts
                    .partial_cmp(&right.captured_ts)
                    .unwrap_or(Ordering::Equal)
            })
    });
    deduped
}

async fn connect_postgres_client(
    dsn: &str,
) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
    crate::postgres_connection::connect(dsn, "gail-market-mirror").await
}

async fn initialize_postgres_schema(dsn: &str) -> Result<(), String> {
    let client = connect_postgres_client(dsn).await.map_err(|error| {
        format!("failed to connect to Postgres for market datalake schema: {error}")
    })?;
    client
        .batch_execute(
            r#"
            SET client_min_messages TO WARNING;
            CREATE TABLE IF NOT EXISTS gail_market_snapshots (
                id BIGSERIAL PRIMARY KEY,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                captured_bucket BIGINT NOT NULL,
                captured_ts DOUBLE PRECISION NOT NULL,
                price DOUBLE PRECISION NOT NULL,
                price_change_pct_24h DOUBLE PRECISION,
                volume_24h DOUBLE PRECISION,
                high_24h DOUBLE PRECISION,
                low_24h DOUBLE PRECISION,
                microstructure JSONB NOT NULL DEFAULT '{}'::jsonb,
                observation_time_contract INTEGER NOT NULL DEFAULT 0,
                inserted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (exchange, symbol, captured_bucket)
            );
            CREATE INDEX IF NOT EXISTS idx_gail_market_snapshots_symbol_ts
                ON gail_market_snapshots (exchange, symbol, captured_ts DESC);
            CREATE INDEX IF NOT EXISTS idx_gail_market_snapshots_ts
                ON gail_market_snapshots (captured_ts DESC);
            ALTER TABLE gail_market_snapshots
                ADD COLUMN IF NOT EXISTS microstructure JSONB NOT NULL DEFAULT '{}'::jsonb;
            ALTER TABLE gail_market_snapshots
                ADD COLUMN IF NOT EXISTS observation_time_contract INTEGER NOT NULL DEFAULT 0;
            CREATE TABLE IF NOT EXISTS gail_market_snapshots_meta (
                key TEXT PRIMARY KEY,
                value JSONB NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            "#,
        )
        .await
        .map_err(|error| format!("failed to initialise market datalake schema: {error}"))
}

async fn persist_samples_postgres(dsn: &str, samples: &[MarketSample]) -> Result<(), String> {
    if samples.is_empty() {
        return Ok(());
    }
    let client = connect_postgres_client(dsn).await.map_err(|error| {
        format!("failed to connect to Postgres for market snapshot persist: {error}")
    })?;
    let statement = client
        .prepare(
            r#"
            INSERT INTO gail_market_snapshots (
                exchange,
                symbol,
                captured_bucket,
                captured_ts,
                price,
                price_change_pct_24h,
                volume_24h,
                high_24h,
                low_24h,
                microstructure,
                observation_time_contract
            )
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
            ON CONFLICT (exchange, symbol, captured_bucket)
            DO UPDATE SET
                captured_ts = EXCLUDED.captured_ts,
                price = EXCLUDED.price,
                price_change_pct_24h = EXCLUDED.price_change_pct_24h,
                volume_24h = EXCLUDED.volume_24h,
                high_24h = EXCLUDED.high_24h,
                low_24h = EXCLUDED.low_24h,
                microstructure = EXCLUDED.microstructure,
                observation_time_contract = EXCLUDED.observation_time_contract
            "#,
        )
        .await
        .map_err(|error| format!("failed to prepare market datalake upsert statement: {error}"))?;
    for sample in samples {
        let microstructure = serde_json::to_value(&sample.microstructure)
            .map_err(|error| format!("failed to encode market microstructure: {error}"))?;
        client
            .execute(
                &statement,
                &[
                    &sample.exchange,
                    &sample.symbol,
                    &sample.captured_bucket,
                    &sample.captured_ts,
                    &sample.price,
                    &sample.price_change_pct_24h,
                    &sample.volume_24h,
                    &sample.high_24h,
                    &sample.low_24h,
                    &microstructure,
                    &sample.observation_time_contract,
                ],
            )
            .await
            .map_err(|error| format!("failed to upsert market datalake sample: {error}"))?;
    }
    Ok(())
}

async fn load_samples_from_postgres(
    dsn: &str,
    exchange: &str,
    symbol: &str,
    since_ts: f64,
) -> Result<Vec<MarketSample>, String> {
    let client = connect_postgres_client(dsn).await.map_err(|error| {
        format!("failed to connect to Postgres for market snapshot load: {error}")
    })?;
    let rows = client
        .query(
            r#"
            SELECT
                exchange,
                symbol,
                captured_bucket,
                captured_ts,
                price,
                price_change_pct_24h,
                volume_24h,
                high_24h,
                low_24h,
                microstructure,
                observation_time_contract
            FROM gail_market_snapshots
            WHERE symbol = $1
              AND captured_ts >= $2
              AND observation_time_contract = ANY($3)
            ORDER BY captured_bucket ASC
            "#,
            &[
                &normalize_symbol(symbol),
                &since_ts,
                &reloadable_contracts(),
            ],
        )
        .await
        .map_err(|error| format!("failed to query market datalake samples: {error}"))?;
    let target_exchange = normalize_exchange(exchange);
    Ok(rows
        .into_iter()
        .map(|row| MarketSample {
            observation_time_contract: row.get("observation_time_contract"),
            exchange: normalize_exchange(row.get::<_, String>("exchange").as_str()),
            symbol: normalize_symbol(row.get::<_, String>("symbol").as_str()),
            captured_bucket: row.get("captured_bucket"),
            captured_ts: row.get("captured_ts"),
            price: row.get("price"),
            price_change_pct_24h: row.get("price_change_pct_24h"),
            volume_24h: row.get("volume_24h"),
            high_24h: row.get("high_24h"),
            low_24h: row.get("low_24h"),
            microstructure: serde_json::from_value(row.get("microstructure")).unwrap_or_default(),
        })
        .filter(|sample| sample.exchange == target_exchange)
        .filter_map(history_sample)
        .collect::<Vec<_>>())
}

async fn prune_postgres_retention(dsn: &str, retention_days: u32) -> Result<u64, String> {
    let client = connect_postgres_client(dsn)
        .await
        .map_err(|error| format!("failed to connect to Postgres for retention prune: {error}"))?;
    let cutoff = now_ts() - (retention_days as f64 * 86_400.0);
    client
        .execute(
            "DELETE FROM gail_market_snapshots WHERE captured_ts < $1",
            &[&cutoff],
        )
        .await
        .map_err(|error| format!("failed to prune market datalake rows: {error}"))
}

fn metadata_path_for(data_file_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.meta.json", data_file_path.display()))
}

fn current_build_id() -> String {
    let declared = [
        "GAIL_BUILD_ID",
        "GAIL_CONTAINER_BUILD_ID",
        "GAIL_IMAGE_DIGEST",
        "CONTAINER_IMAGE_DIGEST",
    ]
    .iter()
    .find_map(|name| {
        env::var(name)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    });
    bootstrap_build_identity(declared.as_deref(), &crate::build_info::revision())
}

fn bootstrap_build_identity(declared: Option<&str>, executable: &str) -> String {
    // A reused deployment label or unchanged Cargo version must not hide a
    // source change. This makes code repairs re-fetch previously partial data.
    match declared {
        Some(label) => format!("{label}:{executable}"),
        None => executable.to_string(),
    }
}

fn compute_bootstrap_reason(
    metadata: &MarketDataLakeMetadata,
    current_build_id: &str,
) -> Option<String> {
    if metadata.last_bootstrap_completed_at.is_none() {
        return Some("initial_startup".to_string());
    }
    if metadata.schema_version != MARKET_DATALAKE_SCHEMA_VERSION {
        return Some(format!(
            "schema_change:{}->{}",
            metadata.schema_version, MARKET_DATALAKE_SCHEMA_VERSION
        ));
    }
    if metadata.build_id.trim().is_empty() || metadata.build_id != current_build_id {
        return Some(format!(
            "build_change:{}->{}",
            metadata.build_id, current_build_id
        ));
    }
    if metadata.last_bootstrap_status.as_deref() == Some("failed") {
        return Some("retry_failed_bootstrap".to_string());
    }
    // A process restart can interrupt a bootstrap after it has persisted the
    // `running` marker.  There is no live task associated with that marker
    // after restart, so treat it as retryable instead of leaving the lake
    // permanently stale.
    if metadata.last_bootstrap_status.as_deref() == Some("running") {
        return Some("retry_interrupted_bootstrap".to_string());
    }
    None
}

async fn load_metadata_from_file(config: &MarketDataLakeConfig) -> Option<MarketDataLakeMetadata> {
    match fs::read_to_string(&config.metadata_path).await {
        Ok(raw) => serde_json::from_str::<MarketDataLakeMetadata>(&raw).ok(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            warn!(
                error = %error,
                path = %config.metadata_path.display(),
                "trading: failed to read market datalake metadata file"
            );
            None
        }
    }
}

async fn persist_metadata_file(
    path: &Path,
    metadata: &MarketDataLakeMetadata,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).await.map_err(|error| {
            format!(
                "failed to create market datalake metadata directory {}: {error}",
                parent.display()
            )
        })?;
    }
    let payload = serde_json::to_string_pretty(metadata)
        .map_err(|error| format!("failed to serialize market datalake metadata: {error}"))?;
    fs::write(path, payload).await.map_err(|error| {
        format!(
            "failed to write market datalake metadata file {}: {error}",
            path.display()
        )
    })
}

async fn persist_metadata_postgres(
    dsn: &str,
    metadata: &MarketDataLakeMetadata,
) -> Result<(), String> {
    let client = connect_postgres_client(dsn)
        .await
        .map_err(|error| format!("failed to connect to Postgres for metadata persist: {error}"))?;
    let value = serde_json::to_value(metadata)
        .map_err(|error| format!("failed to encode market datalake metadata: {error}"))?;
    client
        .execute(
            r#"
            INSERT INTO gail_market_snapshots_meta (key, value, updated_at)
            VALUES ($1, $2, now())
            ON CONFLICT (key)
            DO UPDATE SET
                value = EXCLUDED.value,
                updated_at = now()
            "#,
            &[&"bootstrap", &value],
        )
        .await
        .map_err(|error| format!("failed to persist market datalake metadata: {error}"))?;
    Ok(())
}

fn truncate(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn normalize_exchange(exchange: &str) -> String {
    let mut normalized = exchange.trim().to_ascii_lowercase();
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
    match compact.as_str() {
        "ku coin" => "kucoin".to_string(),
        "bit get" => "bitget".to_string(),
        "x t" => "xt".to_string(),
        _ => compact,
    }
}

fn normalize_symbol(symbol: &str) -> String {
    symbol.trim().to_ascii_uppercase()
}

/// Point-in-time replay of stored lake rows, for offline datasets.
///
/// It applies the live loader's rules (trusted contracts, normalised keys,
/// price-only fields cleared, one row per pair and bucket) and computes the
/// historical features Gail would have computed at a past instant from the
/// rows captured at or before it.
#[derive(Clone)]
pub struct HistoryReplay {
    config: MarketDataLakeConfig,
}

impl HistoryReplay {
    pub fn from_trading_config(trading_config: &TradingConfig) -> Self {
        Self {
            config: MarketDataLakeConfig::from_trading_config(trading_config, None),
        }
    }

    /// Seconds of history the long-window features read.
    pub fn long_window_seconds(&self) -> f64 {
        self.config.long_window_seconds as f64
    }

    /// Stored rows as the live loader would hold them, sorted by pair, bucket
    /// and time.
    pub fn prepare(&self, samples: Vec<MarketSample>) -> Vec<MarketSample> {
        let loaded = samples
            .into_iter()
            .filter(|sample| sample.is_full_observation() || sample.is_price_only())
            .map(|mut sample| {
                sample.exchange = normalize_exchange(&sample.exchange);
                sample.symbol = normalize_symbol(&sample.symbol);
                sample
            })
            .filter_map(history_sample)
            .collect();
        dedupe_samples_by_symbol(loaded)
    }

    /// Features at `now` from one pair's prepared rows; rows after `now` are
    /// ignored.
    pub fn features_at(
        &self,
        samples: &[MarketSample],
        now: f64,
    ) -> Option<MarketHistoricalFeatures> {
        let end = samples.partition_point(|sample| sample.captured_ts <= now);
        let horizon = self.config.cache_horizon_seconds();
        let start = samples[..end].partition_point(|sample| sample.captured_ts < now - horizon);
        compute_features(&samples[start..end], now, &self.config)
    }

    /// The decision snapshot a stored row stands for.
    pub fn snapshot(sample: &MarketSample) -> MarketSnapshot {
        replay_snapshot(sample)
    }

    /// Whether a row carries every field its contract vouches for.
    pub fn is_full_observation(sample: &MarketSample) -> bool {
        sample.is_full_observation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn replay_frame_time_is_when_every_contained_observation_is_available() {
        let trading = TradingConfig {
            market_datalake_min_samples: 2,
            ..Default::default()
        };
        let config = MarketDataLakeConfig::from_trading_config(&trading, None);
        let replay = NativeBacktestConfig {
            frame_interval_seconds: 60,
            symbol_limit: 2,
            ..Default::default()
        };
        let samples = |exchange: &str, latest: f64| {
            vec![100.0, latest]
                .into_iter()
                .enumerate()
                .map(|(index, timestamp)| MarketSample {
                    exchange: exchange.into(),
                    symbol: "BTC/USDT".into(),
                    captured_ts: timestamp,
                    captured_bucket: (timestamp / 60.0).floor() as i64,
                    price: 100.0 + index as f64,
                    observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
                    ..Default::default()
                })
                .collect::<Vec<_>>()
        };
        let frames = build_native_backtest_frames(
            HashMap::from([
                (
                    market_feature_key("binance", "BTC/USDT"),
                    samples("binance", 121.0),
                ),
                (
                    market_feature_key("bitget", "BTC/USDT"),
                    samples("bitget", 149.0),
                ),
            ]),
            &config,
            &replay,
        );
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].timestamp, 149.0);
        assert!(
            frames[0]
                .snapshots
                .iter()
                .all(|snapshot| snapshot.fetched_at <= frames[0].timestamp)
        );
    }

    #[test]
    fn bootstrap_identity_changes_with_the_executable_even_when_labels_are_reused() {
        let previous = bootstrap_build_identity(Some("stable-deployment-label"), "source-a");
        let current = bootstrap_build_identity(Some("stable-deployment-label"), "source-b");
        assert_ne!(previous, current);
        let metadata = MarketDataLakeMetadata {
            schema_version: MARKET_DATALAKE_SCHEMA_VERSION,
            build_id: previous,
            last_bootstrap_completed_at: Some(1.0),
            last_bootstrap_status: Some("completed".into()),
            ..Default::default()
        };
        assert!(
            compute_bootstrap_reason(&metadata, &current)
                .unwrap()
                .starts_with("build_change:")
        );
        assert_eq!(bootstrap_build_identity(None, "source-b"), "source-b");
    }

    /// The Postgres tests share one database, and one of them drops a column
    /// of the shared table, so they run one at a time.
    static POSTGRES_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    #[ignore = "requires an isolated loopback PostgreSQL gail_test_history database"]
    async fn postgres_observation_contract_migrates_and_filters_legacy_rows() {
        let _serial = POSTGRES_TESTS.lock().await;
        let dsn = std::env::var("GAIL_TEST_POSTGRES_DSN").expect("isolated test DSN");
        let parsed: tokio_postgres::Config = dsn.parse().unwrap();
        assert_eq!(parsed.get_dbname(), Some("gail_test_history"));
        assert!(parsed.get_hosts().iter().all(
            |host| matches!(host, tokio_postgres::config::Host::Tcp(name) if name == "127.0.0.1")
        ));
        initialize_postgres_schema(&dsn).await.unwrap();
        let client = connect_postgres_client(&dsn).await.unwrap();
        // Recreate the pre-v3 column boundary without deleting any legacy row.
        client.batch_execute("ALTER TABLE gail_market_snapshots DROP COLUMN observation_time_contract; INSERT INTO gail_market_snapshots(exchange,symbol,captured_bucket,captured_ts,price) VALUES('binance','BTC/USDT',1,60,100)").await.unwrap();
        initialize_postgres_schema(&dsn).await.unwrap();
        initialize_postgres_schema(&dsn).await.unwrap();
        let verified = MarketSample {
            observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
            exchange: "binance".into(),
            symbol: "BTC/USDT".into(),
            captured_bucket: 2,
            captured_ts: 120.0,
            price: 101.0,
            ..Default::default()
        };
        persist_samples_postgres(&dsn, &[verified.clone()])
            .await
            .unwrap();
        persist_samples_postgres(
            &dsn,
            &[MarketSample {
                price: 102.0,
                ..verified
            }],
        )
        .await
        .unwrap();
        let loaded = load_samples_from_postgres(&dsn, "binance", "BTC/USDT", 0.0)
            .await
            .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].price, 102.0);
        assert_eq!(
            loaded[0].observation_time_contract,
            MARKET_DATALAKE_SCHEMA_VERSION as i32
        );
        let total: i64 = client
            .query_one("SELECT count(*) FROM gail_market_snapshots", &[])
            .await
            .unwrap()
            .get(0);
        assert_eq!(total, 2, "migration preserves the original observation");
    }

    /// A stored v3 row as the live lake holds it: sound price and time, but
    /// 24h fields and microstructure that must never be read.
    fn stored_v3_row(symbol: &str, captured_ts: f64, price: f64) -> MarketSample {
        MarketSample {
            observation_time_contract: 3,
            exchange: "bitget".into(),
            symbol: symbol.into(),
            captured_ts,
            captured_bucket: (captured_ts / 60.0).floor() as i64,
            price,
            price_change_pct_24h: Some(500.0),
            volume_24h: Some(1.0e12),
            high_24h: Some(1.0e9),
            low_24h: Some(0.0),
            microstructure: MarketMicrostructure {
                quote_volume_24h: Some(1.0e15),
                best_bid: Some(price * 0.5),
                ..Default::default()
            },
        }
    }

    fn v4_row(symbol: &str, captured_ts: f64, price: f64, volume: f64) -> MarketSample {
        MarketSample {
            observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
            exchange: "bitget".into(),
            symbol: symbol.into(),
            captured_ts,
            captured_bucket: (captured_ts / 60.0).floor() as i64,
            price,
            price_change_pct_24h: Some(1.0),
            volume_24h: Some(volume),
            high_24h: Some(price + 0.001),
            low_24h: Some(price - 0.001),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn v3_rows_reload_as_price_only_history() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("history.jsonl");
        let pre_v3 = MarketSample {
            observation_time_contract: 2,
            ..stored_v3_row("ETH/USDT", 1_790_000_000.0, 90.0)
        };
        let v3 = stored_v3_row("ETH/USDT", 1_790_003_600.0, 100.0);
        let v4 = v4_row("ETH/USDT", 1_790_007_200.0, 101.0, 5_000.0);
        append_samples_to_file(&path, &[pre_v3, v3.clone(), v4.clone()])
            .await
            .unwrap();
        let loaded = load_samples_from_file(
            &path,
            &HashSet::from([market_feature_key("bitget", "ETH/USDT")]),
            0.0,
        )
        .await
        .unwrap();
        assert_eq!(loaded.len(), 2, "pre-v3 rows still never reload");

        let price_only = &loaded[0];
        assert!(price_only.is_price_only());
        assert_eq!(price_only.observation_time_contract, 3);
        assert_eq!(price_only.captured_ts, v3.captured_ts);
        assert_eq!(price_only.captured_bucket, v3.captured_bucket);
        assert_eq!(price_only.price, 100.0);
        assert_eq!(price_only.price_change_pct_24h, None);
        assert_eq!(price_only.volume_24h, None);
        assert_eq!(price_only.high_24h, None);
        assert_eq!(price_only.low_24h, None);
        assert_eq!(
            serde_json::to_value(&price_only.microstructure).unwrap(),
            serde_json::to_value(MarketMicrostructure::default()).unwrap()
        );

        let full = &loaded[1];
        assert!(!full.is_price_only());
        assert_eq!(full.volume_24h, Some(5_000.0));
        assert_eq!(full.high_24h, v4.high_24h);
        assert_eq!(full.price_change_pct_24h, Some(1.0));
    }

    /// 38 days of hourly v3 history before 23 days of 15-minute v4 samples,
    /// as on 24 Dec 2026. The v3 rows supply the 60-day momentum and drawdown
    /// from their prices; every other feature equals the v4-only value.
    #[test]
    fn price_only_history_feeds_long_momentum_and_drawdown_only() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_798_080_000.0;
        let v4 = (0..=23 * 96)
            .map(|index| {
                let age = (23 * 96 - index) as f64 * 900.0;
                let price = 1.0 + 0.2 * index as f64 / (23.0 * 96.0);
                v4_row("SOL/USDT", now - age, price, 1_000.0 + index as f64)
            })
            .collect::<Vec<_>>();
        // Flat at 1.5 with one 2.0 peak 40 days back; one sample sits exactly
        // at the 60-day window start.
        let v3 = (24 * 24..=61 * 24)
            .rev()
            .map(|hours_back| {
                let price = if hours_back == 40 * 24 { 2.0 } else { 1.5 };
                stored_v3_row("SOL/USDT", now - hours_back as f64 * 3_600.0, price)
            })
            .filter_map(history_sample)
            .collect::<Vec<_>>();
        let combined = v3.iter().chain(v4.iter()).cloned().collect::<Vec<_>>();

        let without = compute_features(&v4, now, &config).expect("v4 features");
        let with = compute_features(&combined, now, &config).expect("combined features");

        assert_eq!(without.momentum_long_pct, None, "23 days is not 60");
        assert_eq!(without.drawdown_pct, None);
        let long = with.momentum_long_pct.expect("60 days are covered");
        assert!((long - (1.2 / 1.5 - 1.0) * 100.0).abs() < 1e-9, "{long}");
        let drawdown = with.drawdown_pct.expect("a 60-day peak is known");
        // The v3 price peak, not its stored 1e9 "high_24h".
        assert!(
            (drawdown - (1.2 / 2.0 - 1.0) * 100.0).abs() < 1e-9,
            "{drawdown}"
        );

        assert_eq!(with.momentum_short_pct, without.momentum_short_pct);
        assert_eq!(with.momentum_mid_pct, without.momentum_mid_pct);
        assert_eq!(with.volatility_pct, without.volatility_pct);
        assert_eq!(
            with.volume_ratio_short_long,
            without.volume_ratio_short_long
        );
        // `samples` is an ELM input: it counts full observations only, so it
        // keeps the range the model was trained on.
        assert_eq!(with.samples, without.samples);
    }

    #[test]
    fn price_only_rows_never_become_replay_frames_but_feed_their_history() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let replay = NativeBacktestConfig {
            frame_interval_seconds: 3_600,
            symbol_limit: 2,
            ..Default::default()
        };
        let now = 1_798_080_000.0;
        let first_v4 = now - 10.0 * 3_600.0;
        let mut samples = (11..=61 * 24)
            .rev()
            .map(|hours_back| {
                stored_v3_row("BTC/USDT", now - hours_back as f64 * 3_600.0, 80_000.0)
            })
            .filter_map(history_sample)
            .collect::<Vec<_>>();
        samples.extend(
            (0..=10)
                .map(|index| v4_row("BTC/USDT", first_v4 + index as f64 * 3_600.0, 81_000.0, 9.0)),
        );
        let frames = build_native_backtest_frames(
            HashMap::from([(market_feature_key("bitget", "BTC/USDT"), samples)]),
            &config,
            &replay,
        );
        // A frame needs `min_samples` full observations, as before v3 rows
        // were reloaded; after that, one frame per v4 sample and none for v3.
        let min_samples = config.min_samples;
        assert_eq!(frames.len(), 11 - (min_samples - 1));
        assert!(
            frames
                .iter()
                .flat_map(|frame| frame.snapshots.iter())
                .all(|snapshot| snapshot.fetched_at >= first_v4
                    && snapshot.volume_24h == Some(9.0))
        );
        let key = market_feature_key("bitget", "BTC/USDT");
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(frame.historical_features[&key].samples, min_samples + index);
        }
        let latest = frames.last().unwrap();
        let features = &latest.historical_features[&key];
        assert!(features.momentum_long_pct.is_some_and(|pct| pct > 1.2));
    }

    #[test]
    fn only_listed_contracts_are_price_only() {
        assert_eq!(
            reloadable_contracts(),
            [MARKET_DATALAKE_SCHEMA_VERSION as i32, 3]
        );
        let row = |contract: i32| MarketSample {
            observation_time_contract: contract,
            ..v4_row("ETH/USDT", 1_798_080_000.0, 1.0, 1.0)
        };
        assert!(row(4).is_full_observation() && !row(4).is_price_only());
        assert!(row(3).is_price_only() && !row(3).is_full_observation());
        // Older contracts, and any contract this build does not know (a
        // future v5 row read by this build), are neither: they never reload.
        for contract in [0, 1, 2, 5] {
            assert!(!row(contract).is_price_only());
            assert!(!row(contract).is_full_observation());
            assert!(history_sample(row(contract)).is_none());
        }
    }

    /// Thinly sampled live symbols with v3 history: the features exist only
    /// once there are `min_samples` full observations, and then count only
    /// those, whatever the v3 history holds.
    #[test]
    fn the_sample_count_and_minimum_cover_full_observations_only() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_798_080_000.0;
        let v3 = (2..=61 * 24)
            .rev()
            .map(|hours_back| stored_v3_row("ADA/USDT", now - hours_back as f64 * 3_600.0, 0.5))
            .filter_map(history_sample)
            .collect::<Vec<_>>();
        let with_v4 = |count: usize| {
            let mut samples = v3.clone();
            samples.extend((0..count).map(|index| {
                v4_row(
                    "ADA/USDT",
                    now - (count - 1 - index) as f64 * 600.0,
                    0.6,
                    10.0,
                )
            }));
            samples
        };
        assert!(
            compute_features(&with_v4(config.min_samples - 1), now, &config).is_none(),
            "v3 rows never make up the minimum"
        );
        let features =
            compute_features(&with_v4(config.min_samples), now, &config).expect("features");
        assert_eq!(features.samples, config.min_samples);
        assert!(features.momentum_long_pct.is_some());
    }

    /// v3 and v4 rows interleaved in time, as where v3 bootstrap candles
    /// overlap live v4 samples: prices from both feed the momentum windows;
    /// volatility, volume and the sample count come from v4 rows only; and
    /// only v4 rows become replay frames.
    #[test]
    fn interleaved_price_only_rows_feed_prices_only() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_798_080_000.0;
        let cycles = 2 * 96;
        let v4 = (0..=cycles)
            .map(|index| {
                let price = 1.0 + 0.001 * index as f64 + 0.01 * (index as f64).sin();
                v4_row(
                    "DOT/USDT",
                    now - (cycles - index) as f64 * 900.0,
                    price,
                    100.0 + index as f64,
                )
            })
            .collect::<Vec<_>>();
        // A v3 row half-way between consecutive v4 rows, priced between them.
        let v3 = v4
            .windows(2)
            .map(|pair| {
                stored_v3_row(
                    "DOT/USDT",
                    (pair[0].captured_ts + pair[1].captured_ts) / 2.0,
                    (pair[0].price + pair[1].price) / 2.0,
                )
            })
            .filter_map(history_sample)
            .collect::<Vec<_>>();
        let mut combined = v3.iter().chain(v4.iter()).cloned().collect::<Vec<_>>();
        combined.sort_by(|left, right| left.captured_ts.total_cmp(&right.captured_ts));

        let without = compute_features(&v4, now, &config).expect("v4 features");
        let with = compute_features(&combined, now, &config).expect("combined features");
        assert_eq!(with.samples, without.samples);
        assert_eq!(with.volatility_pct, without.volatility_pct);
        assert_eq!(
            with.volume_ratio_short_long,
            without.volume_ratio_short_long
        );
        // Both momentum windows start exactly on a v4 row, so the v3 rows
        // between v4 rows change no momentum.
        assert!(with.momentum_short_pct.is_some());
        assert_eq!(with.momentum_short_pct, without.momentum_short_pct);
        assert!(with.momentum_mid_pct.is_some());
        assert_eq!(with.momentum_mid_pct, without.momentum_mid_pct);

        let frames = build_native_backtest_frames(
            HashMap::from([(market_feature_key("bitget", "DOT/USDT"), combined)]),
            &config,
            &NativeBacktestConfig {
                frame_interval_seconds: 60,
                symbol_limit: 1,
                ..Default::default()
            },
        );
        let v4_times = v4.iter().map(|row| row.captured_ts).collect::<Vec<_>>();
        assert!(!frames.is_empty());
        assert!(
            frames
                .iter()
                .all(|frame| frame.snapshots.iter().all(|snapshot| {
                    v4_times.contains(&snapshot.fetched_at) && snapshot.volume_24h.is_some()
                }))
        );
    }

    /// The Postgres mirror only fills gaps in the file lake, except that a
    /// full observation always replaces a price-only row for its bucket.
    #[tokio::test]
    async fn mirror_rows_replace_cached_rows_only_to_upgrade_them() {
        let temp = tempdir().unwrap();
        let mut trading = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        trading.normalize();
        let lake = MarketDataLake::new(&trading, None, SharedTradingState::new(10, 10)).await;
        let ts = 1_798_080_000.0;
        async fn cached(lake: &MarketDataLake, symbol: &str) -> Vec<(i32, f64)> {
            let state = lake.state.lock().await;
            state.samples_by_symbol[&market_feature_key("bitget", symbol)]
                .iter()
                .map(|sample| (sample.observation_time_contract, sample.price))
                .collect()
        }

        // A v4 mirror row upgrades a cached v3 row of the same minute, even
        // an earlier one.
        let v3 = history_sample(stored_v3_row("LINK/USDT", ts + 10.0, 1.0)).unwrap();
        lake.merge_samples_into_cache(std::slice::from_ref(&v3))
            .await;
        lake.merge_mirror_samples_into_cache(&[v4_row("LINK/USDT", ts + 5.0, 2.0, 1.0)])
            .await;
        assert_eq!(cached(&lake, "LINK/USDT").await, [(4, 2.0)]);

        // A v3 mirror row never replaces a cached v4 row, even if later.
        lake.merge_samples_into_cache(&[v4_row("UNI/USDT", ts, 3.0, 1.0)])
            .await;
        let later_v3 = history_sample(stored_v3_row("UNI/USDT", ts + 5.0, 4.0)).unwrap();
        lake.merge_mirror_samples_into_cache(std::slice::from_ref(&later_v3))
            .await;
        assert_eq!(cached(&lake, "UNI/USDT").await, [(4, 3.0)]);

        // Between rows of the same kind the file's row stays, as before.
        lake.merge_mirror_samples_into_cache(&[v4_row("UNI/USDT", ts + 5.0, 5.0, 1.0)])
            .await;
        assert_eq!(cached(&lake, "UNI/USDT").await, [(4, 3.0)]);
        // ... and a file row of the same kind replaces by observation time.
        lake.merge_samples_into_cache(&[v4_row("UNI/USDT", ts + 5.0, 6.0, 1.0)])
            .await;
        assert_eq!(cached(&lake, "UNI/USDT").await, [(4, 6.0)]);
    }

    #[tokio::test]
    #[ignore = "requires an isolated loopback PostgreSQL gail_test_history database"]
    async fn postgres_reloads_price_only_and_full_rows_but_no_older_contract() {
        let _serial = POSTGRES_TESTS.lock().await;
        let dsn = std::env::var("GAIL_TEST_POSTGRES_DSN").expect("isolated test DSN");
        let parsed: tokio_postgres::Config = dsn.parse().unwrap();
        assert_eq!(parsed.get_dbname(), Some("gail_test_history"));
        assert!(parsed.get_hosts().iter().all(
            |host| matches!(host, tokio_postgres::config::Host::Tcp(name) if name == "127.0.0.1")
        ));
        initialize_postgres_schema(&dsn).await.unwrap();
        let symbol = "PGTEST/USDT";
        // The other Postgres test counts every row in the table, so this test
        // clears its own rows before it starts and before it asserts.
        let client = connect_postgres_client(&dsn).await.unwrap();
        let clear = "DELETE FROM gail_market_snapshots WHERE symbol = $1";
        client.execute(clear, &[&symbol]).await.unwrap();
        let ts = 1_798_080_000.0;
        let v2 = MarketSample {
            observation_time_contract: 2,
            ..stored_v3_row(symbol, ts, 1.0)
        };
        let v3 = stored_v3_row(symbol, ts + 60.0, 2.0);
        let v4 = v4_row(symbol, ts + 120.0, 3.0, 7.0);
        let future = MarketSample {
            observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32 + 1,
            ..v4_row(symbol, ts + 180.0, 4.0, 7.0)
        };
        persist_samples_postgres(&dsn, &[v2, v3, v4, future])
            .await
            .unwrap();
        let loaded = load_samples_from_postgres(&dsn, "bitget", symbol, 0.0)
            .await
            .unwrap();
        client.execute(clear, &[&symbol]).await.unwrap();
        assert_eq!(
            loaded
                .iter()
                .map(|sample| (sample.observation_time_contract, sample.price))
                .collect::<Vec<_>>(),
            [(3, 2.0), (4, 3.0)]
        );
        assert!(loaded[0].is_price_only());
        assert_eq!(loaded[0].volume_24h, None);
        assert_eq!(loaded[0].high_24h, None);
        assert_eq!(loaded[0].microstructure.quote_volume_24h, None);
        assert_eq!(loaded[1].volume_24h, Some(7.0));
    }

    #[tokio::test]
    async fn a_price_only_row_never_displaces_a_full_observation() {
        let full = v4_row("XRP/USDT", 1_798_080_000.0, 2.0, 7.0);
        let later_price_only = history_sample(MarketSample {
            captured_ts: full.captured_ts + 10.0,
            ..stored_v3_row("XRP/USDT", full.captured_ts, 1.0)
        })
        .unwrap();
        assert_eq!(full.captured_bucket, later_price_only.captured_bucket);

        for kept in [
            dedupe_samples_by_symbol(vec![full.clone(), later_price_only.clone()]),
            dedupe_samples_by_symbol(vec![later_price_only.clone(), full.clone()]),
        ] {
            assert_eq!(kept.len(), 1);
            assert_eq!(kept[0].price, 2.0);
            assert!(!kept[0].is_price_only());
        }

        let temp = tempdir().unwrap();
        let mut trading = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        trading.normalize();
        let lake = MarketDataLake::new(&trading, None, SharedTradingState::new(10, 10)).await;
        lake.merge_samples_into_cache(std::slice::from_ref(&full))
            .await;
        lake.merge_samples_into_cache(std::slice::from_ref(&later_price_only))
            .await;
        let state = lake.state.lock().await;
        let cached = &state.samples_by_symbol[&market_feature_key("bitget", "XRP/USDT")];
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].price, 2.0);
    }

    #[tokio::test]
    async fn legacy_observation_times_are_retained_on_disk_but_excluded_from_replay() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("history.jsonl");
        let legacy = MarketSample {
            exchange: "binance".into(),
            symbol: "BTC/USDT".into(),
            captured_ts: 1700000000.0,
            price: 100.0,
            ..Default::default()
        };
        let verified = MarketSample {
            observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
            captured_ts: 1700003600.0,
            captured_bucket: 1700003600 / 60,
            ..legacy.clone()
        };
        append_samples_to_file(&path, &[legacy, verified.clone()])
            .await
            .unwrap();
        let loaded = load_samples_from_file(
            &path,
            &HashSet::from([market_feature_key("binance", "BTC/USDT")]),
            0.0,
        )
        .await
        .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].captured_ts, verified.captured_ts);
        assert_eq!(
            fs::read_to_string(&path).await.unwrap().lines().count(),
            2,
            "audit history is preserved"
        );
        let absent_marker: MarketSample = serde_json::from_value(serde_json::json!({"exchange":"binance","symbol":"BTC/USDT","price":100,"captured_ts":1700000000})).unwrap();
        assert_eq!(absent_marker.observation_time_contract, 0);
    }

    #[test]
    fn datalake_does_not_replace_invalid_observation_times_with_now() {
        let mut snapshot = MarketSnapshot {
            price: 100.0,
            ..Default::default()
        };
        for timestamp in [0.0, -1.0, f64::NAN, now_ts() + 3600.0] {
            snapshot.fetched_at = timestamp;
            assert!(sample_from_snapshot(&snapshot, 60).is_none());
        }
        snapshot.fetched_at = now_ts() - 100.0;
        assert_eq!(
            sample_from_snapshot(&snapshot, 60)
                .unwrap()
                .observation_time_contract,
            MARKET_DATALAKE_SCHEMA_VERSION as i32
        );
    }

    #[test]
    fn feature_key_is_case_normalized() {
        assert_eq!(
            market_feature_key("Binance", "bnb/usdt"),
            "binance|BNB/USDT"
        );
        assert_eq!(
            market_feature_key("Bitget : NEUTRAL (Indexing 6 coins)", "doge/usdt"),
            "bitget|DOGE/USDT"
        );
    }

    #[tokio::test]
    async fn ingest_deduplicates_bucketed_samples() {
        let temp = tempdir().expect("temp dir");
        let mut config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            market_datalake_bucket_seconds: 60,
            ..TradingConfig::default()
        };
        config.normalize();
        let lake = MarketDataLake::new(&config, None, SharedTradingState::new(100, 100)).await;
        let base_ts = 1_717_430_000.0;
        let snapshots = vec![
            MarketSnapshot {
                exchange: "binance".to_string(),
                symbol: "BNB/USDT".to_string(),
                price: 620.0,
                price_change_pct_1h: None,
                price_change_pct_24h: Some(2.0),
                volume_24h: Some(1_000_000.0),
                volume_change_pct: None,
                high_24h: Some(625.0),
                low_24h: Some(610.0),
                fetched_at: base_ts,
                microstructure: Default::default(),
            },
            MarketSnapshot {
                exchange: "Binance".to_string(),
                symbol: "bnb/usdt".to_string(),
                price: 621.5,
                price_change_pct_1h: None,
                price_change_pct_24h: Some(2.3),
                volume_24h: Some(1_010_000.0),
                volume_change_pct: None,
                high_24h: Some(626.0),
                low_24h: Some(611.0),
                fetched_at: base_ts + 10.0,
                microstructure: Default::default(),
            },
        ];

        let summary = lake.ingest_snapshots(&snapshots).await;
        assert_eq!(summary.received, 2);
        assert_eq!(summary.persisted, 1);
        assert_eq!(summary.deduplicated, 1);
        assert!(summary.file_error.is_none());
    }

    #[tokio::test]
    async fn computes_history_features_from_incremental_samples() {
        let temp = tempdir().expect("temp dir");
        let mut config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            market_datalake_bucket_seconds: 60,
            market_datalake_short_window_minutes: 30,
            market_datalake_mid_window_hours: 2,
            market_datalake_long_window_days: 2,
            market_datalake_min_samples: 4,
            ..TradingConfig::default()
        };
        config.normalize();
        let lake = MarketDataLake::new(&config, None, SharedTradingState::new(100, 100)).await;

        let base_ts = 1_717_430_000.0;
        let mut snapshots = Vec::new();
        // 2h25m of 5-minute samples: the 30-minute and 2-hour windows are
        // covered, the 2-day window is not.
        for idx in 0..30 {
            let price = 600.0 + idx as f64 * 2.0;
            snapshots.push(MarketSnapshot {
                exchange: "binance".to_string(),
                symbol: "BNB/USDT".to_string(),
                price,
                price_change_pct_1h: None,
                price_change_pct_24h: Some((price - 600.0) / 600.0 * 100.0),
                volume_24h: Some(1_000_000.0 + idx as f64 * 50_000.0),
                volume_change_pct: None,
                high_24h: Some(price + 3.0),
                low_24h: Some(price - 3.0),
                fetched_at: base_ts + idx as f64 * 300.0,
                microstructure: Default::default(),
            });
        }
        let summary = lake.ingest_snapshots(&snapshots).await;
        assert_eq!(summary.persisted, 30);

        let features = lake.features_for_symbol("binance", "BNB/USDT").await;
        let features = features.expect("features");
        assert!(features.samples >= 4);
        assert!(features.momentum_short_pct.unwrap_or(0.0) > 0.0);
        assert!(features.momentum_mid_pct.unwrap_or(0.0) > 0.0);
        assert!(features.volume_ratio_short_long.unwrap_or(1.0) > 0.0);
        assert_eq!(features.span_seconds, Some(29.0 * 300.0));
        assert_eq!(
            features.momentum_long_pct, None,
            "2h25m of history is not a 2-day momentum"
        );
        assert_eq!(features.drawdown_pct, None);
        assert!(features.volatility_pct.is_some());
    }

    fn hourly_samples(symbol: &str, prices: &[f64], end_ts: f64) -> Vec<MarketSample> {
        let count = prices.len();
        prices
            .iter()
            .enumerate()
            .map(|(index, price)| MarketSample {
                observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
                exchange: "bitget".to_string(),
                symbol: symbol.to_string(),
                captured_ts: end_ts - (count - 1 - index) as f64 * 3_600.0,
                price: *price,
                ..MarketSample::default()
            })
            .collect()
    }

    /// Regression for the 1 Dec XRP/ADA scorecards. XRP had 300 days of
    /// bootstrapped history and reported its real 60-day move (-35 %); ADA had
    /// 21 hours of live samples and reported that as its "60-day" momentum. The
    /// two values shared a label but not a horizon.
    #[test]
    fn windowed_features_require_history_that_covers_the_window() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_796_158_849.0;

        // 21 hours of hourly samples: short (60 min) and nothing longer.
        let prices = (0..22)
            .map(|hour| 0.1463 + hour as f64 * 0.0002)
            .collect::<Vec<_>>();
        let short = compute_features(&hourly_samples("ADA/USDT", &prices, now), now, &config)
            .expect("enough samples for features");
        assert!(short.momentum_short_pct.is_some());
        assert_eq!(short.momentum_mid_pct, None, "21h does not cover 24h");
        assert_eq!(short.momentum_long_pct, None, "21h does not cover 60 days");
        assert_eq!(short.drawdown_pct, None, "no 60-day peak is known");
        assert_eq!(short.span_seconds, Some(21.0 * 3_600.0));

        // 61 days of hourly samples falling from 1.47 to 0.95: every window
        // is covered and the long momentum is the real move.
        let hours = 61 * 24;
        let prices = (0..=hours)
            .map(|hour| 1.47 - (1.47 - 0.95) * hour as f64 / hours as f64)
            .collect::<Vec<_>>();
        let long = compute_features(&hourly_samples("XRP/USDT", &prices, now), now, &config)
            .expect("features");
        let momentum_long = long.momentum_long_pct.expect("60 days are covered");
        assert!(
            (-36.0..-33.0).contains(&momentum_long),
            "a genuine 60-day decline is kept, got {momentum_long}"
        );
        assert!(long.momentum_mid_pct.is_some());
        assert!(long.drawdown_pct.is_some_and(|drawdown| drawdown < -30.0));
    }

    fn samples_every(
        symbol: &str,
        interval_seconds: f64,
        count: usize,
        end_ts: f64,
    ) -> Vec<MarketSample> {
        (0..count)
            .map(|index| {
                let age = (count - 1 - index) as f64 * interval_seconds;
                MarketSample {
                    observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
                    exchange: "bitget".to_string(),
                    symbol: symbol.to_string(),
                    captured_ts: end_ts - age,
                    // Rising by 0.01 a sample from 1.00.
                    price: 1.0 + 0.01 * index as f64,
                    ..MarketSample::default()
                }
            })
            .collect()
    }

    /// Regression for the 24 Dec finding: live 900 s evaluation cycles ran a
    /// few seconds long, the sample four cycles back fell just outside the
    /// 60-minute window, and the short momentum was "n/a" for most rows.
    #[test]
    fn a_sample_just_outside_the_window_start_anchors_the_window() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_798_080_000.0;
        // A 904 s cadence: the sample four cycles back is 3,616 s old.
        let samples = samples_every("ETH/USDT", 904.0, 120, now);
        let features = compute_features(&samples, now, &config).expect("features");
        let short = features
            .momentum_short_pct
            .expect("a 60-minute window sampled every 15 minutes is covered");
        let expected = (samples[119].price / samples[115].price - 1.0) * 100.0;
        assert!((short - expected).abs() < 1e-9, "{short} vs {expected}");

        // A 30-minute cadence, two cycles back at 3,610 s.
        let samples = samples_every("TRX/USDT", 1_805.0, 60, now);
        let features = compute_features(&samples, now, &config).expect("features");
        assert!(features.momentum_short_pct.is_some());
    }

    #[test]
    fn a_sample_far_outside_the_window_start_is_not_used() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let now = 1_798_080_000.0;
        // A 50-minute cadence: the first sample inside the 60-minute window
        // is 3,000 s old (83 %) and the one before is 2,400 s outside it,
        // beyond the 360 s slack, so the short momentum stays unknown.
        let samples = samples_every("ENA/USDT", 3_000.0, 40, now);
        let features = compute_features(&samples, now, &config).expect("features");
        assert_eq!(features.momentum_short_pct, None);

        // A sample exactly at the window start is used as it is, and the one
        // before it is not preferred.
        let samples = samples_every("BTC/USDT", 900.0, 120, now);
        let features = compute_features(&samples, now, &config).expect("features");
        let expected = (samples[119].price / samples[115].price - 1.0) * 100.0;
        assert!((features.momentum_short_pct.unwrap() - expected).abs() < 1e-9);
    }

    /// Samples at the given ages before `anchor_ts`, oldest first, priced
    /// 1.00, 1.01, 1.02, ... so a window's momentum names its first sample.
    fn samples_at_ages(symbol: &str, ages: &[f64], anchor_ts: f64) -> Vec<MarketSample> {
        let mut ages = ages.to_vec();
        ages.sort_by(|left, right| right.total_cmp(left));
        ages.iter()
            .enumerate()
            .map(|(index, age)| MarketSample {
                observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
                exchange: "bitget".to_string(),
                symbol: symbol.to_string(),
                captured_ts: anchor_ts - age,
                price: 1.0 + 0.01 * index as f64,
                ..MarketSample::default()
            })
            .collect()
    }

    /// Each window starts at the sample just outside it only when that
    /// sample is within the slack (10 % of the window) and strictly nearer
    /// the window start than the first sample inside it.
    #[test]
    fn every_window_start_prefers_the_nearer_edge_sample_within_the_slack() {
        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let anchor = 1_798_080_000.0;
        type Pick = fn(&MarketHistoricalFeatures) -> Option<f64>;
        let windows: [(&str, f64, Pick); 3] = [
            ("short", config.short_window_seconds as f64, |f| {
                f.momentum_short_pct
            }),
            ("mid", config.mid_window_seconds as f64, |f| {
                f.momentum_mid_pct
            }),
            ("long", config.long_window_seconds as f64, |f| {
                f.momentum_long_pct
            }),
        ];
        // (case, seconds outside the start, seconds inside it, both in
        // slack units, and which sample should start the window)
        let cases = [
            ("outside is nearer", 0.3, 0.5, Some("outside")),
            ("inside is nearer", 0.5, 0.3, Some("inside")),
            ("a tie keeps the inside sample", 0.4, 0.4, Some("inside")),
            // The first inside sample covers only 85 %; the edge sample
            // makes the window covered.
            (
                "the edge sample rescues coverage",
                0.5,
                1.5,
                Some("outside"),
            ),
            ("beyond the slack is never used", 1.2, 1.5, None),
        ];
        for (window_name, window, pick) in windows {
            let slack = window * (1.0 - HISTORY_WINDOW_MIN_COVERAGE);
            for (case, outside, inside, expected) in cases {
                // Enough recent samples for the long window's minimum.
                let mut ages = (0..10)
                    .map(|step| window * 0.05 * step as f64)
                    .collect::<Vec<_>>();
                ages.push(window - inside * slack);
                ages.push(window + outside * slack);
                let samples = samples_at_ages("ETH/USDT", &ages, anchor);
                let features = compute_features(&samples, anchor, &config).expect("features");
                let last = samples.last().unwrap().price;
                let expected = expected.map(|start| {
                    let first = match start {
                        "outside" => samples[0].price,
                        _ => samples[1].price,
                    };
                    (last / first - 1.0) * 100.0
                });
                let actual = pick(&features);
                match (actual, expected) {
                    (Some(actual), Some(expected)) => assert!(
                        (actual - expected).abs() < 1e-9,
                        "{window_name}: {case}: {actual} vs {expected}"
                    ),
                    (None, None) => {}
                    _ => panic!("{window_name}: {case}: {actual:?} vs {expected:?}"),
                }
            }
        }
    }

    /// The replay frame for an observation must give the quant evaluator the
    /// same inputs the live cycle gave it for that observation.
    #[test]
    fn a_replay_frame_and_the_live_snapshot_give_the_quant_the_same_inputs() {
        use crate::trading::quant::{QuantParameters, evaluate_symbol};

        let config = MarketDataLakeConfig::from_trading_config(&TradingConfig::default(), None);
        let replay_config = NativeBacktestConfig {
            frame_interval_seconds: 900,
            symbol_limit: 1,
            ..Default::default()
        };
        // Thirty hours of 15-minute live snapshots as the graph feed builds
        // them: no 1 h or volume change, and a 24 h change that differs from
        // the lake's short momentum.
        let end = 1_790_000_000.0;
        let live = (0..120)
            .map(|index| {
                let price = 2.0 + 0.004 * index as f64 + 0.03 * (index as f64 * 0.7).sin();
                MarketSnapshot {
                    exchange: "bitget".to_string(),
                    symbol: "ETH/USDT".to_string(),
                    price,
                    price_change_pct_1h: None,
                    price_change_pct_24h: Some(-1.5 + 0.01 * index as f64),
                    volume_24h: Some(1_000_000.0 + 5_000.0 * index as f64),
                    volume_change_pct: None,
                    high_24h: Some(price * 1.02),
                    low_24h: Some(price * 0.97),
                    fetched_at: end - (119 - index) as f64 * 900.0,
                    microstructure: Default::default(),
                }
            })
            .collect::<Vec<_>>();
        let samples = live
            .iter()
            .map(|snapshot| sample_from_snapshot(snapshot, 60).expect("valid sample"))
            .collect::<Vec<_>>();
        let key = market_feature_key("bitget", "ETH/USDT");
        let frames = build_native_backtest_frames(
            HashMap::from([(key.clone(), samples.clone())]),
            &config,
            &replay_config,
        );
        let frame = frames.last().expect("frames");
        let replayed = &frame.snapshots[0];
        let replayed_features = &frame.historical_features[&key];

        let live_snapshot = live.last().unwrap();
        let live_features = compute_features(&samples, end, &config).expect("features");
        assert!(live_features.momentum_short_pct.is_some());
        assert_ne!(
            live_features.momentum_short_pct, live_snapshot.price_change_pct_24h,
            "the test must tell the two sources apart"
        );

        assert_eq!(
            serde_json::to_value(replayed).unwrap(),
            serde_json::to_value(live_snapshot).unwrap()
        );
        assert_eq!(
            serde_json::to_value(replayed_features).unwrap(),
            serde_json::to_value(&live_features).unwrap()
        );
        let parameters = QuantParameters::default();
        let from_replay = evaluate_symbol(&parameters, replayed, Some(replayed_features));
        let from_live = evaluate_symbol(&parameters, live_snapshot, Some(&live_features));
        assert_eq!(from_replay.signal, from_live.signal);
        assert_eq!(from_replay.confidence, from_live.confidence);
        assert_eq!(from_replay.risk_score, from_live.risk_score);
        assert_eq!(from_replay.actionable, from_live.actionable);
    }

    #[tokio::test]
    async fn bootstrap_is_required_when_metadata_is_missing() {
        let temp = tempdir().expect("temp dir");
        let mut config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        config.normalize();
        let lake = MarketDataLake::new(&config, None, SharedTradingState::new(100, 100)).await;
        let reason = lake.bootstrap_required_reason().await;
        assert_eq!(reason.as_deref(), Some("initial_startup"));
    }

    #[tokio::test]
    async fn restart_recovers_market_history_from_the_file_lake() {
        let temp = tempdir().expect("temp dir");
        let mut config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            market_datalake_bucket_seconds: 60,
            market_datalake_short_window_minutes: 30,
            market_datalake_mid_window_hours: 2,
            market_datalake_long_window_days: 1,
            market_datalake_min_samples: 4,
            ..TradingConfig::default()
        };
        config.normalize();
        let first = MarketDataLake::new(&config, None, SharedTradingState::new(100, 100)).await;
        let base_ts = now_ts() - 3_600.0;
        let snapshots = (0..12)
            .map(|idx| {
                let price = 600.0 + idx as f64 * 2.0;
                MarketSnapshot {
                    exchange: "binance".to_string(),
                    symbol: "BNB/USDT".to_string(),
                    price,
                    price_change_pct_1h: None,
                    price_change_pct_24h: Some((price - 600.0) / 600.0 * 100.0),
                    volume_24h: Some(1_000_000.0),
                    volume_change_pct: None,
                    high_24h: Some(price + 1.0),
                    low_24h: Some(price - 1.0),
                    fetched_at: base_ts + idx as f64 * 300.0,
                    microstructure: Default::default(),
                }
            })
            .collect::<Vec<_>>();
        let summary = first.ingest_snapshots(&snapshots).await;
        assert_eq!(summary.persisted, snapshots.len());
        drop(first);

        let restarted = MarketDataLake::new(&config, None, SharedTradingState::new(100, 100)).await;
        let features = restarted
            .features_for_symbol("binance", "BNB/USDT")
            .await
            .expect("file-backed history should be recovered after restart");
        assert!(features.samples >= 4);
        // 55 minutes of recovered samples cover the 30-minute window only.
        assert!(features.momentum_short_pct.unwrap_or_default() > 0.0);
        assert_eq!(features.momentum_mid_pct, None);
    }

    /// Regression: the file reload deduplicated by minute bucket alone, so
    /// the ~20 symbols an evaluation cycle stores in the same minute came
    /// back as one. That is all the history a restart has while the
    /// Postgres mirror is not ready (24 Dec 2026, 02:46 UTC).
    #[tokio::test]
    async fn a_file_reload_keeps_every_symbol_sampled_in_the_same_minute() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("history.jsonl");
        let bucket_start = 1_798_080_000.0;
        let row = |exchange: &str, symbol: &str, offset: f64, price: f64| MarketSample {
            observation_time_contract: MARKET_DATALAKE_SCHEMA_VERSION as i32,
            exchange: exchange.into(),
            symbol: symbol.into(),
            captured_ts: bucket_start + offset,
            captured_bucket: ((bucket_start + offset) / 60.0).floor() as i64,
            price,
            ..Default::default()
        };
        let mut rows = (0..20)
            .map(|index| row("bitget", &format!("COIN{index}/USDT"), index as f64, 1.0))
            .collect::<Vec<_>>();
        // The same base on another quote and on another venue is a different
        // market; a repeat of a market in the same minute keeps the latest.
        rows.push(row("bitget", "COIN0/USDC", 30.0, 2.0));
        rows.push(row("binance", "COIN0/USDT", 31.0, 3.0));
        rows.push(row("bitget", "COIN0/USDT", 40.0, 4.0));
        rows.push(row("bitget", "COIN1/USDT", 0.5, 5.0));
        assert!(
            rows.iter()
                .all(|row| row.captured_bucket == rows[0].captured_bucket)
        );
        append_samples_to_file(&path, &rows).await.unwrap();

        let targets = rows
            .iter()
            .map(|row| market_feature_key(&row.exchange, &row.symbol))
            .collect::<HashSet<_>>();
        let loaded = load_samples_from_file(&path, &targets, 0.0).await.unwrap();
        let prices = loaded
            .iter()
            .map(|sample| {
                (
                    market_feature_key(&sample.exchange, &sample.symbol),
                    sample.price,
                )
            })
            .collect::<HashMap<_, _>>();
        assert_eq!(loaded.len(), 22, "one row per market");
        assert_eq!(prices.len(), 22);
        assert_eq!(prices[&market_feature_key("bitget", "COIN0/USDT")], 4.0);
        assert_eq!(prices[&market_feature_key("bitget", "COIN0/USDC")], 2.0);
        assert_eq!(prices[&market_feature_key("binance", "COIN0/USDT")], 3.0);
        // The earlier repeat (0.5 s) does not replace the 1 s row.
        assert_eq!(prices[&market_feature_key("bitget", "COIN1/USDT")], 1.0);
        for index in 2..20 {
            assert_eq!(
                prices[&market_feature_key("bitget", &format!("COIN{index}/USDT"))],
                1.0
            );
        }
    }

    #[tokio::test]
    async fn full_postgres_queue_does_not_block_file_persistence() {
        let temp = tempdir().expect("temp dir");
        let mut trading_config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            market_datalake_bucket_seconds: 60,
            ..TradingConfig::default()
        };
        trading_config.normalize();
        let config = Arc::new(MarketDataLakeConfig::from_trading_config(
            &trading_config,
            Some("postgres://unavailable.invalid/gail".to_string()),
        ));
        let (sender, _receiver) = mpsc::channel(MARKET_DATALAKE_POSTGRES_MIRROR_QUEUE_CAPACITY);
        for _ in 0..MARKET_DATALAKE_POSTGRES_MIRROR_QUEUE_CAPACITY {
            sender
                .try_send(PostgresMirrorTask::Persist(Vec::new()))
                .expect("fill bounded worker queue");
        }
        let lake = MarketDataLake {
            config,
            state: Arc::new(Mutex::new(MarketDataLakeState::default())),
            postgres_mirror_tx: Some(sender),
            log_state: SharedTradingState::new(100, 100),
        };
        let snapshot = MarketSnapshot {
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            price: 3_000.0,
            price_change_pct_1h: None,
            price_change_pct_24h: Some(1.0),
            volume_24h: Some(1_000.0),
            volume_change_pct: None,
            high_24h: Some(3_100.0),
            low_24h: Some(2_900.0),
            fetched_at: now_ts(),
            microstructure: Default::default(),
        };

        let summary =
            tokio::time::timeout(Duration::from_secs(2), lake.ingest_snapshots(&[snapshot]))
                .await
                .expect("ingestion must not wait for the full Postgres queue");
        assert_eq!(summary.persisted, 1);
        assert!(summary.file_error.is_none());
        assert!(
            summary
                .postgres_error
                .as_deref()
                .is_some_and(|error| error.contains("queue is full"))
        );
        let contents = fs::read_to_string(&lake.config.file_path)
            .await
            .expect("durable file lake");
        assert_eq!(contents.lines().count(), 1);
    }

    #[tokio::test]
    async fn postgres_history_never_replaces_a_file_lake_bucket() {
        let temp = tempdir().expect("temp dir");
        let trading_config = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        let lake = MarketDataLake {
            config: Arc::new(MarketDataLakeConfig::from_trading_config(
                &trading_config,
                None,
            )),
            state: Arc::new(Mutex::new(MarketDataLakeState::default())),
            postgres_mirror_tx: None,
            log_state: SharedTradingState::new(100, 100),
        };
        let file_sample = MarketSample {
            exchange: "binance".to_string(),
            symbol: "BTC/USDT".to_string(),
            captured_ts: 100.0,
            captured_bucket: 1,
            price: 60_000.0,
            ..MarketSample::default()
        };
        let stale_mirror_copy = MarketSample {
            captured_ts: 101.0,
            price: 61_000.0,
            ..file_sample.clone()
        };
        lake.merge_samples_into_cache(&[file_sample]).await;
        lake.merge_mirror_samples_into_cache(&[stale_mirror_copy])
            .await;

        let state = lake.state.lock().await;
        let cached = state
            .samples_by_symbol
            .get("binance|BTC/USDT")
            .and_then(|items| items.front())
            .expect("cached file sample");
        assert_eq!(cached.price, 60_000.0);
    }

    #[tokio::test]
    async fn failed_file_append_is_never_sent_as_a_postgres_only_write() {
        let temp = tempdir().expect("temp dir");
        let blocker = temp.path().join("not-a-directory");
        fs::write(&blocker, "block parent directory creation")
            .await
            .expect("create blocking file");
        let trading_config = TradingConfig {
            market_datalake_file_path: blocker.join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        let config = Arc::new(MarketDataLakeConfig::from_trading_config(
            &trading_config,
            Some("postgres://unused/gail".to_string()),
        ));
        let (sender, mut receiver) = mpsc::channel(4);
        let lake = MarketDataLake {
            config,
            state: Arc::new(Mutex::new(MarketDataLakeState::default())),
            postgres_mirror_tx: Some(sender),
            log_state: SharedTradingState::new(100, 100),
        };
        let snapshot = MarketSnapshot {
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            price: 3_000.0,
            price_change_pct_1h: None,
            price_change_pct_24h: Some(1.0),
            volume_24h: Some(1_000.0),
            volume_change_pct: None,
            high_24h: Some(3_100.0),
            low_24h: Some(2_900.0),
            fetched_at: now_ts(),
            microstructure: Default::default(),
        };

        let summary = lake.ingest_snapshots(&[snapshot]).await;
        assert_eq!(summary.persisted, 0);
        assert!(summary.file_error.is_some());
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// Prices of one market path: a deterministic random walk of 5-minute
    /// log returns with a 0.2 % standard deviation, so the true one-hour
    /// volatility is 0.2 % x sqrt(12), about 0.69 %.
    fn five_minute_path(count: usize, end_ts: f64) -> Vec<(f64, f64)> {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut uniform = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut log_price = 0.0_f64;
        (0..count)
            .map(|index| {
                // Sum of 12 uniforms minus 6: near-normal with unit variance.
                let normal = (0..12).map(|_| uniform()).sum::<f64>() - 6.0;
                log_price += 0.002 * normal;
                (
                    end_ts - (count - 1 - index) as f64 * 300.0,
                    100.0 * log_price.exp(),
                )
            })
            .collect()
    }

    fn full_rows(symbol: &str, points: &[(f64, f64)]) -> Vec<MarketSample> {
        points
            .iter()
            .map(|&(ts, price)| v4_row(symbol, ts, price, 1.0))
            .collect()
    }

    /// The dense sampler observes advised pairs every few minutes. The
    /// volatility must report the market, not the sampling: the same path
    /// sampled every 5 minutes or every hour gives about the same figure,
    /// where consecutive-sample returns gave the 5-minute series a third.
    #[test]
    fn volatility_does_not_depend_on_how_often_a_market_is_sampled() {
        let end = 1_798_080_000.0;
        let dense = five_minute_path(20 * 24 * 12, end);
        let hourly = dense
            .iter()
            .rev()
            .step_by(12)
            .rev()
            .copied()
            .collect::<Vec<_>>();
        let dense_vol = realized_volatility_pct(&full_rows("SOL/USDT", &dense)).unwrap();
        let hourly_vol = realized_volatility_pct(&full_rows("SOL/USDT", &hourly)).unwrap();
        let true_vol = 0.2 * 12f64.sqrt();
        for vol in [dense_vol, hourly_vol] {
            assert!(
                (vol / true_vol - 1.0).abs() < 0.1,
                "hourly volatility {vol:.3} % should be near {true_vol:.3} %"
            );
        }
        assert!((dense_vol / hourly_vol - 1.0).abs() < 0.1);

        // Consecutive 5-minute returns would have reported about 0.2 %.
        let step_returns = dense
            .windows(2)
            .map(|pair| (pair[1].1 / pair[0].1).ln())
            .collect::<Vec<_>>();
        let mean = step_returns.iter().sum::<f64>() / step_returns.len() as f64;
        let step_vol = (step_returns
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / step_returns.len() as f64)
            .sqrt()
            * 100.0;
        assert!(step_vol < 0.5 * dense_vol);
    }

    /// An hourly series, as the lake held before dense sampling, keeps every
    /// sample, including the evaluation cycle's few seconds of jitter, and
    /// its volatility is what consecutive returns gave before.
    #[test]
    fn an_hourly_series_keeps_its_volatility() {
        let end = 1_798_080_000.0;
        let jittered = five_minute_path(10 * 24 * 12, end)
            .iter()
            .rev()
            .step_by(12)
            .rev()
            .enumerate()
            .map(|(index, &(ts, price))| (ts + (index % 7) as f64 * 11.0, price))
            .collect::<Vec<_>>();
        let rows = full_rows("ADA/USDT", &jittered);
        let returns = jittered
            .windows(2)
            .map(|pair| (pair[1].1 / pair[0].1).ln())
            .collect::<Vec<_>>();
        let mean = returns.iter().sum::<f64>() / returns.len() as f64;
        let before = (returns
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / returns.len() as f64)
            .sqrt()
            * 100.0;
        let after = realized_volatility_pct(&rows).unwrap();
        assert!((after / before - 1.0).abs() < 0.02, "{after} vs {before}");
    }

    /// Price-only rows and gaps: a v3 row never becomes a return point, and a
    /// three-hour gap is one return scaled to an hour, not three hourly ones.
    #[test]
    fn volatility_points_skip_price_only_rows_and_scale_gaps() {
        let end = 1_798_080_000.0;
        let mut rows = vec![
            v4_row("DOT/USDT", end - 5.0 * 3_600.0, 100.0, 1.0),
            v4_row("DOT/USDT", end - 4.0 * 3_600.0, 101.0, 1.0),
            v4_row("DOT/USDT", end - 3.0 * 3_600.0, 100.0, 1.0),
            v4_row("DOT/USDT", end, 103.0, 1.0),
        ];
        let without_v3 = realized_volatility_pct(&rows).unwrap();
        rows.insert(
            3,
            history_sample(stored_v3_row("DOT/USDT", end - 1.5 * 3_600.0, 150.0)).unwrap(),
        );
        assert_eq!(realized_volatility_pct(&rows), Some(without_v3));

        let returns = [
            (101.0_f64 / 100.0).ln(),
            (100.0_f64 / 101.0).ln(),
            (103.0_f64 / 100.0).ln() / 3f64.sqrt(),
        ];
        let mean = returns.iter().sum::<f64>() / 3.0;
        let expected = (returns
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / 3.0)
            .sqrt()
            * 100.0;
        assert!((without_v3 - expected).abs() < 1e-9);
    }

    /// Dense rows arrive out of order when the file, the mirror and the
    /// sampler fill one symbol. The cache stays ordered with one row per
    /// bucket, as the linear search kept it.
    #[tokio::test]
    async fn the_cache_stays_ordered_with_one_row_per_bucket() {
        let temp = tempdir().unwrap();
        let mut trading = TradingConfig {
            market_datalake_file_path: temp.path().join("lake.jsonl").to_string_lossy().to_string(),
            ..TradingConfig::default()
        };
        trading.normalize();
        let lake = MarketDataLake::new(&trading, None, SharedTradingState::new(10, 10)).await;
        let base = 1_798_080_000.0;
        let order = [7, 2, 9, 0, 5, 2, 8, 1, 9, 3, 6, 4, 0];
        for (step, minute) in order.iter().enumerate() {
            let row = v4_row("XRP/USDT", base + *minute as f64 * 60.0, step as f64, 1.0);
            lake.merge_samples_into_cache(std::slice::from_ref(&row))
                .await;
        }
        let state = lake.state.lock().await;
        let cached = &state.samples_by_symbol[&market_feature_key("bitget", "XRP/USDT")];
        let buckets = cached
            .iter()
            .map(|sample| sample.captured_bucket - cached[0].captured_bucket)
            .collect::<Vec<_>>();
        assert_eq!(buckets, (0..10).collect::<Vec<_>>());
        // A repeated bucket keeps the latest file row.
        let price_of = |minute: i64| {
            cached
                .iter()
                .find(|sample| sample.captured_bucket - cached[0].captured_bucket == minute)
                .map(|sample| sample.price)
        };
        assert_eq!(price_of(2), Some(5.0));
        assert_eq!(price_of(9), Some(8.0));
        assert_eq!(price_of(0), Some(12.0));
    }
}
