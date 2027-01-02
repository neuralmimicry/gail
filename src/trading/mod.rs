/// Gail Crypto Trading Bridge — main module.
///
/// Provides `TradingBridge`, a non-blocking background service that:
///  1. Fetches live market data from OctoBot
///  2. Gathers research context from Refiner
///  3. Races bounded AI providers to a round deadline/quorum (TradingAdvisor)
///  4. Applies Type-2 fuzzy logic (FuzzyEngine)
///  5. Blends signals and applies fixed-horizon outcome calibration (DecisionEngine)
///  6. Gates fee/slippage economics and immediately reprices the exact venue
///  7. Persists an idempotency lease, then executes through OctoBot
///  8. Resolves fee-adjusted markouts for future calibration
///  9. Logs activity and atomically persists state (SharedTradingState)
///
/// The bridge is entirely non-blocking and runs in its own tokio task.
/// All HTTP handlers access state through `SharedTradingState` (Arc<Mutex<>>).
pub mod advisor;
pub mod backtest;
mod backtest_worker;
pub mod bgb_float;
pub mod config;
pub mod datalake;
pub mod decision;
pub mod economics;
pub mod evidence;
pub mod fuzzy;
pub mod holdings;
pub mod maker_grid;
pub mod market_sampler;
pub mod octobot;
pub mod order_hold;
pub mod outcomes;
pub mod qualification;
pub mod quant;
pub mod quantitative;
pub mod refiner;
pub mod regime_overlay;
pub mod regime_tags;
pub mod research_block;
pub mod reversal;
mod review_worker;
pub mod risk_gate;
mod sale_size;
pub mod second_round;
pub mod setting_overrides;
pub mod slippage;
pub mod state;
pub mod stats;
pub mod venue_assets;
pub mod venue_candles;
pub mod venue_order_rules;
pub mod venue_tickers;

#[cfg(test)]
mod advised_order_tests;
#[cfg(test)]
mod one_order_tests;
#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
};

use futures::{StreamExt, stream};
use serde::Serialize;
use serde_json::json;
use sha2::Digest;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::interval;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::{adaptive_schema, orchestration::GailService};
use advisor::TradingAdvisor;
use backtest::BacktestEngine;
use config::{TradingConfig, TradingConfigOverride};
use datalake::{
    MarketDataLake, MarketDataLakeBootstrapReport, MarketHistoricalFeatures, market_feature_key,
};
use decision::{DecisionEngine, TradeDecision};
use economics::adverse_reprice_drift_bps;
use evidence::{
    AttemptResult, GateRecord, SOURCE_GATED_SHADOW, SOURCE_OVERLAY, SOURCE_OVERRIDE, SOURCE_SIGNAL,
};
use fuzzy::{FuzzyDecision, FuzzyEngine, FuzzyInputs};
use octobot::{
    MarketSnapshot, OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT, OctobotClient, OctobotExchange,
    OctobotLogEntry, OctobotPortfolio, OctobotTrade, OrderPlacementError, TradingPairStatus,
    VenueMinimumRejection,
};
use outcomes::{ExecutionPath, TradeMarkout};
use qualification::{PaperQualificationPolicy, QualificationNotice};
use quant::{QuantMode, evaluate_symbol as evaluate_quant_symbol, evaluate_universe};
use quantitative::backtest::NativeBacktestReport;
use quantitative::regime::OverlayActionKind;
use quantitative::sleeves::{evaluate_sleeves_async, market_key as sleeve_market_key};
use quantitative::telemetry::reprice_net_edge;
use refiner::RefinerClient;
use regime_tags::RegimeTags;
use risk_gate::{GateSide, GateVerdict, RiskSample};
use setting_overrides::OverrideSource;
use state::{
    ExecutedTrade, ExecutionIntentClaim, SharedTradingState, TradeAction, TradeOverride,
    TradeRecordSource, TradingState,
};
use venue_assets::{AssetExclusions, ExclusionCounts, VenueAssetClient};
use venue_candles::VenueCandleClient;
use venue_tickers::{
    VENUE_TICKER_MAX_AGE_SECONDS, VenueEnrichmentSummary, VenueTickerBook, VenueTickerClient,
    quote_volume_is_plausible,
};

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Keep bootstrap latency bounded without serialising every symbol/time-frame
/// request behind the slowest OctoBot dashboard response.
const MARKET_DATALAKE_BOOTSTRAP_MAX_PARALLEL_HISTORY_REQUESTS: usize = 8;

fn filter_fresh_market_snapshots(
    snapshots: Vec<MarketSnapshot>,
    ttl_seconds: f64,
) -> Vec<MarketSnapshot> {
    let now = now_ts();
    let ttl = ttl_seconds.max(1.0);
    let mut latest = HashMap::<String, MarketSnapshot>::new();
    for snapshot in snapshots {
        if !snapshot.price.is_finite()
            || snapshot.price <= 0.0
            || !snapshot.fetched_at.is_finite()
            || snapshot.fetched_at <= 0.0
            || snapshot.fetched_at > now + 5.0
            || now - snapshot.fetched_at > ttl
        {
            continue;
        }
        let key = format!(
            "{}|{}",
            snapshot.exchange.to_ascii_lowercase(),
            snapshot.symbol.to_ascii_uppercase()
        );
        if latest
            .get(&key)
            .is_none_or(|previous| snapshot.fetched_at > previous.fetched_at)
        {
            latest.insert(key, snapshot);
        }
    }
    latest.into_values().collect()
}

const BACKTEST_AUTOTUNE_BASELINE_RUNS: usize = 4;
const BACKTEST_AUTOTUNE_VALIDATION_RUNS: usize = 2;
const BACKTEST_AUTOTUNE_MIN_MEAN_IMPROVEMENT_PCT: f64 = 0.35;
const BACKTEST_AUTOTUNE_MAX_MEDIAN_REGRESSION_PCT: f64 = 0.25;
const BACKTEST_AUTOTUNE_COOLDOWN_SECONDS: f64 = 3_600.0;
const MAX_EXECUTIONS_PER_EVALUATION: usize = 8;

fn imported_trade_from_octobot(trade: OctobotTrade) -> Option<ExecutedTrade> {
    let ts = trade
        .timestamp
        .filter(|value| value.is_finite() && *value > 0.0)?;
    let action = match trade.side.to_ascii_lowercase().as_str() {
        "buy" => TradeAction::Buy,
        "sell" => TradeAction::Sell,
        _ => return None,
    };
    let price = trade
        .price
        .is_finite()
        .then_some(trade.price)
        .filter(|value| *value > 0.0);
    let amount_usd = if trade.cost.is_finite() && trade.cost > 0.0 {
        trade.cost
    } else {
        trade.amount * price.unwrap_or_default()
    };
    if !amount_usd.is_finite() || amount_usd <= 0.0 {
        return None;
    }
    Some(ExecutedTrade {
        ts,
        exchange: trade.exchange,
        symbol: trade.symbol,
        action,
        amount_usd,
        price,
        order_id: trade.id,
        confidence: 0.0,
        rationale: "Imported from OctoBot execution history".to_string(),
        ai_votes: serde_json::Value::Null,
        fuzzy_confidence: 0.0,
        ai_confidence: 0.0,
        source: TradeRecordSource::OctobotImported,
        regime_overlay: None,
        strategy: None,
    })
}

async fn sync_octobot_trade_history(
    state: &SharedTradingState,
    octobot: &OctobotClient,
    data_path: &PathBuf,
) -> Result<(usize, usize, usize), String> {
    let octobot_trades = octobot.get_all_trade_history().await?;
    let fetched = octobot_trades.len();
    let imported_records = octobot_trades
        .into_iter()
        .filter_map(imported_trade_from_octobot)
        .collect::<Vec<_>>();
    let (imported, total) = {
        let mut current = state.0.lock().await;
        let imported = current.import_trade_history(imported_records);
        let total = current.trade_history_len();
        current.log(
            "info",
            "history",
            "OCTOBOT_TRADE_HISTORY_SYNCED",
            json!({
                "octobot_rows": fetched,
                "imported_rows": imported,
                "unified_rows": total,
                "includes_pre_gail_octobot_history": true,
            }),
        );
        (imported, total)
    };
    if imported > 0 {
        state.persist(data_path).await;
    }
    Ok((fetched, imported, total))
}

// ---------------------------------------------------------------------------
// Handle for controlling the background task
// ---------------------------------------------------------------------------

struct TradingBridgeRuntime {
    _shutdown_tx: watch::Sender<()>,
}

pub struct TradingBridgeHandle {
    _runtime: Arc<TradingBridgeRuntime>,
}

// ---------------------------------------------------------------------------
// TradingBridge — the main entry point shared between the background loop
// and the HTTP route handlers.
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct TradingBridge {
    pub state: SharedTradingState,
    pub config: Arc<TradingConfig>,
    /// The maker-grid trial, run by its own one-minute loop.
    pub maker_grid: maker_grid::SharedMakerGrid,
    evaluation_tx: mpsc::Sender<()>,
    backtest_requests: backtest_worker::BacktestRequests,
    _runtime: Arc<TradingBridgeRuntime>,
}

impl TradingBridge {
    /// Create a new bridge and immediately start the background evaluation loop.
    /// Returns the bridge handle (for HTTP route access) and a control handle
    /// that stops the loop when dropped.
    pub async fn start(config: TradingConfig, service: GailService) -> (Self, TradingBridgeHandle) {
        let state = SharedTradingState::new(config.log_ring_size, config.trade_ring_size);

        // Restore persisted state if available.
        let data_path = PathBuf::from(&config.data_path);
        state.restore(&data_path).await;

        let (shutdown_tx, shutdown_rx) = watch::channel(());
        let (evaluation_tx, evaluation_rx) = mpsc::channel(1);
        let (backtest_requests, backtest_rx) = backtest_worker::BacktestRequests::channel();
        let runtime = Arc::new(TradingBridgeRuntime {
            _shutdown_tx: shutdown_tx,
        });
        let config = Arc::new(config);
        let grid_state = maker_grid::SharedMakerGrid::default();
        // Both loops are independent of the evaluation loop and never block it.
        let _maker_grid_task = maker_grid::spawn_loop(
            config.clone(),
            state.clone(),
            grid_state.clone(),
            shutdown_rx.clone(),
        );
        let _bgb_float_task =
            bgb_float::spawn_loop(config.clone(), state.clone(), shutdown_rx.clone());
        let bridge = Self {
            state: state.clone(),
            config: config.clone(),
            maker_grid: grid_state,
            evaluation_tx,
            backtest_requests: backtest_requests.clone(),
            _runtime: runtime.clone(),
        };
        let loop_config = config.clone();
        let loop_state = state.clone();
        let loop_service = service.clone();
        tokio::spawn(async move {
            run_evaluation_loop(
                loop_config,
                loop_state,
                loop_service,
                shutdown_rx,
                evaluation_rx,
                backtest_requests,
                backtest_rx,
            )
            .await;
        });

        (bridge, TradingBridgeHandle { _runtime: runtime })
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Request one evaluation without waiting for the periodic scheduler.
    /// Several simultaneous requests are intentionally coalesced.
    pub fn request_evaluation(&self) -> bool {
        self.evaluation_tx.try_send(()).is_ok()
    }

    /// Queue bounded native research independently of advisory, discovery and
    /// live execution. Multiple pending requests are deliberately coalesced.
    pub fn request_backtest(&self) -> bool {
        self.config.backtesting_enabled
            && self.config.uses_native_backtest()
            && self.backtest_requests.request()
    }

    pub fn backtest_is_queued(&self) -> bool {
        self.backtest_requests.is_queued()
    }
}

// ---------------------------------------------------------------------------
// Background evaluation loop
// ---------------------------------------------------------------------------

async fn run_evaluation_loop(
    config: Arc<TradingConfig>,
    state: SharedTradingState,
    service: GailService,
    mut shutdown: watch::Receiver<()>,
    mut evaluation_rx: mpsc::Receiver<()>,
    backtest_requests: backtest_worker::BacktestRequests,
    backtest_rx: mpsc::Receiver<()>,
) {
    let mut restored_api_schema = {
        let state = state.0.lock().await;
        state.api_schema.clone()
    };
    let global_octobot_schema = adaptive_schema::api_snapshot("octobot").await;
    if adaptive_schema_has_observations(&global_octobot_schema) {
        restored_api_schema.merge(global_octobot_schema);
    }
    {
        let mut state = state.0.lock().await;
        state.api_schema = restored_api_schema.clone();
    }
    let venue_tickers = VenueTickerClient::new(
        config.venue_tickers_enabled,
        &config.venue_ticker_endpoints,
        config.venue_ticker_refresh_seconds,
        config.venue_ticker_timeout_seconds,
        config.venue_max_quote_volume_btc_multiple,
    );
    let octobot = OctobotClient::new_with_schema(
        &config.octobot_base_url,
        config.octobot_password.as_deref(),
        config.octobot_timeout_seconds,
        restored_api_schema,
    )
    .with_venue_order_rules(venue_order_rules::VenueOrderRules::from_config(&config))
    .with_market_screen(&config.excluded_markets, Some(venue_tickers.clone()));
    let restored_exchange_circuit = {
        let current = state.0.lock().await;
        current.exchange_circuit.clone()
    };
    octobot
        .restore_exchange_circuit(restored_exchange_circuit)
        .await;
    let venue_assets = VenueAssetClient::new(
        &config.venue_asset_metadata_endpoints,
        config.venue_ticker_timeout_seconds,
    );
    // Install fail-closed buy exclusions before anything can execute, without
    // waiting on the network: every venue that publishes listing metadata is
    // closed to buys until the first evaluation or review has read it.
    state.0.lock().await.asset_exclusions = Some(Arc::new(
        venue_assets.unloaded_exclusions(&config.excluded_base_assets),
    ));
    // Public daily candles for the regime overlay, from the same venue API
    // endpoints. Disabled (no endpoints, no requests) unless the overlay is on.
    let venue_candles = VenueCandleClient::new(
        config.quantitative.regime_overlay.enabled,
        &config.venue_ticker_endpoints,
        config.venue_ticker_timeout_seconds,
    );
    let refiner = RefinerClient::new(
        &config.refiner_base_url,
        config.refiner_api_token.as_deref(),
        config.refiner_timeout_seconds,
    );
    let fuzzy_engine = FuzzyEngine::new();
    let postgres_dsn = service.config().storage.postgres_dsn.clone();
    let advisor_prompts = advisor::AdvisorPromptSettings::from_config(&config);
    advisor_prompts.log_configuration(&service.config().providers);
    let advised_markets = market_sampler::AdvisedMarkets::default();
    advised_markets.seed(state.0.lock().await.advised_markets.clone());
    let advisor = TradingAdvisor::new(
        service,
        config.advisor_timeout_seconds,
        config.advisor_round_timeout_seconds,
        config.advisor_early_quorum,
        config.advisory_candidate_limit,
    )
    .with_min_buy_usd(config.micro_trade_min_usd)
    .with_prompt_settings(advisor_prompts)
    .with_advised_markets(advised_markets.clone());
    let decision_engine = DecisionEngine::new(config.fuzzy_weight);
    let data_path = PathBuf::from(&config.data_path);
    let market_data_lake = if config.market_datalake_enabled {
        Some(MarketDataLake::new(&config, postgres_dsn, state.clone()).await)
    } else {
        None
    };
    let mut last_trade_history_sync_ts = 0.0;
    let mut pending_datalake_bootstrap_reason = if config.market_datalake_bootstrap_enabled {
        if let Some(lake) = market_data_lake.as_ref() {
            lake.bootstrap_required_reason().await
        } else {
            None
        }
    } else {
        None
    };
    let mut last_datalake_bootstrap_attempt_ts: f64 = 0.0;
    let mut datalake_bootstrap_task: Option<JoinHandle<(String, bool)>> = None;
    let mut primary_advisory_task: Option<JoinHandle<()>> = None;

    // Initialise or restore the persistent shadow-to-quant controller before
    // any advisory request can be made. The explicit markers are intentionally
    // stable so operators and log automation can identify the active mode.
    if config.quant_shadow_enabled {
        let (marker, mode, parameter_id, pending, resolved) = {
            let mut current = state.0.lock().await;
            let newly_initialized = current.quant_migration.initialize(now_ts());
            let marker = match (&current.quant_migration.mode, newly_initialized) {
                (QuantMode::Primary, _) => "QUANT_PRIMARY_RESTORED",
                (QuantMode::Shadow, true) => "QUANT_SHADOW_INITIATED",
                (QuantMode::Shadow, false) => "QUANT_SHADOW_RESTORED",
            };
            let context = json!({
                "mode": current.quant_migration.mode.as_str(),
                "active_parameter_id": current.quant_migration.active_parameter_id,
                "pending_evaluations": current.quant_migration.pending.len(),
                "resolved_evaluations": current.quant_migration.resolved.len(),
                "migration_min_samples": config.quant_migration_min_samples,
                "migration_min_actionable_samples": config.quant_migration_min_actionable_samples,
                "migration_min_outperformance_bps": config.quant_migration_min_outperformance_bps,
                "migration_required_streak": config.quant_migration_required_streak,
            });
            current.log("info", "quant_migration", marker, context);
            (
                marker,
                current.quant_migration.mode.as_str(),
                current.quant_migration.active_parameter_id.clone(),
                current.quant_migration.pending.len(),
                current.quant_migration.resolved.len(),
            )
        };
        info!(mode, parameter_id, pending, resolved, "{marker}");
        state.persist(&data_path).await;
    }

    // Start research before login/advisory work. It shares the lake and durable
    // state, but never the live-evaluation queue or slow provider future.
    if config.backtesting_enabled {
        let worker_config = config.clone();
        let worker_state = state.clone();
        let worker_lake = market_data_lake.clone();
        tokio::spawn(backtest_worker::run(
            state.clone(),
            data_path.clone(),
            backtest_requests,
            backtest_rx,
            Duration::from_secs(config.backtest_interval_seconds.max(1)),
            shutdown.clone(),
            move || {
                backtest_worker::run_configured_backtest(
                    worker_config.clone(),
                    worker_state.clone(),
                    worker_lake.clone(),
                )
            },
        ));
    }

    // Initial OctoBot login.
    if let Err(err) = octobot.login().await {
        warn!("trading: OctoBot login failed at startup: {}", err);
        state
            .log_warn("startup", format!("OctoBot login failed: {err}"))
            .await;
    } else {
        state
            .log(
                "info",
                "startup",
                "Trading bridge started with cost-aware single-authority execution",
                json!({
                    "execution_authority": config.execution_authority,
                    "strict_exchange_selection": config.strict_exchange_selection,
                    "advisor_round_timeout_seconds": config.advisor_round_timeout_seconds,
                    "advisor_early_quorum": config.advisor_early_quorum,
                    "market_snapshot_ttl_seconds": config.market_snapshot_ttl_seconds,
                    "advisory_ttl_seconds": config.advisory_ttl_seconds,
                    "round_trip_cost_bps": 2.0 * (bgb_float::effective_fee_bps(&config) + config.estimated_slippage_bps),
                    "minimum_net_edge_bps": config.minimum_net_edge_bps,
                    "markout_horizon_seconds": config.markout_horizon_seconds,
                }),
            )
            .await;
        match sync_octobot_trade_history(&state, &octobot, &data_path).await {
            Ok((fetched, imported, total)) => {
                info!(
                    fetched,
                    imported, total, "trading: imported complete OctoBot trade history"
                );
            }
            Err(err) => {
                warn!("trading: OctoBot trade-history import failed at startup: {err}");
            }
        }
        last_trade_history_sync_ts = now_ts();
    }

    if let Some(reason) = pending_datalake_bootstrap_reason.take()
        && let Some(lake) = market_data_lake.as_ref()
    {
        datalake_bootstrap_task = Some(spawn_market_datalake_bootstrap(
            config.clone(),
            state.clone(),
            octobot.clone(),
            lake.clone(),
            reason,
        ));
        last_datalake_bootstrap_attempt_ts = now_ts();
    }

    let eval_interval = Duration::from_secs(config.evaluation_interval_seconds);
    let mut tick = interval(eval_interval);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Keep the OctoBot history catalog on a wall-clock schedule independent
    // of the advisory/evaluation loop.  A slow provider round must not defer
    // the refresh indefinitely: native replay reads Gail's datalake, while
    // the catalog drives compatibility replay selection and stale-history
    // collection requests.
    let _backtest_catalog_refresh_task = if config.backtesting_enabled {
        let refresh_config = config.clone();
        let refresh_engine = BacktestEngine::new(
            OctobotClient::new(
                &config.octobot_base_url,
                config.octobot_password.as_deref(),
                config.octobot_timeout_seconds,
            ),
            config.backtest_profitability_threshold,
        );
        let mut refresh_shutdown = shutdown.clone();
        Some(tokio::spawn(async move {
            let mut refresh_tick = interval(Duration::from_secs(
                refresh_config.backtest_data_catalog_refresh_seconds,
            ));
            loop {
                tokio::select! {
                    biased;
                    _ = refresh_shutdown.changed() => break,
                    _ = refresh_tick.tick() => {},
                }
                let refresh = refresh_engine.refresh_data_catalog(&refresh_config);
                let result = tokio::select! {
                    biased;
                    _ = refresh_shutdown.changed() => break,
                    result = refresh => result,
                };
                match result {
                    Ok(file_count) => {
                        info!(
                            file_count,
                            refresh_seconds = refresh_config.backtest_data_catalog_refresh_seconds,
                            "trading: scheduled backtest data catalog refreshed"
                        );
                    }
                    Err(error) => {
                        warn!(
                            error = %error,
                            refresh_seconds = refresh_config.backtest_data_catalog_refresh_seconds,
                            "trading: scheduled backtest data catalog refresh failed"
                        );
                    }
                }
            }
        }))
    } else {
        None
    };
    // Signals are refreshed off the evaluation loop, so candle downloads never
    // delay an evaluation; plans read the stored signals.
    let _regime_overlay_refresh_task = regime_overlay::spawn_refresh_loop(
        config.clone(),
        state.clone(),
        venue_candles.clone(),
        data_path.clone(),
        shutdown.clone(),
    );
    // Dense snapshots of the advised markets, off the evaluation loop, so a
    // slow advisory round never widens their gaps.
    let _market_sampler_task = market_sampler::spawn_sampler_loop(
        config.clone(),
        state.clone(),
        octobot.clone(),
        venue_tickers.clone(),
        market_data_lake.clone(),
        advised_markets,
        shutdown.clone(),
    );
    let services = LoopServices {
        octobot,
        venue_tickers,
        venue_assets,
        venue_candles,
        refiner,
        fuzzy_engine: Arc::new(fuzzy_engine),
        advisor,
        decision_engine: Arc::new(decision_engine),
        market_data_lake,
    };
    let octobot = &services.octobot;
    let market_data_lake = services.market_data_lake.as_ref();
    let mut maintenance_review = review_worker::ReadOnlyReview::new();
    let mut review_schedule = ReviewSchedule::default();
    // At most one candidate waits for the second answer of the advisors. It
    // waits beside the loop, which goes on with the orders of the trend rule.
    let mut second_rounds = second_round::SecondRounds::new();
    info!(
        interval_seconds = config.evaluation_interval_seconds,
        backtesting_enabled = config.backtesting_enabled,
        "trading: evaluation loop started"
    );

    loop {
        let wake = tokio::select! {
            biased;
            _ = shutdown.changed() => {
                if let Some(task) = primary_advisory_task.take() {
                    task.abort();
                }
                state.log_info("shutdown", "Trading bridge evaluation loop stopped").await;
                state.persist(&data_path).await;
                break;
            }
            finished = second_rounds.wait_ready() => LoopWake::SecondRound(Box::new(finished)),
            result = maintenance_review.wait_ready() => LoopWake::Review(result),
            Some(()) = evaluation_rx.recv() => LoopWake::Evaluation,
            _ = tick.tick() => LoopWake::Evaluation,
        };
        match wake {
            LoopWake::SecondRound(finished) => {
                second_round::complete(*finished, &config, &state, services.borrowed()).await;
                state.persist(&data_path).await;
                // A review that is due may have waited for this round.
                if !state.0.lock().await.paused {
                    start_due_review(
                        &mut review_schedule,
                        &mut maintenance_review,
                        second_rounds.is_pending(),
                        &config,
                        &state,
                        &services,
                    )
                    .await;
                }
            }
            LoopWake::Review(result) => {
                let candidates =
                    complete_maintenance_review(result, &config, &state, services.borrowed()).await;
                for candidate in candidates {
                    second_rounds
                        .offer(candidate, &config, &state, &services)
                        .await;
                }
                state.persist(&data_path).await;
            }
            LoopWake::Evaluation => {
                if now_ts() - last_trade_history_sync_ts
                    >= config.trade_history_sync_interval_seconds as f64
                {
                    match sync_octobot_trade_history(&state, octobot, &data_path).await {
                        Ok((fetched, imported, total)) => {
                            info!(
                                fetched,
                                imported,
                                total,
                                "trading: refreshed complete OctoBot trade history"
                            );
                        }
                        Err(err) => {
                            warn!("trading: OctoBot trade-history refresh failed: {err}");
                        }
                    }
                    last_trade_history_sync_ts = now_ts();
                }
                if datalake_bootstrap_task
                    .as_ref()
                    .is_some_and(JoinHandle::is_finished)
                {
                    let task = datalake_bootstrap_task
                        .take()
                        .expect("finished bootstrap task must be present");
                    match task.await {
                        Ok((reason, true)) => {
                            info!(reason = %reason, "trading: market datalake bootstrap completed");
                        }
                        Ok((reason, false)) => {
                            pending_datalake_bootstrap_reason = Some(reason);
                        }
                        Err(error) => {
                            warn!(error = %error, "trading: market datalake bootstrap task failed");
                            pending_datalake_bootstrap_reason =
                                Some("bootstrap task failed and requires retry".to_string());
                        }
                    }
                }
                if datalake_bootstrap_task.is_none()
                    && let Some(reason) = pending_datalake_bootstrap_reason.clone()
                    && let Some(lake) = market_data_lake
                    && now_ts() - last_datalake_bootstrap_attempt_ts
                        >= config.market_datalake_bootstrap_retry_seconds as f64
                {
                    datalake_bootstrap_task = Some(spawn_market_datalake_bootstrap(
                        config.clone(),
                        state.clone(),
                        octobot.clone(),
                        lake.clone(),
                        reason,
                    ));
                    last_datalake_bootstrap_attempt_ts = now_ts();
                    pending_datalake_bootstrap_reason = None;
                }
                let paused = {
                    let s = state.0.lock().await;
                    s.paused
                };
                if paused {
                    debug!("trading: evaluation skipped — bridge is paused");
                    continue;
                }
                {
                    second_rounds.lapse(&state).await;
                    let candidate = run_single_evaluation(
                        &config,
                        &state,
                        EvaluationServices {
                            services: services.borrowed(),
                            data_path: &data_path,
                            primary_advisory_task: &mut primary_advisory_task,
                        },
                    )
                    .await;
                    if let Some(candidate) = candidate {
                        second_rounds
                            .offer(candidate, &config, &state, &services)
                            .await;
                    }
                    {
                        let mut current = state.0.lock().await;
                        current.exchange_circuit = octobot.exchange_circuit_snapshot().await;
                    }
                    // The evaluation snapshot is durable before slower maintenance
                    // cycles begin. Individual filled orders also persist eagerly.
                    state.persist(&data_path).await;
                    evidence::refresh_if_due(&config, &state, &data_path).await;

                    // Provider-heavy maintenance returns plans to this single
                    // execution owner. It cannot queue unbounded work or race the
                    // primary evaluator's order submissions and position limits.
                    start_due_review(
                        &mut review_schedule,
                        &mut maintenance_review,
                        second_rounds.is_pending(),
                        &config,
                        &state,
                        &services,
                    )
                    .await;
                }
                state.persist(&data_path).await;
            }
        }
    }
}

/// What the evaluation loop does next.
enum LoopWake {
    Evaluation,
    SecondRound(Box<second_round::Finished>),
    Review(Result<MaintenanceReviewResult, tokio::task::JoinError>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaintenanceKind {
    Discovery,
    /// `signal_review: false` stages regime-overlay orders only, without the
    /// advisory scoring of held symbols.
    Pruning {
        signal_review: bool,
    },
}

const SIGNAL_REVIEW: MaintenanceKind = MaintenanceKind::Pruning {
    signal_review: true,
};
const OVERLAY_REVIEW: MaintenanceKind = MaintenanceKind::Pruning {
    signal_review: false,
};

/// When each kind of review last started.
#[derive(Debug, Default)]
struct ReviewSchedule {
    last_discovery_ts: f64,
    last_pruning_ts: f64,
    last_overlay_review_ts: f64,
    last_review_was_overlay_only: bool,
}

impl ReviewSchedule {
    /// The review to start at `now`. `advisors_busy`: a second round runs, and
    /// a review that asks the advisors waits for it. `overlay_pending`: the
    /// trend rule has an order to place, which needs no advisor.
    fn next(
        &self,
        config: &TradingConfig,
        now: f64,
        advisors_busy: bool,
        overlay_pending: bool,
    ) -> Option<MaintenanceKind> {
        let discovery_due = !advisors_busy
            && config.token_discovery_enabled
            && now - self.last_discovery_ts >= config.token_discovery_interval_seconds as f64;
        let pruning_due = !advisors_busy
            && config.portfolio_pruning_enabled
            && now - self.last_pruning_ts >= config.portfolio_pruning_interval_seconds as f64;
        // Oldest due review wins, so neither kind monopolises the
        // single worker when both intervals have elapsed.
        let kind = match (discovery_due, pruning_due) {
            (true, true) if self.last_pruning_ts < self.last_discovery_ts => Some(SIGNAL_REVIEW),
            (true, _) => Some(MaintenanceKind::Discovery),
            (_, true) => Some(SIGNAL_REVIEW),
            _ => None,
        };
        // A staged regime-overlay order needs no advisory round, so
        // it runs alone and finishes in seconds. It alternates with
        // a due signal review, so neither can starve the other.
        let overlay_due = overlay_pending
            && now - self.last_overlay_review_ts >= REGIME_OVERLAY_MIN_REVIEW_SPACING_SECONDS;
        if overlay_due && (kind.is_none() || !self.last_review_was_overlay_only) {
            Some(OVERLAY_REVIEW)
        } else {
            kind
        }
    }

    fn started(&mut self, kind: MaintenanceKind, now: f64) {
        match kind {
            MaintenanceKind::Discovery => self.last_discovery_ts = now,
            SIGNAL_REVIEW => self.last_pruning_ts = now,
            OVERLAY_REVIEW => self.last_overlay_review_ts = now,
        }
        self.last_review_was_overlay_only = kind == OVERLAY_REVIEW;
    }
}

/// Start the review that is due, unless one runs already.
///
/// Provider-heavy maintenance returns plans to the single execution owner. It
/// cannot queue unbounded work or race the primary evaluator's order
/// submissions and position limits.
async fn start_due_review(
    schedule: &mut ReviewSchedule,
    worker: &mut review_worker::ReadOnlyReview<MaintenanceReviewResult>,
    advisors_busy: bool,
    config: &Arc<TradingConfig>,
    state: &SharedTradingState,
    services: &LoopServices,
) {
    if worker.is_pending() {
        return;
    }
    let now = now_ts();
    let overlay_pending = regime_overlay::actions_pending(config, state).await;
    let Some(kind) = schedule.next(config, now, advisors_busy, overlay_pending) else {
        return;
    };
    state
        .log_info(
            "maintenance",
            format!("Starting independent read-only {kind:?} review"),
        )
        .await;
    schedule.started(kind, now);
    let config = config.clone();
    let state = state.clone();
    let services = services.clone();
    worker.start(async move {
        let model_fingerprint = services.advisor.qualification_fingerprint();
        let services = services.borrowed();
        let decisions = match kind {
            MaintenanceKind::Discovery => {
                plan_non_portfolio_discovery_cycle(&config, &state, services)
                    .await
                    .into_iter()
                    .collect()
            }
            MaintenanceKind::Pruning { signal_review } => {
                plan_portfolio_pruning_cycle(&config, &state, services, signal_review).await
            }
        };
        MaintenanceReviewResult {
            kind,
            decisions,
            model_fingerprint,
        }
    });
}

/// Least time between two overlay-only reviews. Staged overlay orders are at
/// most one per asset per review, so a large exit completes over a few
/// evaluation ticks rather than in one burst.
const REGIME_OVERLAY_MIN_REVIEW_SPACING_SECONDS: f64 = 60.0;

struct MaintenanceReviewResult {
    kind: MaintenanceKind,
    decisions: Vec<TradeDecision>,
    model_fingerprint: Option<String>,
}

/// A completed read-only plan wakes the existing execution owner immediately.
///
/// Trend overlay orders need no advice and go to execution as planned. A coin
/// chosen by its advisory score is only a candidate, returned for its second
/// round (`second_round`).
async fn complete_maintenance_review(
    result: Result<MaintenanceReviewResult, tokio::task::JoinError>,
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
) -> Vec<second_round::Candidate> {
    let MaintenanceServices {
        octobot, advisor, ..
    } = services;
    let mut candidates = Vec::new();
    match result {
        Ok(MaintenanceReviewResult {
            kind,
            decisions,
            model_fingerprint,
        }) => {
            state.log_info("maintenance", format!(
                "Completed independent {kind:?} review; returning plan for serial execution checks"
            )).await;
            let stopped = || async {
                let current = state.0.lock().await;
                plan_stopped(
                    &current,
                    model_fingerprint.as_deref(),
                    advisor.qualification_fingerprint().as_deref(),
                )
            };
            for decision in decisions.iter().take(MAX_EXECUTIONS_PER_EVALUATION) {
                // Asked before each choice: a stop can also arrive mid-batch.
                if let Some(reason) = stopped().await {
                    state
                        .log_warn("maintenance", format!("Stopped {kind:?} plan: {reason}"))
                        .await;
                    break;
                }
                if decision.regime_overlay.is_some() {
                    regime_overlay::execute(
                        octobot,
                        decision,
                        state,
                        config,
                        model_fingerprint.as_deref(),
                    )
                    .await;
                    continue;
                }
                let candidate =
                    second_round::Candidate::chosen_by_review(kind, decision, &model_fingerprint);
                if let Some(candidate) = candidate {
                    second_round::note_advised(state, &candidate).await;
                    candidates.push(candidate);
                }
            }
        }
        Err(error) => {
            state
                .log_warn(
                    "maintenance",
                    format!("Read-only maintenance review failed: {error}"),
                )
                .await;
        }
    }
    candidates
}

/// Why a review's plan may no longer lead to orders. A pending override belongs
/// to the evaluation loop, and the paper evidence belongs to one model.
fn plan_stopped(
    state: &TradingState,
    planned_with: Option<&str>,
    running: Option<&str>,
) -> Option<&'static str> {
    if state.paused {
        Some("trading was paused")
    } else if state.pending_override.is_some() {
        Some("an operator override is pending")
    } else if planned_with != running {
        Some("the trading model changed")
    } else {
        None
    }
}

fn spawn_market_datalake_bootstrap(
    config: Arc<TradingConfig>,
    state: SharedTradingState,
    octobot: OctobotClient,
    market_data_lake: MarketDataLake,
    reason: String,
) -> JoinHandle<(String, bool)> {
    tokio::spawn(async move {
        let result = tokio::time::timeout(
            Duration::from_secs(300),
            run_market_datalake_bootstrap(&config, &state, &octobot, &market_data_lake, &reason),
        )
        .await;
        let ok = match result {
            Ok(ok) => ok,
            Err(_) => {
                market_data_lake
                    .mark_bootstrap_failed(&reason, "bootstrap exceeded 300 second deadline")
                    .await;
                state
                    .log_warn(
                        "market_datalake",
                        "Bootstrap exceeded 300 second deadline; trading continues and it will retry later",
                    )
                    .await;
                false
            }
        };
        (reason, ok)
    })
}

fn native_backtest_summary(
    report: &NativeBacktestReport,
    config: &quantitative::backtest::NativeBacktestConfig,
) -> backtest::BacktestSummary {
    let assessment = if report.walk_forward_folds.is_empty() {
        backtest::ApproachAssessment::Incomplete
    } else if report.promotion_qualified {
        backtest::ApproachAssessment::Viable
    } else {
        backtest::ApproachAssessment::Unprofitable
    };
    let profitability_pct = (config.initial_equity_usd > 0.0).then_some(
        report.out_of_sample_statistics.cumulative_pnl_usd / config.initial_equity_usd * 100.0,
    );
    backtest::BacktestSummary {
        run_at: now_ts(),
        assessment,
        profitability_pct,
        market_avg_pct: None,
        beats_market: None,
        total_trades: report.out_of_sample_statistics.samples,
        errors_count: 0,
        symbols: Vec::new(),
        notes: format!(
            "Gail-native walk-forward replay; selected={:?}; pbo={:.3}; qualified={}; reasons={}",
            report.selected_parameter_id,
            report.probability_backtest_overfit,
            report.promotion_qualified,
            report.rejection_reasons.join(" | ")
        ),
        run_id: None,
    }
}

// ---------------------------------------------------------------------------
// Single evaluation cycle
// ---------------------------------------------------------------------------

struct EvaluationServices<'a> {
    services: MaintenanceServices<'a>,
    data_path: &'a PathBuf,
    primary_advisory_task: &'a mut Option<JoinHandle<()>>,
}

/// One evaluation. What the advisors want to trade is returned as a candidate
/// for the second round; orders that need no advice are placed here.
async fn run_single_evaluation(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: EvaluationServices<'_>,
) -> Option<second_round::Candidate> {
    let EvaluationServices {
        services:
            MaintenanceServices {
                octobot,
                venue_tickers,
                venue_assets,
                venue_candles,
                refiner,
                fuzzy_engine,
                advisor,
                decision_engine,
                market_data_lake,
            },
        data_path,
        primary_advisory_task,
    } = services;
    let eval_start = now_ts();
    debug!("trading: starting evaluation cycle");
    state.log_info("eval", "Starting evaluation cycle").await;
    order_hold::read_holdings_again(octobot, state, config).await;

    // --- 1. Fetch market data from OctoBot ---
    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;

    let evaluation_snapshot_limit = OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT;
    let fetched_market_snapshots = octobot
        .get_all_market_snapshots(
            &target_exchanges,
            &target_currencies,
            evaluation_snapshot_limit,
        )
        .await;
    let fresh_market_snapshots = filter_fresh_market_snapshots(
        fetched_market_snapshots.clone(),
        config.market_snapshot_ttl_seconds,
    );
    let fresh_count = fresh_market_snapshots.len();
    let mut market_snapshots = fresh_market_snapshots;
    let price_gaps = report_price_gaps(state, octobot, "Evaluation", eval_start).await;
    // Every price comes with its venue's 24h statistics. This counts them, and
    // the rows whose venue states some of them only in part.
    let venue_statistics = enrich_with_venue_statistics(venue_tickers, &mut market_snapshots).await;
    if fresh_count != fetched_market_snapshots.len() {
        state
            .log_warn(
                "market_data",
                format!(
                    "Discarded {} stale, future, invalid, or out-of-order market snapshots",
                    fetched_market_snapshots.len().saturating_sub(fresh_count)
                ),
            )
            .await;
    }
    if market_snapshots.is_empty() {
        state
            .log_error(
                "market_data",
                "No fresh market data available; skipping advisory and execution cycle",
            )
            .await;
        return None;
    }
    resolve_trade_markouts(state, &market_snapshots, config).await;
    let historical_features = if let Some(lake) = market_data_lake {
        let ingest_summary = lake.ingest_snapshots(&market_snapshots).await;
        if ingest_summary.file_error.is_some() || ingest_summary.postgres_error.is_some() {
            state
                .log(
                    "warn",
                    "market_datalake",
                    "Incremental market snapshot persistence encountered an error",
                    json!({
                        "received": ingest_summary.received,
                        "persisted": ingest_summary.persisted,
                        "deduplicated": ingest_summary.deduplicated,
                        "file_error": ingest_summary.file_error,
                        "postgres_error": ingest_summary.postgres_error,
                    }),
                )
                .await;
        }
        lake.features_for_snapshots(&market_snapshots).await
    } else {
        HashMap::new()
    };
    resolve_quant_evaluations(state, &market_snapshots, config, data_path).await;
    resolve_quant_edge_calibration(state, &market_snapshots, config).await;
    // Past samples and markouts above still resolve against every market.
    // From here on the cycle chooses what to buy, so markets Gail must never
    // buy (tokenized stocks and ETFs, leveraged tokens, denylisted assets,
    // venues whose listing metadata has not loaded) leave the universe before
    // the regime, quant, sleeve, advisory and target-selection steps. A held
    // excluded asset is still reviewed and sold by portfolio pruning.
    let asset_exclusions = refresh_asset_exclusions(config, state, venue_assets).await;
    let excluded_markets = exclude_unbuyable_markets(&mut market_snapshots, &asset_exclusions);
    if excluded_markets.total() > 0 {
        debug!(
            ?excluded_markets,
            "trading: excluded markets Gail must not buy from the evaluation universe"
        );
    }
    if market_snapshots.is_empty() {
        state
            .log(
                "warn",
                "market_data",
                "No buyable markets after asset exclusions; skipping advisory and execution cycle",
                json!({
                    "excluded_markets": excluded_markets,
                    "asset_exclusions": asset_exclusions.summary(),
                }),
            )
            .await;
        return None;
    }
    let quant_primary = quant_leads(config, state).await;
    if !quant_primary && let Some(task) = primary_advisory_task.take() {
        task.abort();
    }
    let market_regime = compute_market_regime_contagion(&market_snapshots);
    {
        let now = now_ts();
        let mut current = state.0.lock().await;
        let regime_tags = current.evidence.regime_tags.clone();
        current.reversal.observe(
            &market_snapshots,
            &historical_features,
            &regime_tags,
            assumed_round_trip_cost_bps(config),
            markout_tolerance_seconds(config),
            now,
            &config.reversal,
        );
    }

    // --- 2. Build research query ---
    // Keep pre-consensus market ranking for research context only.
    let research_snapshot = select_best_market_candidate_with_evidence(
        &market_snapshots,
        &historical_features,
        |_| true,
        0.0,
    );
    let research_query = build_research_query(config, research_snapshot.as_ref());

    // Run remaining service calls in parallel so one slow dependency
    // does not serialize the whole evaluation cycle.
    let research_future = async {
        if quant_primary {
            refiner::ResearchContext::empty(research_query.clone())
        } else {
            refiner
                .research_with_site_hints_best_effort(
                    &config.research_index_name,
                    &research_query,
                    &config.research_site_hints,
                    config.research_top_k,
                    config.research_max_parallel_queries,
                )
                .await
        }
    };
    let (portfolio, open_orders_result, exchange_info_result, log_feedback_result, research) = tokio::join!(
        holdings::read_for_evaluation(octobot, state, config),
        octobot.get_open_orders(),
        octobot.get_exchange_info(),
        octobot.get_recent_logs(25),
        research_future,
    );

    let regime_tags = {
        let now = now_ts();
        let mut current = state.0.lock().await;
        let mut tags = current.evidence.regime_tags.refreshed(
            &historical_features,
            &current.regime_overlay,
            now,
        );
        // Only the text Refiner itself puts first: any other text could
        // carry the same words with a value of its own.
        tags.observe_research(research.pinned_text(), now);
        current.evidence.regime_tags = tags.clone();
        tags
    };
    advisor.set_regime_tags(&regime_tags);

    // Open orders.
    match open_orders_result {
        Ok(orders) => {
            let mut s = state.0.lock().await;
            s.open_positions = orders;
        }
        Err(err) => {
            warn!("trading: open orders fetch failed: {}", err);
        }
    }

    // Exchange info for the dashboard.
    match exchange_info_result {
        Ok(exchanges) => {
            let mut s = state.0.lock().await;
            s.available_exchanges = exchanges;
        }
        Err(err) => {
            debug!("trading: exchange info fetch failed: {}", err);
        }
    }

    let logs = match log_feedback_result {
        Ok(logs) => logs,
        Err(err) => {
            debug!("trading: OctoBot log feedback fetch failed: {}", err);
            Vec::new()
        }
    };
    process_octobot_feedback(config, state, octobot, logs).await;

    // --- 3. Select the primary advisory implementation. ---
    // Shadow mode preserves existing LLM execution semantics. Once the
    // persisted guard promotes quant, the synchronous network call disappears
    // from the critical path and the same downstream risk/execution controls
    // consume a deterministic consensus-compatible signal.
    let regime_label = quantitative_regime_label(&market_regime);
    let mut quant_signal = {
        let current = state.0.lock().await;
        let portfolio_config = if config.quantitative.enabled {
            config.quantitative.portfolio.clone()
        } else {
            let mut disabled = config.quantitative.portfolio.clone();
            disabled.enabled = false;
            disabled
        };
        let mut signal = evaluate_universe(
            &current.quant_migration,
            &market_snapshots,
            &historical_features,
            &portfolio,
            &portfolio_config,
            &asset_exclusions,
        );
        signal.holdings = portfolio.gaps.mark();
        let entry_side = if signal.signal < 0.0 { "sell" } else { "buy" };
        let round_trip_cost_bps = market_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.exchange.eq_ignore_ascii_case(&signal.exchange)
                    && snapshot.symbol.eq_ignore_ascii_case(&signal.symbol)
            })
            .map(|snapshot| {
                current
                    .execution_telemetry
                    .estimate_round_trip(
                        snapshot,
                        entry_side,
                        config.micro_trade_max_usd,
                        bgb_float::effective_fee_bps(config),
                        config.estimated_slippage_bps,
                        &config.quantitative.execution_telemetry,
                    )
                    .round_trip_cost_bps
            })
            .unwrap_or_else(|| {
                2.0 * (bgb_float::effective_fee_bps(config) + config.estimated_slippage_bps)
            });
        current.quant_edge_calibration.gate_signal(
            &mut signal,
            regime_label,
            round_trip_cost_bps,
            &config.quantitative.calibration,
        );
        signal
    };
    // Record the undampened policy intent. The LLM overlay is a live risk
    // control and must not censor the observations needed to calibrate the
    // underlying quantitative forecast.
    record_quant_edge_observations(
        state,
        &quant_signal,
        &market_snapshots,
        regime_label,
        config,
    )
    .await;
    let (alpha_sleeves_state, sleeve_costs) = {
        let current = state.0.lock().await;
        let costs = market_snapshots
            .iter()
            .map(|snapshot| {
                let buy = current.execution_telemetry.estimate_round_trip(
                    snapshot,
                    "buy",
                    config.micro_trade_max_usd,
                    bgb_float::effective_fee_bps(config),
                    config.estimated_slippage_bps,
                    &config.quantitative.execution_telemetry,
                );
                let sell = current.execution_telemetry.estimate_round_trip(
                    snapshot,
                    "sell",
                    config.micro_trade_max_usd,
                    bgb_float::effective_fee_bps(config),
                    config.estimated_slippage_bps,
                    &config.quantitative.execution_telemetry,
                );
                (
                    sleeve_market_key(&snapshot.exchange, &snapshot.symbol),
                    buy.round_trip_cost_bps.max(sell.round_trip_cost_bps),
                )
            })
            .collect::<HashMap<_, _>>();
        (current.alpha_sleeves.clone(), costs)
    };
    let alpha_sleeves_config = if config.quantitative.enabled {
        config.quantitative.alpha_sleeves.clone()
    } else {
        let mut disabled = config.quantitative.alpha_sleeves.clone();
        disabled.enabled = false;
        disabled
    };
    let sleeve_future = evaluate_sleeves_async(
        alpha_sleeves_state,
        market_snapshots.clone(),
        sleeve_costs,
        alpha_sleeves_config,
        now_ts(),
    );
    if quant_primary {
        // The latest bounded-TTL overlay can veto this cycle. Refresh it for
        // future cycles without waiting for a potentially long provider round.
        if primary_advisory_task
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
            && let Some(task) = primary_advisory_task.take()
        {
            let _ = task.await;
        }
        if primary_advisory_task.is_none() {
            let advisor = advisor.clone();
            let state = state.clone();
            let snapshots = market_snapshots.clone();
            let features = historical_features.clone();
            let research = research.clone();
            let portfolio = portfolio.clone();
            let overlay_config = config.quantitative.llm_risk_overlay.clone();
            let max_advisors = config.max_parallel_advisors;
            let data_path = data_path.clone();
            *primary_advisory_task = Some(tokio::spawn(async move {
                let consensus = advisor
                    .consult_all(&snapshots, &features, &research, &portfolio, max_advisors)
                    .await;
                if consensus.responders == 0 {
                    return;
                }
                let refreshed = {
                    let mut current = state.0.lock().await;
                    let refreshed = current.llm_risk_overlay.update_from_consensus(
                        &consensus,
                        now_ts(),
                        &overlay_config,
                    );
                    if refreshed {
                        current.log(
                            "info",
                            "quant_overlay",
                            "QUANT_LLM_RISK_OVERLAY_REFRESHED",
                            json!({ "responders": consensus.responders }),
                        );
                    }
                    refreshed
                };
                if refreshed {
                    state.persist(&data_path).await;
                }
            }));
        }
    }
    let llm_future = async {
        if quant_primary {
            None
        } else {
            Some(
                advisor
                    .consult_all(
                        &market_snapshots,
                        &historical_features,
                        &research,
                        &portfolio,
                        config.max_parallel_advisors,
                    )
                    .await,
            )
        }
    };
    let (sleeve_result, llm_consensus) = tokio::join!(sleeve_future, llm_future);
    // An adviser may still name an excluded asset (from its own knowledge,
    // since the prompt no longer lists one). Its buy then carries no buy
    // pressure and cannot lock the decision market.
    let llm_consensus = match llm_consensus {
        Some(round) => Some(without_excluded_buys(state, &asset_exclusions, round).await),
        None => None,
    };
    match sleeve_result {
        Ok(next_state) => {
            let actionable = next_state
                .latest_recommendations
                .iter()
                .filter(|recommendation| recommendation.actionable)
                .count();
            let executable = next_state
                .latest_recommendations
                .iter()
                .filter(|recommendation| recommendation.executable)
                .count();
            let mut current = state.0.lock().await;
            current.alpha_sleeves = next_state;
            let recommendations = current.alpha_sleeves.latest_recommendations.clone();
            current.log(
                "info",
                "quant_sleeves",
                "QUANT_ALPHA_SLEEVES_EVALUATED",
                json!({
                    "recommendations": recommendations.len(),
                    "actionable": actionable,
                    "executable": executable,
                    "latest": recommendations,
                }),
            );
        }
        Err(error) => {
            warn!(%error, "trading: alpha-sleeve evaluation failed");
            state
                .log_warn(
                    "quant_sleeves",
                    format!("Alpha-sleeve evaluation failed: {error}"),
                )
                .await;
        }
    }
    let overlay_application = {
        let mut current = state.0.lock().await;
        let overlay_enabled = config.quantitative.enabled;
        let refreshed = overlay_enabled
            && llm_consensus.as_ref().is_some_and(|consensus| {
                current.llm_risk_overlay.update_from_consensus(
                    consensus,
                    now_ts(),
                    &config.quantitative.llm_risk_overlay,
                )
            });
        let application = if overlay_enabled {
            current.llm_risk_overlay.apply_to_quant(
                &mut quant_signal,
                now_ts(),
                &config.quantitative.llm_risk_overlay,
            )
        } else {
            Default::default()
        };
        if refreshed || application.active {
            let overlay = current.llm_risk_overlay.clone();
            current.log(
                "info",
                "quant_overlay",
                "QUANT_LLM_RISK_OVERLAY_APPLIED",
                json!({
                    "refreshed": refreshed,
                    "application": application,
                    "overlay": overlay,
                }),
            );
        }
        application
    };
    let consensus = if quant_primary {
        quant_signal.as_consensus()
    } else {
        llm_consensus
            .clone()
            .unwrap_or_else(|| quant_signal.as_consensus())
    };

    debug!(
        "trading: AI consensus = action={} signal={:.3} confidence={:.2} responders={}",
        consensus.action, consensus.signal, consensus.confidence, consensus.responders
    );

    let effective_trade_floor = effective_micro_trade_floor_usd(state, config).await;
    let markets = RoundMarkets {
        snapshots: &market_snapshots,
        features: &historical_features,
        regime: &market_regime,
        best_ranked: research_snapshot.as_ref(),
        portfolio: &portfolio,
        regime_tags: &regime_tags,
        trade_floor_usd: effective_trade_floor,
    };
    let round_consensus = consensus;
    let WeighedRound {
        target: target_selection,
        consensus,
        advice_for_other_coins,
        risk: risk_verdict,
        blocked: execution_gate_reason,
    } = weigh_round(
        config,
        state,
        &round_consensus,
        markets,
        quant_primary.then_some(&quant_signal),
    )
    .await;
    record_quant_evaluation(
        state,
        &quant_signal,
        quant::QuantEvaluationContext {
            snapshots: &market_snapshots,
            historical_features: &historical_features,
            portfolio: &portfolio,
            // Scored on the chosen coin, so by the advice about that coin.
            llm_consensus: llm_consensus
                .as_ref()
                .map(|advice| if quant_primary { advice } else { &consensus }),
            llm_snapshot: target_selection.snapshot.as_ref(),
            llm_evaluation_allowed: execution_gate_reason.is_none()
                && target_selection.override_reason.is_none(),
            regime_tags: &regime_tags,
            config,
            now: now_ts(),
        },
        data_path,
    )
    .await;
    // One market-level consensus must produce at most one economic action.
    // Applying the same advice to every exchange row leaked rationales across
    // symbols and amplified one recommendation into many correlated orders.
    let evaluation_targets = vec![target_selection.snapshot.as_ref()];
    let mut evaluated_decisions = Vec::new();
    // The operator override `decide()` acted on, with its decision. It is
    // attempted once below and then cleared, whatever the outcome.
    let mut attempted_override: Option<(TradeOverride, TradeDecision)> = None;
    // The decision the advisor gate stopped, before it became a hold.
    let mut gated_shadow: Option<TradeDecision> = None;

    for snapshot in evaluation_targets {
        let snapshot_history = snapshot.and_then(|target| {
            historical_features
                .get(&market_feature_key(&target.exchange, &target.symbol))
                .cloned()
        });
        let fuzzy_inputs = compute_fuzzy_inputs(
            snapshot,
            snapshot_history.as_ref(),
            &consensus,
            &research,
            &portfolio,
            Some(&market_regime),
            config,
        );
        let fuzzy_out = fuzzy_engine.evaluate(&fuzzy_inputs);

        let (mut decision, stopped, applied_override) = {
            let s = state.0.lock().await;
            let (decision, stopped) = decide_for_target(
                decision_engine,
                &fuzzy_out,
                &consensus,
                snapshot,
                &s,
                config,
                quant_primary,
            );
            let applied_override = if decision.override_applied {
                s.pending_override.clone()
            } else {
                None
            };
            (decision, stopped, applied_override)
        };
        decision.holdings = portfolio.gaps.mark();
        if let Some(reason) = stopped {
            warn!("trading: {reason}");
            state.log_warn("decision", reason).await;
        }

        if let Some(reason) = execution_gate_reason.as_deref() {
            // A warning only when the gate really stops an order. Most rounds
            // it fails decided to hold anyway.
            let stops_an_order =
                !decision.override_applied && decision_is_actionable(&decision.action);
            let (level, message) = if stops_an_order {
                warn!("trading: {:?} gated: {reason}", decision.action);
                ("warn", format!("Execution gated: {reason}"))
            } else {
                info!("trading: this advisory round could not have led to an order: {reason}");
                (
                    "info",
                    format!("No order to gate; the round would not have allowed one: {reason}"),
                )
            };
            state
                .log(
                    level,
                    "decision",
                    message,
                    json!({
                        "responders": consensus.responders,
                        "failures": consensus.failures,
                        "coverage": consensus_coverage(&consensus),
                        "average_risk": consensus_average_risk(&consensus),
                        "agreement": consensus_agreement(&consensus),
                        "risk_gate": risk_verdict,
                    }),
                )
                .await;
        }
        if !decision.override_applied
            && decision_is_actionable(&decision.action)
            && let Some(reason) = execution_gate_reason.as_deref()
        {
            if target_selection.override_reason.is_none() {
                gated_shadow = Some(decision.clone());
            }
            decision = TradeDecision {
                action: TradeAction::Hold,
                amount_usd: 0.0,
                rationale: format!("Execution gated: {reason}"),
                ..decision
            };
        }
        if !decision.override_applied
            && decision_is_actionable(&decision.action)
            && let Some(reason) = target_selection.override_reason.as_deref()
        {
            decision = TradeDecision {
                action: TradeAction::Hold,
                amount_usd: 0.0,
                rationale: format!("Target validation failed: {reason}"),
                ..decision
            };
        }

        let logged_exchange = if decision.exchange.trim().is_empty() {
            "n/a"
        } else {
            decision.exchange.as_str()
        };
        let logged_symbol = if decision.symbol.trim().is_empty() {
            "n/a"
        } else {
            decision.symbol.as_str()
        };
        let composite_score = snapshot
            .map(|target| composite_symbol_score(target, &decision))
            .unwrap_or(0.0);
        let composite_score_reason = composite_score_reason(composite_score, &decision.action);
        let market_opportunity_score = snapshot
            .map(|target| {
                market_evidence_score(
                    target,
                    snapshot_history.as_ref(),
                    if decision_is_actionable(&decision.action) {
                        action_direction_multiplier(&decision.action)
                    } else {
                        0.0
                    },
                )
            })
            .unwrap_or(0.0);
        info!(
            "trading: decision = {:?} exchange={} symbol={} amount=${:.2} confidence={:.2}",
            decision.action,
            logged_exchange,
            logged_symbol,
            decision.amount_usd,
            decision.confidence
        );

        let is_override = applied_override.is_some();
        if let Some(operator_override) = applied_override {
            attempted_override = Some((operator_override, decision.clone()));
        }
        evaluated_decisions.push(DecisionCandidate {
            decision,
            market_history: snapshot_history,
            composite_score,
            composite_score_reason,
            market_opportunity_score,
        });

        // Operator overrides should only be evaluated and executed once.
        if is_override {
            break;
        }
    }

    let mut actionable_decisions = evaluated_decisions
        .iter()
        .filter(|candidate| decision_is_actionable(&candidate.decision.action))
        .cloned()
        .collect::<Vec<_>>();
    sort_decision_candidates_for_execution(&mut actionable_decisions);

    let mut deduped_actionables = Vec::new();
    let mut seen_intents = HashSet::new();
    let mut duplicate_intents_dropped = 0usize;
    for candidate in actionable_decisions {
        if let Some(key) = decision_batch_intent_key(&candidate.decision)
            && !seen_intents.insert(key)
        {
            duplicate_intents_dropped += 1;
            continue;
        }
        deduped_actionables.push(candidate);
    }

    let ranked_actionables = deduped_actionables
        .iter()
        .enumerate()
        .map(|(idx, candidate)| {
            json!({
                "rank": idx + 1,
                "exchange": candidate.decision.exchange,
                "symbol": candidate.decision.symbol,
                "action": candidate.decision.action,
                "confidence": candidate.decision.confidence,
                "blended_signal": candidate.decision.blended_signal,
                "composite_score": candidate.composite_score,
                "amount_usd": candidate.decision.amount_usd,
            })
        })
        .collect::<Vec<_>>();
    let decision_rollup = evaluated_decisions
        .iter()
        .map(|candidate| {
            json!({
                "exchange": candidate.decision.exchange,
                "symbol": candidate.decision.symbol,
                "action": candidate.decision.action,
                "confidence": candidate.decision.confidence,
                "blended_signal": candidate.decision.blended_signal,
                "composite_score": candidate.composite_score,
                "composite_score_reason": candidate.composite_score_reason,
                "market_opportunity_score": candidate.market_opportunity_score,
                "fuzzy_signal": candidate.decision.fuzzy_signal,
                "fuzzy_confidence": candidate.decision.fuzzy_confidence,
                "rationale": truncate_message(&candidate.decision.rationale, 240),
                "market_history": candidate.market_history,
            })
        })
        .collect::<Vec<_>>();
    state
        .log(
            "info",
            "decision",
            format!(
                "Evaluated {} markets; actionable trades={}",
                evaluated_decisions.len(),
                deduped_actionables.len()
            ),
            json!({
                "ai_signal": consensus.signal,
                "ai_confidence": consensus.confidence,
                "ai_action": consensus.action,
                "ai_responders": consensus.responders,
                "ai_failures": consensus.failures,
                "ai_vote_distribution": consensus.vote_distribution,
                "advice_for_other_coins": advice_for_other_coins,
                "round_ai_signal": round_consensus.signal,
                "round_ai_confidence": round_consensus.confidence,
                "advisory_implementation": if quant_primary { "quant_primary" } else { "llm_primary_quant_shadow" },
                "quant_parameter_id": quant_signal.parameter_id,
                "quant_signal": quant_signal.signal,
                "quant_confidence": quant_signal.confidence,
                "quant_risk_score": quant_signal.risk_score,
                "quant_actionable": quant_signal.actionable,
                "llm_risk_overlay": overlay_application,
                "quant_target": if quant_signal.symbol.is_empty() { None } else { Some(json!({
                    "exchange": quant_signal.exchange,
                    "symbol": quant_signal.symbol,
                })) },
                "market_regime_signal": market_regime.signal,
                "market_regime_confidence": market_regime.confidence,
                "market_regime_leaders": market_regime.leaders,
                "research_market": research_snapshot.as_ref().map(|snapshot| {
                    json!({
                        "exchange": snapshot.exchange,
                        "symbol": snapshot.symbol,
                    })
                }),
                "execution_gate_reason": execution_gate_reason,
                "risk_gate": risk_verdict,
                "regime_tags": regime_tags,
                "venue_statistics": venue_statistics,
                "markets_without_price": price_gaps,
                "excluded_markets": excluded_markets,
                "asset_exclusions": asset_exclusions.summary(),
                "holdings_missed": portfolio.gaps.mark(),
                "target_selection": {
                    "note": target_selection.note,
                    "used_target_signal": target_selection.used_target_signal,
                    "target_support": target_selection.target_support,
                    "high_confidence_target": target_selection.high_confidence_target,
                    "override_reason": target_selection.override_reason,
                },
                "duplicate_intents_dropped": duplicate_intents_dropped,
                "decisions": decision_rollup,
                "ranked_actionables": ranked_actionables,
            }),
        )
        .await;

    // --- 6. Order, or name a candidate for the second round ---
    let mut candidate = None;
    if let Some((operator_override, decision)) = attempted_override.as_ref() {
        // An override replaces this cycle's decisions; it is attempted once
        // (including Hold and Cancel) and then cleared.
        let elm_fingerprint = advisor.qualification_fingerprint();
        attempt_operator_override(
            octobot,
            decision,
            operator_override,
            state,
            config,
            elm_fingerprint.as_deref(),
        )
        .await;
    } else {
        let ungated = deduped_actionables
            .iter()
            .take(MAX_EXECUTIONS_PER_EVALUATION)
            .map(|candidate| (&candidate.decision, None));
        let gated = gated_shadow
            .iter()
            .map(|decision| (decision, execution_gate_reason.clone()));
        for (decision, blocked) in ungated.chain(gated) {
            let gate = GateRecord::new(&risk_verdict, blocked);
            // A coin the regime overlay has never tracked is checked before
            // it is bought; a tracked `off` coin is also refused at execution.
            let trend_blocks =
                regime_overlay::buy_block_reason(config, state, venue_candles, decision).await;
            let advised = if quant_primary {
                None
            } else {
                let asked_about =
                    advisor.markets_to_ask(&market_snapshots, &historical_features, &portfolio);
                second_round::Candidate::from_evaluation(
                    decision,
                    &asked_about,
                    gate.blocked.clone(),
                    advisor.qualification_fingerprint(),
                )
            };
            if let Some(advised) = &advised {
                second_round::note_advised(state, advised).await;
            }
            if let Some(reason) = trend_blocks {
                state
                    .log_skip(
                        "info",
                        "regime_overlay",
                        format!("Trade skipped: {reason}"),
                        json!({
                            "exchange": decision.exchange,
                            "symbol": decision.symbol,
                            "gate_reason": gate.blocked,
                        }),
                    )
                    .await;
                continue;
            }
            // The answers so far only name a coin and a side. Nothing is
            // ordered, not even on paper, before the second round.
            if advised.is_some() {
                candidate = advised;
                break;
            }
            let elm_fingerprint = advisor.qualification_fingerprint();
            execute_with_gate_record(
                octobot,
                decision,
                state,
                config,
                elm_fingerprint.as_deref(),
                &gate,
            )
            .await;
        }
    }

    // Only a cycle that got this far counts as a completed evaluation.
    record_completed_evaluation(
        state,
        config,
        advisor.qualification_fingerprint().as_deref(),
        eval_start,
        now_ts(),
    )
    .await;

    debug!(
        "trading: evaluation cycle complete in {:.1}ms",
        (now_ts() - eval_start) * 1000.0
    );
    candidate
}

/// Advance the lifetime evaluation counter and the running build's paper
/// window, which opens at the build's first completed evaluation. The caller
/// persists the state, so the counter and the window stay in step on disk.
async fn record_completed_evaluation(
    state: &SharedTradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
    started_at: f64,
    completed_at: f64,
) {
    let build_revision =
        paper_decision_fingerprint(crate::build_info::revision(), elm_model_fingerprint, config);
    let policy = paper_qualification_policy(config);
    let mut current = state.0.lock().await;
    current.evaluation_count += 1;
    current.last_evaluation_at = Some(started_at);
    current.last_error = None; // Clear previous error on successful cycle.
    let evaluation_count = current.evaluation_count;
    let opened = current.paper_qualification.observe_evaluation(
        &build_revision,
        evaluation_count,
        completed_at,
        policy,
    );
    if opened {
        current.log(
            "info",
            "paper",
            "Paper qualification window opened",
            json!({
                "build_revision": build_revision,
                "evaluation_count_at_start": evaluation_count,
                "min_evaluations": policy.min_evaluations,
                "min_validated_intents": policy.min_validated_intents,
            }),
        );
    }
    let current = &mut *current;
    current.evaluation_times.record(completed_at, policy);
    // Without real orders nothing is lost when the qualification ends.
    if !config.live_execution_enabled && !config.live_execution_auto_gate_enabled {
        return;
    }
    let notice = current.paper_qualification.take_notice(
        &build_revision,
        &current.evaluation_times,
        completed_at,
        policy,
    );
    if let Some(notice) = notice {
        let (line, context) = qualification_notice_text(notice, completed_at, policy);
        warn!("trading: {line}");
        current.log("warn", "paper", line, context);
    }
}

fn qualification_notice_text(
    notice: QualificationNotice,
    now: f64,
    policy: PaperQualificationPolicy,
) -> (String, serde_json::Value) {
    let needs = format!(
        "a new one needs {} evaluations and {} paper intents, and paper intents come only with a signal",
        policy.min_evaluations, policy.min_validated_intents
    );
    match notice {
        QualificationNotice::EndsSoon {
            ends_at,
            requalification_seconds,
        } => (
            format!(
                "The paper qualification ends in {:.1} h and real orders stop, sales included; {needs}. Once a signal is there it takes up to {:.1} h",
                (ends_at - now) / 3_600.0,
                requalification_seconds / 3_600.0
            ),
            json!({
                "ends_at": ends_at,
                "requalification_seconds": requalification_seconds,
            }),
        ),
        QualificationNotice::Ended { ended_at } => (
            format!("The paper qualification has ended. No real orders, sales included: {needs}"),
            json!({ "ended_at": ended_at }),
        ),
    }
}

/// Resolve due shadow observations before selecting this cycle's primary
/// implementation. A successful migration marker is written into state and
/// atomically persisted before quant is allowed to replace the LLM.
async fn resolve_quant_evaluations(
    state: &SharedTradingState,
    snapshots: &[MarketSnapshot],
    config: &TradingConfig,
    data_path: &PathBuf,
) {
    if !config.quant_shadow_enabled {
        return;
    }
    let (previous_controller, update) = {
        let mut current = state.0.lock().await;
        let previous = current.quant_migration.clone();
        let update = current
            .quant_migration
            .resolve_due(snapshots, config, now_ts());
        (previous, update)
    };
    if update.resolved == 0 && update.expired == 0 {
        return;
    }

    {
        let mut current = state.0.lock().await;
        let pending = current.quant_migration.pending.len();
        let mode = current.quant_migration.mode.as_str();
        current.log(
            "info",
            "quant_migration",
            "QUANT_SHADOW_MARKOUTS_RESOLVED",
            json!({
                "resolved": update.resolved,
                "expired": update.expired,
                "pending": pending,
                "mode": mode,
                "performance": update.performance,
            }),
        );
        if let Some(adjustment) = update.parameter_adjustment.as_ref() {
            current.log(
                "info",
                "quant_migration",
                "QUANT_PARAMETERS_ADJUSTED",
                json!(adjustment),
            );
        }
        if let Some(migration) = update.migration.as_ref() {
            let marker = if matches!(
                migration.transition,
                quant::QuantMigrationTransition::Demoted
            ) {
                "QUANT_DEMOTED_LLM"
            } else {
                "QUANT_PROMOTED_PRIMARY"
            };
            current.log("warn", "quant_migration", marker, json!(migration));
        }
    }

    if let Err(error) = state.persist_checked(data_path).await {
        warn!(%error, "trading: failed to persist quant shadow evaluation state");
        let mut current = state.0.lock().await;
        current.quant_migration = previous_controller;
        if update.migration.is_some() {
            current.log(
                "error",
                "quant_migration",
                "QUANT_MIGRATION_ABORTED_PERSISTENCE",
                json!({ "error": error }),
            );
        } else {
            current.log(
                "error",
                "quant_migration",
                "QUANT_SHADOW_PERSISTENCE_FAILED",
                json!({ "error": error, "controller_update_rolled_back": true }),
            );
        }
        drop(current);
        state.persist(data_path).await;
        return;
    }

    if let Some(adjustment) = update.parameter_adjustment {
        info!(
            previous_parameter_id = adjustment.previous_parameter_id,
            selected_parameter_id = adjustment.selected_parameter_id,
            improvement_bps = adjustment.risk_adjusted_improvement_bps,
            "QUANT_PARAMETERS_ADJUSTED"
        );
    }
    if let Some(migration) = update.migration {
        let marker = if matches!(
            migration.transition,
            quant::QuantMigrationTransition::Demoted
        ) {
            "QUANT_DEMOTED_LLM"
        } else {
            "QUANT_PROMOTED_PRIMARY"
        };
        warn!(
            parameter_id = migration.parameter_id,
            samples = migration.samples,
            actionable_samples = migration.actionable_samples,
            outperformance_bps = migration.outperformance_bps,
            confirmation_streak = migration.confirmation_streak,
            transition = ?migration.transition,
            "{marker}"
        );
    }
}

/// Resolve due multi-horizon observations before the current signal is gated.
/// This ordering allows the newest non-overlapping evidence to influence the
/// next decision without introducing look-ahead.
async fn resolve_quant_edge_calibration(
    state: &SharedTradingState,
    snapshots: &[MarketSnapshot],
    config: &TradingConfig,
) {
    if !config.quantitative.enabled || !config.quantitative.calibration.enabled {
        return;
    }
    let mut current = state.0.lock().await;
    let summary = current.quant_edge_calibration.resolve_due(
        snapshots,
        &config.quantitative.calibration,
        now_ts(),
    );
    if summary.resolved > 0 || summary.expired > 0 {
        let pending = current.quant_edge_calibration.pending.len();
        let resolved_total = current.quant_edge_calibration.resolved.len();
        current.log(
            "info",
            "quant_calibration",
            "QUANT_MULTI_HORIZON_OBSERVATIONS_RESOLVED",
            json!({
                "resolved": summary.resolved,
                "expired": summary.expired,
                "pending": pending,
                "resolved_total": resolved_total,
            }),
        );
    }
}

async fn record_quant_edge_observations(
    state: &SharedTradingState,
    signal: &quant::QuantSignal,
    snapshots: &[MarketSnapshot],
    regime: &str,
    config: &TradingConfig,
) {
    if !config.quantitative.enabled || !config.quantitative.calibration.enabled {
        return;
    }
    let snapshot = snapshots
        .iter()
        .filter(|snapshot| snapshot.exchange.eq_ignore_ascii_case(&signal.exchange))
        .filter(|snapshot| snapshot.symbol.eq_ignore_ascii_case(&signal.symbol))
        .filter(|snapshot| snapshot.price.is_finite() && snapshot.price > 0.0)
        .max_by(|left, right| {
            left.fetched_at
                .partial_cmp(&right.fetched_at)
                .unwrap_or(Ordering::Equal)
        });
    let Some(snapshot) = snapshot else {
        return;
    };
    let mut current = state.0.lock().await;
    let entry_side = if signal.signal < 0.0 { "sell" } else { "buy" };
    let round_trip_cost_bps = current
        .execution_telemetry
        .estimate_round_trip(
            snapshot,
            entry_side,
            config.micro_trade_max_usd,
            bgb_float::effective_fee_bps(config),
            config.estimated_slippage_bps,
            &config.quantitative.execution_telemetry,
        )
        .round_trip_cost_bps;
    let recorded = current.quant_edge_calibration.record_signal(
        signal,
        snapshot,
        regime,
        round_trip_cost_bps,
        &config.quantitative.calibration,
        now_ts(),
    );
    if recorded > 0 {
        current.log(
            "info",
            "quant_calibration",
            "QUANT_MULTI_HORIZON_OBSERVATIONS_RECORDED",
            json!({
                "exchange": signal.exchange,
                "symbol": signal.symbol,
                "raw_signal": signal.signal,
                "regime": regime,
                "horizons_recorded": recorded,
                "estimated_round_trip_cost_bps": round_trip_cost_bps,
            }),
        );
    }
}

/// Add a paired shadow observation to the durable ledger. The LLM side is
/// absent after migration, while quant candidate outcomes continue to tune the
/// active deterministic parameters.
async fn record_quant_evaluation(
    state: &SharedTradingState,
    quant_signal: &quant::QuantSignal,
    context: quant::QuantEvaluationContext<'_>,
    data_path: &PathBuf,
) {
    if !context.config.quant_shadow_enabled || quant_signal.symbol.is_empty() {
        return;
    }
    let record = {
        let mut current = state.0.lock().await;
        let record = current
            .quant_migration
            .record_evaluation(quant_signal, context);
        if let Some(record) = record.as_ref() {
            let marker = if record.mode == QuantMode::Primary {
                "QUANT_PRIMARY_EVALUATION_RECORDED"
            } else {
                "QUANT_SHADOW_EVALUATION_RECORDED"
            };
            current.log("info", "quant_migration", marker, json!(record));
        }
        record
    };
    if record.is_none() {
        return;
    }
    if let Err(error) = state.persist_checked(data_path).await {
        warn!(%error, "trading: failed to persist pending quant shadow evaluation");
        state
            .log(
                "warn",
                "quant_migration",
                "QUANT_SHADOW_PERSISTENCE_FAILED",
                json!({ "error": error }),
            )
            .await;
    }
}

async fn run_market_datalake_bootstrap(
    config: &TradingConfig,
    state: &SharedTradingState,
    octobot: &OctobotClient,
    market_data_lake: &MarketDataLake,
    reason: &str,
) -> bool {
    market_data_lake.mark_bootstrap_started(reason).await;
    state
        .log_info(
            "market_datalake",
            format!("Starting one-time market datalake bootstrap: {reason}"),
        )
        .await;

    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;
    let seed_snapshots = octobot
        .get_all_market_snapshots(
            &target_exchanges,
            &target_currencies,
            config.market_datalake_bootstrap_symbol_limit,
        )
        .await;
    if seed_snapshots.is_empty() {
        let error = "No bootstrap symbols available from OctoBot";
        market_data_lake.mark_bootstrap_failed(reason, error).await;
        state.log_warn("market_datalake", error).await;
        return false;
    }

    let history_requests = seed_snapshots
        .iter()
        .flat_map(|snapshot| {
            config
                .market_datalake_bootstrap_time_frames
                .iter()
                .map(move |time_frame| {
                    (
                        snapshot.exchange.clone(),
                        snapshot.symbol.clone(),
                        time_frame.clone(),
                    )
                })
        })
        .collect::<Vec<_>>();
    let history = fetch_bootstrap_history(octobot, history_requests).await;
    let historical_snapshots = &history.snapshots;

    if historical_snapshots.is_empty() {
        let error = "Bootstrap fetched no historical candle snapshots";
        market_data_lake.mark_bootstrap_failed(reason, error).await;
        state
            .log_warn("market_datalake", format!("{error}; will retry later"))
            .await;
        return false;
    }

    let ingest = market_data_lake
        .ingest_snapshots(historical_snapshots)
        .await;
    if let Some(error) = ingest.file_error.as_deref() {
        market_data_lake.mark_bootstrap_failed(reason, error).await;
        state
            .log_warn(
                "market_datalake",
                format!("Bootstrap file persistence failed: {error}"),
            )
            .await;
        return false;
    }

    // Persist successful reads, but do not declare a partial backfill complete.
    // Otherwise a single healthy venue permanently hides missing histories
    // from retry scheduling, including after the upstream data API is fixed.
    if !history.is_complete() {
        let error = format!(
            "Bootstrap incomplete: {} history requests failed; {} valid snapshots retained; will retry",
            history.failed_requests.len(),
            historical_snapshots.len()
        );
        market_data_lake.mark_bootstrap_failed(reason, &error).await;
        state
            .log(
                "warn",
                "market_datalake",
                error,
                json!({"failed_history_requests": history.failed_requests}),
            )
            .await;
        return false;
    }

    let report = MarketDataLakeBootstrapReport {
        reason: reason.to_string(),
        symbols_attempted: seed_snapshots.len(),
        symbols_with_history: history.symbols_with_history.len(),
        time_frames: config.market_datalake_bootstrap_time_frames.clone(),
        snapshots_received: historical_snapshots.len(),
        snapshots_persisted: ingest.persisted,
        snapshots_deduplicated: ingest.deduplicated,
    };
    market_data_lake.mark_bootstrap_completed(&report).await;
    state
        .log(
            "info",
            "market_datalake",
            format!(
                "Market datalake bootstrap complete: symbols={} with_history={} snapshots={} persisted={} deduped={}",
                report.symbols_attempted,
                report.symbols_with_history,
                report.snapshots_received,
                report.snapshots_persisted,
                report.snapshots_deduplicated,
            ),
            json!(report),
        )
        .await;
    true
}

#[derive(Default)]
struct BootstrapHistoryBatch {
    snapshots: Vec<MarketSnapshot>,
    symbols_with_history: HashSet<(String, String)>,
    failed_requests: Vec<String>,
}

impl BootstrapHistoryBatch {
    fn is_complete(&self) -> bool {
        !self.snapshots.is_empty() && self.failed_requests.is_empty()
    }
}

/// Bound concurrent public reads while preserving partial results for durable
/// ingestion. Missing/empty histories remain explicit retry obligations.
async fn fetch_bootstrap_history(
    octobot: &OctobotClient,
    requests: Vec<(String, String, String)>,
) -> BootstrapHistoryBatch {
    let results = stream::iter(
        requests
            .into_iter()
            .map(|(exchange, symbol, frame)| async move {
                let result = octobot
                    .get_market_snapshot_history(&exchange, &symbol, &frame)
                    .await;
                (exchange, symbol, frame, result)
            }),
    )
    .buffer_unordered(MARKET_DATALAKE_BOOTSTRAP_MAX_PARALLEL_HISTORY_REQUESTS)
    .collect::<Vec<_>>()
    .await;
    let mut batch = BootstrapHistoryBatch::default();
    for (exchange, symbol, frame, result) in results {
        match result {
            Ok(history) if !history.is_empty() => {
                batch.symbols_with_history.insert((exchange, symbol));
                batch.snapshots.extend(history);
            }
            _ => batch
                .failed_requests
                .push(format!("{exchange}/{symbol}/{frame}")),
        }
    }
    batch
}

async fn resolve_target_market_filters(
    config: &TradingConfig,
    state: &SharedTradingState,
) -> (Vec<String>, Vec<String>) {
    let s = state.0.lock().await;
    let ov = s.config_overrides.as_ref();
    let exchanges = ov
        .and_then(|o| o.target_exchanges.clone())
        .unwrap_or_else(|| config.target_exchanges.clone());
    let currencies = ov
        .and_then(|o| o.target_currencies.clone())
        .unwrap_or_else(|| config.target_currencies.clone());
    (exchanges, currencies)
}

#[derive(Clone, Debug, Serialize)]
struct SymbolScorecard {
    at: f64,
    exchange: String,
    symbol: String,
    in_portfolio: bool,
    market_score: f64,
    /// Evidence-only opportunity score. Unlike composite_score, this remains
    /// non-zero for a hold so a valid market move is not hidden by a neutral
    /// trade decision.
    market_opportunity_score: f64,
    price_change_pct_24h: Option<f64>,
    /// Quote-currency (USDT) volume, comparable across symbols.
    quote_volume_24h: Option<f64>,
    /// Base-asset volume, kept for audit only.
    base_volume_24h: Option<f64>,
    /// How far back the history behind the `history_*` fields reaches. A
    /// window it does not cover reports `null`, not a shorter-window value.
    history_span_hours: Option<f64>,
    history_momentum_short_pct: Option<f64>,
    history_momentum_mid_pct: Option<f64>,
    history_momentum_long_pct: Option<f64>,
    history_volatility_pct: Option<f64>,
    history_drawdown_pct: Option<f64>,
    history_volume_ratio_short_long: Option<f64>,
    ai_signal: f64,
    ai_confidence: f64,
    fuzzy_signal: f64,
    fuzzy_confidence: f64,
    blended_signal: f64,
    blended_confidence: f64,
    action: String,
    composite_score: f64,
    composite_score_reason: String,
    amount_usd: f64,
    rationale: String,
}

#[derive(Clone, Debug)]
struct EvaluatedSymbol {
    decision: TradeDecision,
    scorecard: SymbolScorecard,
    /// What the advisor gates say about this round. A review only ranks; the
    /// second round about its choice (`second_round`) is held to them.
    gate: GateRecord,
}

#[derive(Clone, Debug)]
struct DecisionCandidate {
    decision: TradeDecision,
    market_history: Option<MarketHistoricalFeatures>,
    composite_score: f64,
    composite_score_reason: String,
    market_opportunity_score: f64,
}

/// `round` with every recommendation to buy an asset Gail must not buy turned
/// into a hold.
async fn without_excluded_buys(
    state: &SharedTradingState,
    exclusions: &AssetExclusions,
    round: advisor::AiConsensus,
) -> advisor::AiConsensus {
    let (round, rejected) = advisor::neutralise_excluded_buy_targets(round, |target| {
        exclusions.target_block_reason(target)
    });
    if !rejected.is_empty() {
        state
            .log(
                "warn",
                "decision",
                format!(
                    "Rejected {} adviser buy recommendation(s) naming an asset Gail must not buy",
                    rejected.len()
                ),
                json!({ "rejected_targets": rejected }),
            )
            .await;
    }
    round
}

/// What a round of advice about the whole market is weighed on.
#[derive(Clone, Copy)]
struct RoundMarkets<'a> {
    snapshots: &'a [MarketSnapshot],
    features: &'a HashMap<String, MarketHistoricalFeatures>,
    regime: &'a MarketRegimeContagion,
    /// The market Gail ranks first by itself.
    best_ranked: Option<&'a MarketSnapshot>,
    portfolio: &'a OctobotPortfolio,
    regime_tags: &'a RegimeTags,
    trade_floor_usd: f64,
}

/// A round of advice, and the one market it is used for.
struct WeighedRound {
    target: DecisionMarketSelection,
    /// The advice about that market's coin only.
    consensus: advisor::AiConsensus,
    advice_for_other_coins: usize,
    risk: GateVerdict,
    /// Why the advisor gates stop an order of this round.
    blocked: Option<String>,
}

/// Choose the market a round is about and judge the advice for it. The first
/// and the second round before an order go through here alike. `quant_signal`:
/// the quant strategy leads, and no advisor does.
async fn weigh_round(
    config: &TradingConfig,
    state: &SharedTradingState,
    round: &advisor::AiConsensus,
    markets: RoundMarkets<'_>,
    quant_signal: Option<&quant::QuantSignal>,
) -> WeighedRound {
    let target = match quant_signal {
        Some(signal) => select_quant_primary_market(
            markets.snapshots,
            signal,
            markets.portfolio,
            markets.trade_floor_usd,
        ),
        None => choose_decision_market_candidate_with_regime_and_history(
            markets.snapshots,
            round,
            markets.best_ranked,
            markets.portfolio,
            markets.trade_floor_usd,
            markets.regime,
            markets.features,
        ),
    };
    // From here on only the advice about the chosen coin counts: towards the
    // risk gate, the rules and every limit of the decision.
    let (consensus, advice_for_other_coins) = match target.snapshot.as_ref() {
        Some(market) if quant_signal.is_none() => {
            advisor::advice_for_coin(round, |hint| names_coin(hint, &market.symbol))
        }
        _ => (round.clone(), 0),
    };
    if advice_for_other_coins > 0
        && let Some(market) = target.snapshot.as_ref()
    {
        state
            .log_info(
                "decision",
                format!(
                    "{advice_for_other_coins} recommendation(s) do not count towards {}/{}: no advisor may move a coin it did not name (they said {})",
                    market.exchange,
                    market.symbol,
                    advised_trades(round)
                ),
            )
            .await;
    }
    let risk = judge_advisor_risk(
        config,
        state,
        &consensus,
        target.snapshot.as_ref(),
        markets.features,
        markets.regime_tags,
        markets.portfolio,
        quant_signal.is_some(),
    )
    .await;
    let blocked = degraded_live_execution_reason(&consensus, config, &risk);
    WeighedRound {
        target,
        consensus,
        advice_for_other_coins,
        risk,
        blocked,
    }
}

/// The evaluation loop's decision for its target market, and the reason when
/// the rule below turned an order into a hold.
///
/// An order led by the advisors is only for a coin that an advisor named with
/// the same direction. Below the target lock the loop keeps its own best-ranked
/// market while the signal stays that of the coins the advisors named, so
/// without this rule their advice for one coin could buy or sell another.
///
/// Operator overrides choose their market themselves, and so does the quant
/// strategy when it leads: `quant_primary` is the flag this cycle took its
/// consensus and its market by. The trend overlay, the portfolio pruning and
/// the one-coin reviews do not pass through here.
fn decide_for_target(
    engine: &DecisionEngine,
    fuzzy: &FuzzyDecision,
    consensus: &advisor::AiConsensus,
    target: Option<&MarketSnapshot>,
    state: &TradingState,
    config: &TradingConfig,
    quant_primary: bool,
) -> (TradeDecision, Option<String>) {
    let decision = engine.decide(fuzzy, consensus, target, state, config);
    let decision = with_its_market(decision, target);
    if quant_primary || decision.override_applied {
        return (decision, None);
    }
    only_for_a_named_coin(decision, consensus)
}

/// The same for the second round, whatever an operator has queued meanwhile.
fn decide_market_for_target(
    engine: &DecisionEngine,
    fuzzy: &FuzzyDecision,
    consensus: &advisor::AiConsensus,
    target: &MarketSnapshot,
    state: &TradingState,
    config: &TradingConfig,
) -> (TradeDecision, Option<String>) {
    let decision = engine.decide_market(fuzzy, consensus, Some(target), state, config);
    only_for_a_named_coin(with_its_market(decision, Some(target)), consensus)
}

/// A hold names no market itself; say which one it is about.
fn with_its_market(mut decision: TradeDecision, target: Option<&MarketSnapshot>) -> TradeDecision {
    if let Some(target) = target {
        if decision.exchange.trim().is_empty() {
            decision.exchange = target.exchange.clone();
        }
        if decision.symbol.trim().is_empty() {
            decision.symbol = target.symbol.clone();
        }
    }
    decision
}

/// `decision`, or a hold with the reason when no advisor recommended its
/// direction for its coin.
fn only_for_a_named_coin(
    decision: TradeDecision,
    consensus: &advisor::AiConsensus,
) -> (TradeDecision, Option<String>) {
    if !decision_is_actionable(&decision.action) || an_advisor_named(&decision, consensus) {
        return (decision, None);
    }
    let reason = format!(
        "{:?} {}/{} stopped: no advisor recommended it for this coin (they said {})",
        decision.action,
        decision.exchange,
        decision.symbol,
        advised_trades(consensus)
    );
    let held = TradeDecision {
        action: TradeAction::Hold,
        amount_usd: 0.0,
        rationale: reason.clone(),
        ..decision
    };
    (held, Some(reason))
}

/// Whether an advisor recommended the decision's direction for its coin.
///
/// The coin is the base asset: an advisor that named it on another venue or
/// against another quote currency has named it.
fn an_advisor_named(decision: &TradeDecision, consensus: &advisor::AiConsensus) -> bool {
    let direction = action_direction_multiplier(&decision.action);
    consensus
        .advices
        .iter()
        .filter(|advice| advice.parsed_ok)
        .filter(|advice| advisory_action_signal(&advice.action) * direction > 0.0)
        .filter_map(|advice| advice.target_symbol.as_deref())
        .any(|hint| names_coin(hint, &decision.symbol))
}

/// Whether an advisor's target means the coin of `symbol`, on any venue and
/// against any quote currency.
fn names_coin(target: &str, symbol: &str) -> bool {
    let (Some(hint), Some(coin)) = (normalize_target_hint(target), symbol_base_asset(symbol))
    else {
        return false;
    };
    target_hint_base_asset(&hint).eq_ignore_ascii_case(coin)
        || normalize_symbol_key(&hint) == normalize_symbol_key(symbol)
}

/// The coin in an advisor's target: `BTC`, `BTC/USDT` or, as the prompt lists
/// the markets, `venue/BTC/USDT`.
fn target_hint_base_asset(hint: &str) -> &str {
    let parts = hint
        .split(['/', '-', '_', ':'])
        .map(str::trim)
        .collect::<Vec<_>>();
    match parts.as_slice() {
        [coin] | [coin, _] | [_, coin, _] => coin,
        _ => "",
    }
}

/// The advisors' buys and sells, for the log.
fn advised_trades(consensus: &advisor::AiConsensus) -> String {
    let named = consensus
        .advices
        .iter()
        .filter(|advice| advice.parsed_ok && advisory_action_signal(&advice.action) != 0.0)
        .map(|advice| {
            let target = advice.target_symbol.as_deref().unwrap_or("no coin");
            format!("{} {target}", advice.action)
        })
        .collect::<Vec<_>>();
    if named.is_empty() {
        "nothing".to_string()
    } else {
        named.join(", ")
    }
}

fn decision_is_actionable(action: &TradeAction) -> bool {
    matches!(
        action,
        TradeAction::Buy | TradeAction::StrongBuy | TradeAction::Sell | TradeAction::StrongSell
    )
}

/// Batch identity is based on economic effect, not the source market row.
/// Buys for the same pair are one intent because balance-aware routing can move
/// all source exchanges onto the same funded account. Sells retain exchange
/// scope so genuinely separate holdings can still be reduced independently.
fn decision_batch_intent_key(decision: &TradeDecision) -> Option<String> {
    let side = trade_action_side(&decision.action)?;
    execution_intent_key(side, &decision.exchange, &decision.symbol)
}

fn trade_action_side(action: &TradeAction) -> Option<&'static str> {
    match action {
        TradeAction::Buy | TradeAction::StrongBuy => Some("buy"),
        TradeAction::Sell | TradeAction::StrongSell => Some("sell"),
        _ => None,
    }
}

fn execution_intent_key(side: &str, exchange: &str, symbol: &str) -> Option<String> {
    let symbol = symbol.trim().to_ascii_uppercase();
    if symbol.is_empty() {
        return None;
    }
    if side.eq_ignore_ascii_case("buy") {
        Some(format!("BUY|{symbol}"))
    } else if side.eq_ignore_ascii_case("sell") {
        let exchange = exchange.trim().to_ascii_uppercase();
        (!exchange.is_empty()).then(|| format!("SELL|{exchange}|{symbol}"))
    } else {
        None
    }
}

fn sort_decision_candidates_for_execution(candidates: &mut [DecisionCandidate]) {
    candidates.sort_by(|left, right| {
        right
            .decision
            .confidence
            .partial_cmp(&left.decision.confidence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                right
                    .decision
                    .blended_signal
                    .abs()
                    .partial_cmp(&left.decision.blended_signal.abs())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                right
                    .composite_score
                    .abs()
                    .partial_cmp(&left.composite_score.abs())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                right
                    .decision
                    .amount_usd
                    .partial_cmp(&left.decision.amount_usd)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                left.decision
                    .exchange
                    .to_ascii_uppercase()
                    .cmp(&right.decision.exchange.to_ascii_uppercase())
            })
            .then_with(|| {
                left.decision
                    .symbol
                    .to_ascii_uppercase()
                    .cmp(&right.decision.symbol.to_ascii_uppercase())
            })
    });
}

/// Add a review's prices to the market history and return the history of its
/// markets.
async fn persisted_market_history(
    state: &SharedTradingState,
    market_data_lake: Option<&MarketDataLake>,
    snapshots: &[MarketSnapshot],
    context: &str,
) -> HashMap<String, MarketHistoricalFeatures> {
    let Some(lake) = market_data_lake else {
        return HashMap::new();
    };
    let ingest_summary = lake.ingest_snapshots(snapshots).await;
    if ingest_summary.file_error.is_some() || ingest_summary.postgres_error.is_some() {
        state
            .log(
                "warn",
                "market_datalake",
                format!("{context} market snapshot persistence encountered an error"),
                json!({
                    "received": ingest_summary.received,
                    "persisted": ingest_summary.persisted,
                    "deduplicated": ingest_summary.deduplicated,
                    "file_error": ingest_summary.file_error,
                    "postgres_error": ingest_summary.postgres_error,
                }),
            )
            .await;
    }
    lake.features_for_snapshots(snapshots).await
}

/// Everything the evaluation loop works with, for the work that runs beside it.
#[derive(Clone)]
struct LoopServices {
    octobot: OctobotClient,
    venue_tickers: VenueTickerClient,
    venue_assets: VenueAssetClient,
    venue_candles: VenueCandleClient,
    refiner: RefinerClient,
    fuzzy_engine: Arc<FuzzyEngine>,
    advisor: TradingAdvisor,
    decision_engine: Arc<DecisionEngine>,
    market_data_lake: Option<MarketDataLake>,
}

impl LoopServices {
    fn borrowed(&self) -> MaintenanceServices<'_> {
        MaintenanceServices {
            octobot: &self.octobot,
            venue_tickers: &self.venue_tickers,
            venue_assets: &self.venue_assets,
            venue_candles: &self.venue_candles,
            refiner: &self.refiner,
            fuzzy_engine: &self.fuzzy_engine,
            advisor: &self.advisor,
            decision_engine: &self.decision_engine,
            market_data_lake: self.market_data_lake.as_ref(),
        }
    }
}

/// Services a discovery or pruning review and the second round about its
/// choice need.
#[derive(Clone, Copy)]
struct MaintenanceServices<'a> {
    octobot: &'a OctobotClient,
    venue_tickers: &'a VenueTickerClient,
    venue_assets: &'a VenueAssetClient,
    venue_candles: &'a VenueCandleClient,
    refiner: &'a RefinerClient,
    fuzzy_engine: &'a FuzzyEngine,
    advisor: &'a TradingAdvisor,
    decision_engine: &'a DecisionEngine,
    market_data_lake: Option<&'a MarketDataLake>,
}

async fn plan_non_portfolio_discovery_cycle(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
) -> Option<TradeDecision> {
    let MaintenanceServices {
        octobot,
        venue_tickers,
        venue_assets,
        venue_candles,
        market_data_lake,
        ..
    } = services;
    let override_pending = state.0.lock().await.pending_override.is_some();
    if override_pending {
        debug!("trading: discovery review skipped due to pending operator override");
        return None;
    }

    let started_at = now_ts();
    let Some(portfolio) = load_current_portfolio_snapshot(config, state, octobot).await else {
        warn!("trading: discovery review skipped because portfolio is unavailable");
        state
            .log_warn(
                "discovery",
                "Portfolio unavailable; discovery review skipped",
            )
            .await;
        return None;
    };

    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;
    let asset_exclusions = refresh_asset_exclusions(config, state, venue_assets).await;
    let (sampled_snapshots, universe_source, universe_filter) = fetch_discovery_snapshots(
        config,
        octobot,
        venue_tickers,
        &portfolio,
        &target_exchanges,
        &target_currencies,
        &asset_exclusions,
    )
    .await;
    let required_portfolio_snapshots = octobot
        .get_market_snapshots_for_targets(&portfolio_snapshot_targets(
            &portfolio,
            &target_exchanges,
        ))
        .await;
    let mut snapshots = merge_market_snapshots(sampled_snapshots, required_portfolio_snapshots);
    report_price_gaps(state, octobot, "Discovery", started_at).await;
    let venue_statistics = enrich_with_venue_statistics(venue_tickers, &mut snapshots).await;
    resolve_trade_markouts(state, &snapshots, config).await;
    let historical_features =
        persisted_market_history(state, market_data_lake, &snapshots, "Discovery cycle").await;
    if snapshots.is_empty() {
        state
            .log_warn(
                "discovery",
                "No market snapshots available for discovery review",
            )
            .await;
        return None;
    }
    let market_regime = compute_market_regime_contagion(&snapshots);

    // A balance below the executable buy floor is still a meaningful
    // discovery candidate: Gail may decide to top it up after evaluating the
    // same market evidence used for a new portfolio entry.
    let dust_investment_threshold_usd = effective_micro_trade_floor_usd(state, config).await;
    // Held excluded assets and rolling-scan rows reach this set without the
    // ranking's filter; the candidate selection applies it again.
    let excluded_markets = count_unbuyable_markets(&snapshots, &asset_exclusions);
    let mut candidates = select_non_portfolio_candidates_with_evidence(
        &snapshots,
        &portfolio,
        config.token_discovery_candidate_pool_size,
        dust_investment_threshold_usd,
        &historical_features,
        &asset_exclusions,
    );
    // Assets the regime overlay has off cannot be bought, so they are not
    // worth an advisory round.
    let overlay_off = regime_overlay::overlay_off_assets(config, state).await;
    if !overlay_off.is_empty() {
        let before = candidates.len();
        candidates.retain(|snapshot| {
            symbol_base_asset(&snapshot.symbol)
                .is_none_or(|asset| !overlay_off.contains(&asset.to_ascii_uppercase()))
        });
        if candidates.len() < before {
            state
                .log_info(
                    "discovery",
                    format!(
                        "Regime overlay excluded {} discovery candidate(s) whose trend is off",
                        before - candidates.len()
                    ),
                )
                .await;
        }
    }
    if candidates.is_empty() {
        state
            .log(
                "info",
                "discovery",
                "No non-portfolio candidates available for discovery review",
                json!({
                    "universe_source": universe_source,
                    "universe_filter": universe_filter,
                    "excluded_markets": excluded_markets,
                    "asset_exclusions": asset_exclusions.summary(),
                }),
            )
            .await;
        return None;
    }

    let mut evaluated = evaluate_symbol_candidates_parallel(
        config,
        state,
        services,
        &portfolio,
        &candidates,
        false,
        &historical_features,
        &market_regime,
    )
    .await;
    evaluated.sort_by(|left, right| {
        left.scorecard
            .composite_score
            .partial_cmp(&right.scorecard.composite_score)
            .unwrap_or(Ordering::Equal)
            .reverse()
    });

    let scorecards = evaluated
        .iter()
        .map(|entry| entry.scorecard.clone())
        .collect::<Vec<_>>();
    let dust_top_ups = scorecards.iter().filter(|entry| entry.in_portfolio).count();
    state
        .log(
            "info",
            "discovery",
            format!(
                "Scored {} discovery candidates ({} not held, {} dust top-ups); top composite={:.3}; top market opportunity={:.3}",
                scorecards.len(),
                scorecards.len() - dust_top_ups,
                dust_top_ups,
                scorecards
                    .first()
                    .map(|entry| entry.composite_score)
                    .unwrap_or(0.0),
                scorecards
                    .iter()
                    .map(|entry| entry.market_opportunity_score)
                    .max_by(f64::total_cmp)
                    .unwrap_or(0.0)
            ),
            json!({
                "universe_source": universe_source,
                "universe_filter": universe_filter,
                "excluded_markets": excluded_markets,
                "asset_exclusions": asset_exclusions.summary(),
                "venue_statistics": venue_statistics,
                "scorecards": scorecards,
            }),
        )
        .await;

    let selected = evaluated
        .iter()
        .filter(|entry| {
            matches!(
                entry.decision.action,
                TradeAction::Buy | TradeAction::StrongBuy
            )
        })
        .max_by(|left, right| {
            left.scorecard
                .composite_score
                .partial_cmp(&right.scorecard.composite_score)
                .unwrap_or(Ordering::Equal)
        })
        .map(|entry| (entry.decision.clone(), entry.scorecard.clone()));

    let Some((decision, scorecard)) = selected else {
        state
            .log_info(
                "discovery",
                "No buy-qualified non-portfolio candidate from discovery review",
            )
            .await;
        return None;
    };

    if scorecard.composite_score < config.token_discovery_min_composite_score {
        state
            .log_info(
                "discovery",
                format!(
                    "Discovery top candidate {} below threshold ({:.3} < {:.3})",
                    scorecard.symbol,
                    scorecard.composite_score,
                    config.token_discovery_min_composite_score
                ),
            )
            .await;
        return None;
    }

    if let Some(reason) =
        regime_overlay::buy_block_reason(config, state, venue_candles, &decision).await
    {
        state
            .log(
                "info",
                "discovery",
                format!(
                    "Discovery top candidate {} blocked: {reason}",
                    scorecard.symbol
                ),
                json!({ "scorecard": scorecard }),
            )
            .await;
        return None;
    }

    info!(
        "trading: discovery selected {} (score {:.3}) for automatic entry",
        scorecard.symbol, scorecard.composite_score
    );
    state
        .log(
            "info",
            "discovery",
            format!(
                "Read-only discovery plan selected {} (score {:.3}); execution checks remain pending",
                scorecard.symbol, scorecard.composite_score
            ),
            json!({ "scorecard": scorecard }),
        )
        .await;
    Some(decision)
}

/// Pruning review: staged regime-overlay exits and re-entries, plus (when
/// `signal_review` is set and signal pruning is enabled) the advisory-scored
/// sell of the most bearish held symbol.
///
/// Overlay exits do not need a bearish composite score: the trend rule alone
/// decides them, and their size is staged by `exit_order_max_usd`. The overlay
/// is planned after the advisory round so its prices and timestamps are fresh
/// when the plan returns to the execution owner. A held symbol the overlay is
/// exiting is left out of the advisory round.
async fn plan_portfolio_pruning_cycle(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    signal_review: bool,
) -> Vec<TradeDecision> {
    let octobot = services.octobot;
    let override_pending = state.0.lock().await.pending_override.is_some();
    if override_pending {
        debug!("trading: pruning review skipped due to pending operator override");
        return Vec::new();
    }
    // Pruning sells, but a regime-overlay re-entry it plans is a buy; keep
    // the execution gate's exclusions current.
    refresh_asset_exclusions(config, state, services.venue_assets).await;
    let mut decisions = Vec::new();
    if signal_review && config.portfolio_pruning_enabled {
        let overlay_managed = regime_overlay::overlay_managed_assets(config, state).await;
        decisions.extend(plan_signal_pruning(config, state, services, &overlay_managed).await);
    }
    if config.quantitative.regime_overlay.enabled {
        // Asked before the holdings, so that it is never newer than they are.
        let holdings_reading = state.0.lock().await.order_hold.reading();
        let Some(portfolio) = load_current_portfolio_snapshot(config, state, octobot).await else {
            return decisions;
        };
        let mut overlay = regime_overlay::plan_decisions(config, state, octobot, &portfolio).await;
        for planned in &mut overlay {
            planned.holdings_reading = holdings_reading;
        }
        // The overlay owns the exit of an `off` asset; never sell it twice.
        decisions.retain(|decision| {
            !overlay.iter().any(|planned| {
                planned.symbol.eq_ignore_ascii_case(&decision.symbol)
                    && trade_action_side(&planned.action) == trade_action_side(&decision.action)
            })
        });
        decisions.splice(0..0, overlay);
    }
    decisions
}

/// Advisory-scored pruning: sell the most bearish held symbol when its
/// composite score clears `portfolio_pruning_min_composite_score`.
async fn plan_signal_pruning(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    overlay_managed: &HashSet<String>,
) -> Option<TradeDecision> {
    let MaintenanceServices {
        octobot,
        venue_tickers,
        market_data_lake,
        ..
    } = services;

    let started_at = now_ts();
    let Some(portfolio) = load_current_portfolio_snapshot(config, state, octobot).await else {
        warn!("trading: pruning review skipped because portfolio is unavailable");
        state
            .log_warn("pruning", "Portfolio unavailable; pruning review skipped")
            .await;
        return None;
    };

    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;
    let sampled_snapshots = octobot
        .get_all_market_snapshots(
            &target_exchanges,
            &target_currencies,
            config.token_discovery_snapshot_limit,
        )
        .await;
    let required_portfolio_snapshots = octobot
        .get_market_snapshots_for_targets(&portfolio_snapshot_targets(
            &portfolio,
            &target_exchanges,
        ))
        .await;
    let mut snapshots = merge_market_snapshots(sampled_snapshots, required_portfolio_snapshots);
    report_price_gaps(state, octobot, "Portfolio pruning", started_at).await;
    let venue_statistics = enrich_with_venue_statistics(venue_tickers, &mut snapshots).await;
    resolve_trade_markouts(state, &snapshots, config).await;
    let historical_features =
        persisted_market_history(state, market_data_lake, &snapshots, "Pruning cycle").await;
    if snapshots.is_empty() {
        state
            .log_warn(
                "pruning",
                "No market snapshots available for pruning review",
            )
            .await;
        return None;
    }
    let market_regime = compute_market_regime_contagion(&snapshots);

    let candidates = select_portfolio_pruning_candidates(
        &snapshots,
        &portfolio,
        config.portfolio_pruning_min_holding_usd,
        config.portfolio_pruning_candidate_pool_size,
        config.portfolio_pruning_include_dust,
        overlay_managed,
    );
    if candidates.is_empty() {
        state
            .log_info("pruning", "No held symbols eligible for pruning review")
            .await;
        return None;
    }

    let mut evaluated = evaluate_symbol_candidates_parallel(
        config,
        state,
        services,
        &portfolio,
        &candidates,
        true,
        &historical_features,
        &market_regime,
    )
    .await;
    evaluated.sort_by(|left, right| {
        left.scorecard
            .composite_score
            .partial_cmp(&right.scorecard.composite_score)
            .unwrap_or(Ordering::Equal)
    });

    let scorecards = evaluated
        .iter()
        .map(|entry| entry.scorecard.clone())
        .collect::<Vec<_>>();
    state
        .log(
            "info",
            "pruning",
            format!(
                "Scored {} held symbols for pruning; strongest bearish composite={:.3}",
                scorecards.len(),
                scorecards
                    .first()
                    .map(|entry| (-entry.composite_score).max(0.0))
                    .unwrap_or(0.0)
            ),
            json!({
                "venue_statistics": venue_statistics,
                "scorecards": scorecards,
            }),
        )
        .await;

    let selected = evaluated
        .iter()
        .filter(|entry| {
            matches!(
                entry.decision.action,
                TradeAction::Sell | TradeAction::StrongSell
            )
        })
        .max_by(|left, right| {
            let left_score = (-left.scorecard.composite_score).max(0.0);
            let right_score = (-right.scorecard.composite_score).max(0.0);
            left_score
                .partial_cmp(&right_score)
                .unwrap_or(Ordering::Equal)
        })
        .map(|entry| (entry.decision.clone(), entry.scorecard.clone()));

    let Some((mut decision, scorecard)) = selected else {
        state
            .log_info(
                "pruning",
                "No sell-qualified held symbol from pruning review",
            )
            .await;
        return None;
    };

    let bearish_score = (-scorecard.composite_score).max(0.0);
    if bearish_score < config.portfolio_pruning_min_composite_score {
        state
            .log_info(
                "pruning",
                format!(
                    "Pruning top candidate {} below threshold ({:.3} < {:.3})",
                    scorecard.symbol, bearish_score, config.portfolio_pruning_min_composite_score
                ),
            )
            .await;
        return None;
    }

    sell_all_of_it(&mut decision, &portfolio, &snapshots);

    info!(
        "trading: pruning selected {} (bearish score {:.3}) for automatic selloff",
        scorecard.symbol, bearish_score
    );
    state
        .log(
            "info",
            "pruning",
            format!(
                "Read-only pruning plan selected {} (bearish score {:.3}); execution checks remain pending",
                scorecard.symbol, bearish_score
            ),
            json!({ "scorecard": scorecard, "amount_usd": decision.amount_usd }),
        )
        .await;
    Some(decision)
}

/// Size a pruning sell, which exits the holding. `false` if its value is unknown.
fn sell_all_of_it(
    decision: &mut TradeDecision,
    portfolio: &OctobotPortfolio,
    snapshots: &[MarketSnapshot],
) -> bool {
    let Some(value_usd) = held_value_usd(portfolio, snapshots, decision) else {
        return false;
    };
    let balance =
        symbol_base_asset(&decision.symbol).and_then(|asset| portfolio.currencies.get(asset));
    decision.amount_usd = value_usd.max(0.01);
    decision.sized_at = balance.map(|balance| value_usd / balance.free);
    true
}

/// What the decision's coin is worth in the portfolio.
fn held_value_usd(
    portfolio: &OctobotPortfolio,
    snapshots: &[MarketSnapshot],
    decision: &TradeDecision,
) -> Option<f64> {
    holding_value_usd_for_symbol(portfolio, &decision.symbol)
        .or_else(|| {
            snapshots
                .iter()
                .find(|snapshot| {
                    snapshot.exchange.eq_ignore_ascii_case(&decision.exchange)
                        && snapshot.symbol.eq_ignore_ascii_case(&decision.symbol)
                })
                .and_then(|snapshot| sellable_value_usd_for_snapshot(portfolio, snapshot))
        })
        .filter(|value| value.is_finite() && *value > 0.0)
}

async fn load_current_portfolio_snapshot(
    config: &TradingConfig,
    state: &SharedTradingState,
    octobot: &OctobotClient,
) -> Option<OctobotPortfolio> {
    if let Some(cached) = {
        let s = state.0.lock().await;
        s.current_portfolio.clone()
    } {
        return Some(cached);
    }
    match holdings::read(octobot, state, config).await {
        Ok(portfolio) => Some(portfolio),
        Err(err) => {
            warn!(
                "trading: failed to refresh portfolio for discovery/pruning review: {}",
                err
            );
            None
        }
    }
}

/// One coin of a review, and what its advice is judged on.
#[derive(Clone, Copy)]
struct SymbolUnderReview<'a> {
    snapshot: &'a MarketSnapshot,
    in_portfolio: bool,
    features: Option<&'a MarketHistoricalFeatures>,
    portfolio: &'a OctobotPortfolio,
    market_regime: Option<&'a MarketRegimeContagion>,
}

async fn evaluate_symbol_candidate(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    symbol: SymbolUnderReview<'_>,
) -> EvaluatedSymbol {
    let round = if quant_leads(config, state).await {
        None
    } else {
        let research = services
            .refiner
            .research_with_site_hints_best_effort(
                &config.research_index_name,
                &build_research_query(config, Some(symbol.snapshot)),
                &config.research_site_hints,
                config.research_top_k,
                config.research_max_parallel_queries,
            )
            .await;
        let round = services
            .advisor
            .consult_all(
                std::slice::from_ref(symbol.snapshot),
                &historical_features_map(symbol.snapshot, symbol.features),
                &research,
                symbol.portfolio,
                config.max_parallel_advisors,
            )
            .await;
        Some(round)
    };
    let regime_tags = state.0.lock().await.evidence.regime_tags.clone();
    judge_symbol(config, state, services, symbol, round, &regime_tags).await
}

/// Whether the quant strategy decides. No advisor is asked then.
async fn quant_leads(config: &TradingConfig, state: &SharedTradingState) -> bool {
    config.quant_shadow_enabled && state.0.lock().await.quant_migration.is_primary()
}

/// Judge the advisors' `round` about one coin: the same rules for a review and
/// for the second round about its choice. Without a round the quant strategy
/// decides.
async fn judge_symbol(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    symbol: SymbolUnderReview<'_>,
    round: Option<advisor::AiConsensus>,
    regime_tags: &RegimeTags,
) -> EvaluatedSymbol {
    let MaintenanceServices {
        fuzzy_engine,
        advisor,
        decision_engine,
        ..
    } = services;
    let SymbolUnderReview {
        snapshot,
        in_portfolio,
        features: historical_features,
        portfolio,
        market_regime,
    } = symbol;
    let quant_primary = round.is_none();
    let consensus = if let Some(round) = round {
        // As in the evaluation cycle: a buy naming an excluded asset (this
        // candidate is never one, but an adviser may name another) is a hold.
        let exclusions = current_asset_exclusions(state, config).await;
        let (consensus, rejected) = advisor::neutralise_excluded_buy_targets(round, |target| {
            exclusions.target_block_reason(target)
        });
        if !rejected.is_empty() {
            state
                .log(
                    "warn",
                    if in_portfolio { "pruning" } else { "discovery" },
                    format!(
                        "Rejected {} adviser buy recommendation(s) for {} naming an asset Gail must not buy",
                        rejected.len(),
                        snapshot.symbol
                    ),
                    json!({ "rejected_targets": rejected }),
                )
                .await;
        }
        // The prompt lists one market, but an advisor may still name another.
        advisor::advice_for_coin(&consensus, |hint| names_coin(hint, &snapshot.symbol)).0
    } else {
        let parameters = {
            let current = state.0.lock().await;
            current.quant_migration.active_parameters().clone()
        };
        evaluate_quant_symbol(&parameters, snapshot, historical_features).as_consensus()
    };
    let gate = {
        let verdict = judge_advisor_risk(
            config,
            state,
            &consensus,
            Some(snapshot),
            &historical_features_map(snapshot, historical_features),
            regime_tags,
            portfolio,
            quant_primary,
        )
        .await;
        let blocked = degraded_live_execution_reason(&consensus, config, &verdict);
        GateRecord::new(&verdict, blocked)
    };
    let fuzzy_inputs = compute_fuzzy_inputs(
        Some(snapshot),
        historical_features,
        &consensus,
        &refiner::ResearchContext::empty(String::new()),
        portfolio,
        market_regime,
        config,
    );
    let fuzzy = fuzzy_engine.evaluate(&fuzzy_inputs);
    let mut decision = {
        let s = state.0.lock().await;
        TradeDecision {
            holdings: portfolio.gaps.mark(),
            ..decision_engine.decide_market(&fuzzy, &consensus, Some(snapshot), &s, config)
        }
    };
    if !quant_primary {
        let (checked, stopped) = only_for_a_named_coin(decision, &consensus);
        decision = checked;
        if let Some(reason) = stopped {
            let category = if in_portfolio { "pruning" } else { "discovery" };
            state.log_warn(category, reason).await;
        }
    }
    let (elm_features, elm_feature_time) = quant_net_edge_features(snapshot, historical_features);
    let elm_schema = quant_net_edge_feature_schema();
    let decision_id = Uuid::new_v4().to_string();
    if let Some(advisory) = advisor
        .elm_advisory(
            &decision_id,
            "quant_net_edge",
            &elm_schema,
            &elm_features,
            elm_feature_time,
            "bps",
            Some(decision.action.to_string().as_str()),
        )
        .await
    {
        let baseline_edge = decision.economics.expected_net_edge_bps;
        let bounded_edge = apply_elm_edge_veto(
            baseline_edge,
            advisory.proposal,
            advisory.uncertainty,
            advisory.influence_cap,
        );
        let model_veto = advisory.applied
            && bounded_edge + f64::EPSILON < decision.economics.required_net_edge_bps
            && matches!(
                decision.action,
                TradeAction::Buy
                    | TradeAction::StrongBuy
                    | TradeAction::Sell
                    | TradeAction::StrongSell
            );
        if model_veto {
            decision.action = TradeAction::Hold;
            decision.amount_usd = 0.0;
            decision.confidence = 0.0;
            decision.rationale = format!(
                "ELM net-edge advisory withheld this candidate within the existing minimum-edge gate; {}",
                decision.rationale
            );
        }
        tracing::info!(
            decision_id,
            task = %advisory.task_id,
            model_digest = ?advisory.model_digest,
            proposal_bps = ?advisory.proposal,
            residual_radius_bps = ?advisory.uncertainty,
            influence_cap = advisory.influence_cap,
            applied = advisory.applied,
            vetoed = model_veto,
            reason = ?advisory.reason,
            elapsed_ms = advisory.elapsed_ms,
            "ELM quant/trading advisory evaluated"
        );
    }
    let composite_score = composite_symbol_score(snapshot, &decision);
    let market_opportunity_score = market_evidence_score(
        snapshot,
        historical_features,
        if decision_is_actionable(&decision.action) {
            action_direction_multiplier(&decision.action)
        } else {
            0.0
        },
    );
    let composite_score_reason = composite_score_reason(composite_score, &decision.action);
    let scorecard = SymbolScorecard {
        at: now_ts(),
        exchange: snapshot.exchange.clone(),
        symbol: snapshot.symbol.clone(),
        in_portfolio,
        market_score: market_score(snapshot),
        market_opportunity_score,
        price_change_pct_24h: snapshot.price_change_pct_24h,
        quote_volume_24h: snapshot.quote_volume_24h(),
        base_volume_24h: snapshot.volume_24h,
        history_span_hours: historical_features
            .and_then(|feature| feature.span_seconds)
            .map(|seconds| seconds / 3_600.0),
        history_momentum_short_pct: historical_features
            .and_then(|feature| feature.momentum_short_pct),
        history_momentum_mid_pct: historical_features.and_then(|feature| feature.momentum_mid_pct),
        history_momentum_long_pct: historical_features
            .and_then(|feature| feature.momentum_long_pct),
        history_volatility_pct: historical_features.and_then(|feature| feature.volatility_pct),
        history_drawdown_pct: historical_features.and_then(|feature| feature.drawdown_pct),
        history_volume_ratio_short_long: historical_features
            .and_then(|feature| feature.volume_ratio_short_long),
        ai_signal: consensus.signal,
        ai_confidence: consensus.confidence,
        fuzzy_signal: fuzzy.signal,
        fuzzy_confidence: fuzzy.confidence,
        blended_signal: decision.blended_signal,
        blended_confidence: decision.confidence,
        action: decision.action.to_string(),
        composite_score,
        composite_score_reason,
        amount_usd: decision.amount_usd,
        rationale: truncate_message(&decision.rationale, 220),
    };
    EvaluatedSymbol {
        decision,
        scorecard,
        gate,
    }
}

fn quant_net_edge_features(
    snapshot: &MarketSnapshot,
    historical: Option<&MarketHistoricalFeatures>,
) -> (Vec<f64>, u64) {
    quant_net_edge_features_at(snapshot, historical, now_ts())
}

/// The `quant_net_edge` feature vector as it would have been computed at
/// `now` (the ELM dataset builder replays past decisions with it).
pub(crate) fn quant_net_edge_features_at(
    snapshot: &MarketSnapshot,
    historical: Option<&MarketHistoricalFeatures>,
    now: f64,
) -> (Vec<f64>, u64) {
    let mut values = Vec::with_capacity(33);
    push_optional_feature(&mut values, snapshot.price_change_pct_1h, |value| value);
    push_optional_feature(&mut values, snapshot.price_change_pct_24h, |value| value);
    // Declared unit `log_usd`: quote volume. Base volume made BTC (4,868)
    // look less liquid than SHIB (85 billion) in schema v1.
    push_optional_feature(&mut values, snapshot.quote_volume_24h(), |value| {
        value.ln_1p()
    });
    push_optional_feature(&mut values, snapshot.volume_change_pct, |value| value);
    push_optional_feature(&mut values, snapshot.spread_bps(), |value| value);
    if let Some(features) = historical {
        push_optional_feature(&mut values, features.momentum_short_pct, |value| value);
        push_optional_feature(&mut values, features.momentum_mid_pct, |value| value);
        push_optional_feature(&mut values, features.momentum_long_pct, |value| value);
        push_optional_feature(&mut values, features.volatility_pct, |value| value);
        push_optional_feature(&mut values, features.drawdown_pct, |value| value);
        push_optional_feature(&mut values, features.volume_ratio_short_long, |value| value);
        values.push(features.samples as f64);
        push_optional_feature(&mut values, features.freshness_seconds, |value| value);
    } else {
        for _ in 0..6 {
            push_optional_feature(&mut values, None, |value| value);
        }
        values.push(0.0);
        push_optional_feature(&mut values, None, |value| value);
    }
    push_optional_feature(
        &mut values,
        snapshot
            .microstructure
            .bid_depth_usd
            .filter(|value| *value >= 0.0),
        |value| value.max(0.0).ln_1p(),
    );
    push_optional_feature(
        &mut values,
        snapshot
            .microstructure
            .ask_depth_usd
            .filter(|value| *value >= 0.0),
        |value| value.max(0.0).ln_1p(),
    );
    push_optional_feature(
        &mut values,
        snapshot.microstructure.order_flow_imbalance,
        |value| value,
    );
    values.push((now - snapshot.fetched_at).max(0.0));
    values.push(snapshot.price.max(f64::MIN_POSITIVE).ln());
    let mut feature_time = snapshot.fetched_at.max(0.0) as u64;
    if let Some(last_ts) = historical
        .and_then(|item| item.last_ts)
        .filter(|value| value.is_finite() && *value >= 0.0)
    {
        feature_time = feature_time.min(last_ts as u64);
    }
    (values, feature_time)
}

fn push_optional_feature(
    values: &mut Vec<f64>,
    value: Option<f64>,
    transform: impl FnOnce(f64) -> f64,
) {
    let transformed = value
        .filter(|item| item.is_finite())
        .map(transform)
        .filter(|item| item.is_finite());
    values.push(transformed.unwrap_or_default());
    values.push(f64::from(transformed.is_none()));
}

pub(crate) fn quant_net_edge_feature_schema() -> crate::elm_config::FeatureSchema {
    crate::elm_config::FeatureSchema {
        // v2: `log_volume_24h` carries quote (USD) volume as its unit always
        // declared. v1 vectors held base-asset volume and must not be mixed
        // with v2 vectors in training or matched to a v1 model.
        id: "gail-quant-net-edge:v2".into(),
        version: 2,
        names: vec![
            "price_change_1h_pct",
            "price_change_1h_missing",
            "price_change_24h_pct",
            "price_change_24h_missing",
            "log_volume_24h",
            "volume_24h_missing",
            "volume_change_pct",
            "volume_change_missing",
            "spread_bps",
            "spread_missing",
            "momentum_short_pct",
            "momentum_short_missing",
            "momentum_mid_pct",
            "momentum_mid_missing",
            "momentum_long_pct",
            "momentum_long_missing",
            "volatility_pct",
            "volatility_missing",
            "drawdown_pct",
            "drawdown_missing",
            "volume_ratio_short_long",
            "volume_ratio_missing",
            "historical_samples",
            "historical_freshness_seconds",
            "historical_freshness_missing",
            "log_bid_depth_usd",
            "bid_depth_missing",
            "log_ask_depth_usd",
            "ask_depth_missing",
            "order_flow_imbalance",
            "order_flow_missing",
            "snapshot_age_seconds",
            "log_price_usd",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        units: vec![
            "percent",
            "boolean",
            "percent",
            "boolean",
            "log_usd",
            "boolean",
            "percent",
            "boolean",
            "bps",
            "boolean",
            "percent",
            "boolean",
            "percent",
            "boolean",
            "percent",
            "boolean",
            "percent",
            "boolean",
            "percent",
            "boolean",
            "ratio",
            "boolean",
            "samples",
            "seconds",
            "boolean",
            "log_usd",
            "boolean",
            "log_usd",
            "boolean",
            "ratio",
            "boolean",
            "seconds",
            "log_usd_per_unit",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
    }
}

fn apply_elm_edge_veto(
    baseline_edge_bps: f64,
    predicted_edge_bps: Option<f64>,
    residual_radius_bps: Option<f64>,
    influence_cap: f64,
) -> f64 {
    let Some((prediction, uncertainty)) =
        predicted_edge_bps
            .zip(residual_radius_bps)
            .filter(|(prediction, uncertainty)| {
                prediction.is_finite() && uncertainty.is_finite() && *uncertainty >= 0.0
            })
    else {
        return baseline_edge_bps;
    };
    if !baseline_edge_bps.is_finite() || !influence_cap.is_finite() {
        return baseline_edge_bps;
    }
    let conservative_prediction = prediction - uncertainty;
    baseline_edge_bps
        + (conservative_prediction - baseline_edge_bps).min(0.0) * influence_cap.clamp(0.0, 1.0)
}

/// Evaluate discovery/pruning candidates with bounded outer parallelism.
///
/// A symbol evaluation performs independent Refiner and advisor I/O, making it
/// safe to overlap. `buffer_unordered` avoids head-of-line blocking while the
/// configured bound prevents `symbols × advisors` from becoming an unbounded
/// request burst. Ordering is restored later by explicit score sorting.
#[allow(clippy::too_many_arguments)]
async fn evaluate_symbol_candidates_parallel(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    portfolio: &OctobotPortfolio,
    candidates: &[MarketSnapshot],
    in_portfolio: bool,
    historical_features: &HashMap<String, MarketHistoricalFeatures>,
    market_regime: &MarketRegimeContagion,
) -> Vec<EvaluatedSymbol> {
    stream::iter(candidates.iter().cloned())
        .map(|snapshot| async move {
            let symbol = SymbolUnderReview {
                snapshot: &snapshot,
                in_portfolio: in_portfolio || snapshot_in_portfolio(&snapshot, portfolio),
                features: historical_features
                    .get(&market_feature_key(&snapshot.exchange, &snapshot.symbol)),
                portfolio,
                market_regime: Some(market_regime),
            };
            evaluate_symbol_candidate(config, state, services, symbol).await
        })
        .buffer_unordered(config.max_parallel_symbol_evaluations.max(1))
        .collect()
        .await
}

fn historical_features_map(
    snapshot: &MarketSnapshot,
    features: Option<&MarketHistoricalFeatures>,
) -> HashMap<String, MarketHistoricalFeatures> {
    let mut map = HashMap::new();
    if let Some(features) = features {
        map.insert(
            market_feature_key(&snapshot.exchange, &snapshot.symbol),
            features.clone(),
        );
    }
    map
}

fn listed_base_assets(snapshots: &[MarketSnapshot]) -> HashSet<String> {
    snapshots
        .iter()
        .filter_map(|snapshot| symbol_base_asset(&snapshot.symbol))
        .map(str::to_ascii_uppercase)
        .collect()
}

/// Whether discovery may buy this market: priced against a stablecoin, not an
/// excluded asset, and not held beyond dust, as far as the holdings are known.
fn is_discovery_candidate(
    snapshot: &MarketSnapshot,
    portfolio: &OctobotPortfolio,
    dust_investment_threshold_usd: f64,
    listed_bases: &HashSet<String>,
    exclusions: &AssetExclusions,
) -> bool {
    snapshot_is_usable(snapshot)
        && snapshot_has_stable_quote(snapshot)
        && symbol_base_asset(&snapshot.symbol).is_some_and(|base| {
            is_discoverable_base_asset(&snapshot.exchange, base, listed_bases, exclusions)
        })
        && symbol_base_asset(&snapshot.symbol)
            .is_some_and(|base| portfolio.gaps.purchase_block(base).is_none())
        && !held_beyond_dust(snapshot, portfolio, dust_investment_threshold_usd)
}

/// Whether the coin is held and not known to be worth less than `dust_usd`.
fn held_beyond_dust(
    snapshot: &MarketSnapshot,
    portfolio: &OctobotPortfolio,
    dust_usd: f64,
) -> bool {
    snapshot_in_portfolio(snapshot, portfolio)
        && !sellable_value_usd_for_snapshot(portfolio, snapshot)
            .is_some_and(|value| value.is_finite() && value > 0.0 && value < dust_usd.max(0.01))
}

/// Choose discovery's scoring pool.
///
/// Markets Gail does not hold come first. A held balance below the executable
/// buy floor (dust) stays eligible so Gail can top it up, but only for slots
/// no unheld market fills. Every holding is merged into the snapshot set, and
/// its stored history would outrank newcomers that have no statistics.
fn select_non_portfolio_candidates_with_evidence(
    snapshots: &[MarketSnapshot],
    portfolio: &OctobotPortfolio,
    pool_size: usize,
    dust_investment_threshold_usd: f64,
    historical_features: &HashMap<String, MarketHistoricalFeatures>,
    exclusions: &AssetExclusions,
) -> Vec<MarketSnapshot> {
    let listed_bases = listed_base_assets(snapshots);
    let mut ranked = snapshots
        .iter()
        .filter(|snapshot| {
            is_discovery_candidate(
                snapshot,
                portfolio,
                dust_investment_threshold_usd,
                &listed_bases,
                exclusions,
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        snapshot_in_portfolio(left, portfolio)
            .cmp(&snapshot_in_portfolio(right, portfolio))
            .then_with(|| {
                market_evidence_score(
                    right,
                    historical_features.get(&market_feature_key(&right.exchange, &right.symbol)),
                    0.0,
                )
                .total_cmp(&market_evidence_score(
                    left,
                    historical_features.get(&market_feature_key(&left.exchange, &left.symbol)),
                    0.0,
                ))
            })
            .then_with(|| market_score(right).total_cmp(&market_score(left)))
            .then_with(|| right.exchange.cmp(&left.exchange))
            .then_with(|| right.symbol.cmp(&left.symbol))
    });

    let mut seen_assets = HashSet::new();
    ranked
        .into_iter()
        .filter(|snapshot| {
            symbol_base_asset(&snapshot.symbol)
                .is_some_and(|asset| seen_assets.insert(asset.trim().to_ascii_uppercase()))
        })
        .take(pool_size.max(1))
        .collect()
}

fn select_portfolio_pruning_candidates(
    snapshots: &[MarketSnapshot],
    portfolio: &OctobotPortfolio,
    min_holding_usd: f64,
    pool_size: usize,
    include_dust: bool,
    excluded_assets: &HashSet<String>,
) -> Vec<MarketSnapshot> {
    let held_assets = portfolio
        .currencies
        .iter()
        .filter(|(asset, balance)| {
            !is_stablecoin(asset)
                && !excluded_assets.contains(&asset.to_ascii_uppercase())
                && (balance.free > 0.0 || balance.total > 0.0)
                && (include_dust
                    || balance
                        .value_usd
                        .is_some_and(|value| value.is_finite() && value >= min_holding_usd))
        })
        .map(|(asset, _)| asset.to_ascii_uppercase())
        .collect::<HashSet<_>>();

    let mut selected = held_assets
        .into_iter()
        .filter_map(|asset| preferred_snapshot_for_asset(snapshots, &asset))
        .collect::<Vec<_>>();
    selected.sort_by(|left, right| {
        market_score(right)
            .partial_cmp(&market_score(left))
            .unwrap_or(Ordering::Equal)
    });
    selected.truncate(pool_size.max(1));
    selected
}

fn preferred_snapshot_for_asset(
    snapshots: &[MarketSnapshot],
    asset: &str,
) -> Option<MarketSnapshot> {
    preferred_snapshot_for_asset_ref(snapshots, asset).cloned()
}

fn preferred_snapshot_for_asset_ref<'a>(
    snapshots: &'a [MarketSnapshot],
    asset: &str,
) -> Option<&'a MarketSnapshot> {
    snapshots
        .iter()
        .filter(|snapshot| snapshot.price.is_finite() && snapshot.price > 0.0)
        .filter(|snapshot| snapshot_has_stable_quote(snapshot))
        .filter(|snapshot| {
            symbol_base_asset(&snapshot.symbol).is_some_and(|base| base.eq_ignore_ascii_case(asset))
        })
        .max_by(|left, right| {
            let left_quote = quote_priority(symbol_quote_asset(&left.symbol).unwrap_or_default());
            let right_quote = quote_priority(symbol_quote_asset(&right.symbol).unwrap_or_default());
            left_quote.cmp(&right_quote).then_with(|| {
                market_score(left)
                    .partial_cmp(&market_score(right))
                    .unwrap_or(Ordering::Equal)
            })
        })
}

fn snapshot_has_stable_quote(snapshot: &MarketSnapshot) -> bool {
    symbol_quote_asset(&snapshot.symbol).is_some_and(is_stablecoin)
}

fn snapshot_in_portfolio(snapshot: &MarketSnapshot, portfolio: &OctobotPortfolio) -> bool {
    let Some(base_asset) = symbol_base_asset(&snapshot.symbol) else {
        return false;
    };
    portfolio.currencies.get(base_asset).is_some_and(|balance| {
        balance.free.is_finite()
            && balance.total.is_finite()
            && (balance.free > 0.0 || balance.total > 0.0)
    })
}

fn portfolio_snapshot_targets(
    portfolio: &OctobotPortfolio,
    target_exchanges: &[String],
) -> Vec<(String, String)> {
    let mut targets = Vec::new();
    let mut seen = HashSet::new();
    let add_target = |targets: &mut Vec<(String, String)>,
                      seen: &mut HashSet<String>,
                      exchange: &str,
                      asset: &str| {
        if is_stablecoin(asset) || asset.trim().is_empty() {
            return;
        }
        let symbol = format!("{}/USDT", asset.trim().to_ascii_uppercase());
        let key = format!("{}|{}", exchange.to_ascii_lowercase(), symbol);
        if seen.insert(key) {
            targets.push((exchange.to_string(), symbol));
        }
    };

    for (exchange, balances) in &portfolio.exchange_currencies {
        if !target_exchanges.is_empty()
            && !target_exchanges
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(exchange))
        {
            continue;
        }
        for (asset, balance) in balances {
            if balance.free.is_finite()
                && balance.total.is_finite()
                && (balance.free > 0.0 || balance.total > 0.0)
            {
                add_target(&mut targets, &mut seen, exchange, asset);
            }
        }
    }

    // Older OctoBot API shapes may not include exchange-scoped holdings. In
    // that case, ask each configured venue for the stable-quote market so
    // dust can still be valued and reviewed.
    if targets.is_empty() && !target_exchanges.is_empty() {
        for exchange in target_exchanges {
            for (asset, balance) in &portfolio.currencies {
                if balance.free.is_finite()
                    && balance.total.is_finite()
                    && (balance.free > 0.0 || balance.total > 0.0)
                {
                    add_target(&mut targets, &mut seen, exchange, asset);
                }
            }
        }
    }
    targets
}

fn merge_market_snapshots(
    sampled: Vec<MarketSnapshot>,
    required: Vec<MarketSnapshot>,
) -> Vec<MarketSnapshot> {
    let mut merged = HashMap::new();
    for snapshot in sampled.into_iter().chain(required) {
        let key = format!(
            "{}|{}",
            snapshot.exchange.to_ascii_lowercase(),
            snapshot.symbol.to_ascii_uppercase()
        );
        merged.insert(key, snapshot);
    }
    merged.into_values().collect()
}

fn holding_value_usd_for_symbol(portfolio: &OctobotPortfolio, symbol: &str) -> Option<f64> {
    let base_asset = symbol_base_asset(symbol)?;
    let balance = portfolio.currencies.get(base_asset)?;
    sellable_value_usd(balance.free, balance.total, balance.value_usd, None)
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn sellable_value_usd_for_snapshot(
    portfolio: &OctobotPortfolio,
    snapshot: &MarketSnapshot,
) -> Option<f64> {
    let base_asset = symbol_base_asset(&snapshot.symbol)?;
    let balance = portfolio.currencies.get(base_asset)?;
    sellable_value_usd(
        balance.free,
        balance.total,
        balance.value_usd,
        Some(snapshot.price),
    )
    .filter(|value| value.is_finite() && *value > 0.0)
}

fn snapshot_sellable_above_floor(
    snapshot: &MarketSnapshot,
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
) -> bool {
    let floor = min_sellable_usd.max(0.01);
    sellable_value_usd_for_snapshot(portfolio, snapshot)
        .is_some_and(|value| value + f64::EPSILON >= floor)
}

fn symbol_base_asset(symbol: &str) -> Option<&str> {
    symbol
        .split('/')
        .next()
        .map(str::trim)
        .filter(|asset| !asset.is_empty())
}

fn symbol_quote_asset(symbol: &str) -> Option<&str> {
    symbol
        .split('/')
        .nth(1)
        .map(str::trim)
        .filter(|asset| !asset.is_empty())
}

fn quote_priority(quote: &str) -> usize {
    if quote.eq_ignore_ascii_case("USDT") {
        5
    } else if quote.eq_ignore_ascii_case("USDC") {
        4
    } else if quote.eq_ignore_ascii_case("BUSD") {
        3
    } else if quote.eq_ignore_ascii_case("DAI") {
        2
    } else if quote.eq_ignore_ascii_case("USD") || quote.eq_ignore_ascii_case("EUR") {
        1
    } else {
        0
    }
}

fn action_direction_multiplier(action: &TradeAction) -> f64 {
    match action {
        TradeAction::StrongBuy => 1.15,
        TradeAction::Buy => 1.0,
        TradeAction::Hold | TradeAction::Cancel => 0.0,
        TradeAction::Sell => -1.0,
        TradeAction::StrongSell => -1.15,
    }
}

fn composite_symbol_score(snapshot: &MarketSnapshot, decision: &TradeDecision) -> f64 {
    let direction = action_direction_multiplier(&decision.action);
    if direction.abs() < f64::EPSILON {
        return 0.0;
    }
    let trend_strength = snapshot.price_change_pct_24h.unwrap_or(0.0).abs().min(25.0) / 25.0;
    let liquidity_strength = normalized_snapshot_liquidity(snapshot);
    let market_quality = (trend_strength * 0.6 + liquidity_strength * 0.4).clamp(0.0, 1.0);
    direction
        * decision.confidence.clamp(0.0, 1.0)
        * decision.blended_signal.abs().clamp(0.0, 1.0)
        * (0.7 + 0.3 * market_quality)
}

fn composite_score_reason(score: f64, action: &TradeAction) -> String {
    if score.abs() > f64::EPSILON {
        "actionable decision weighted by confidence, signal, trend and liquidity".to_string()
    } else if matches!(action, TradeAction::Hold) {
        "zero is expected: decision is hold; see market_opportunity_score for market evidence"
            .to_string()
    } else {
        "zero requires review: non-hold decision had no usable directional signal".to_string()
    }
}

fn truncate_message(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

async fn process_octobot_feedback(
    config: &TradingConfig,
    state: &SharedTradingState,
    octobot: &OctobotClient,
    logs: Vec<OctobotLogEntry>,
) {
    let schema = octobot.api_schema_snapshot().await;
    let recommended_min = schema.numeric_hints.get("micro_trade_min_usd").copied();

    let mut s = state.0.lock().await;
    for entry in logs.iter().filter(|entry| significant_octobot_log(entry)) {
        let fingerprint = octobot_log_fingerprint(entry);
        if s.remember_external_log(fingerprint) {
            s.log(
                log_level_for_external_entry(entry),
                "octobot_log",
                format!(
                    "OctoBot {} {}: {}",
                    entry.level, entry.source, entry.message
                ),
                json!(entry),
            );
        }
    }

    if let Some(min_usd) = recommended_min {
        apply_trade_floor_feedback(config, &mut s, min_usd);
    }
    s.api_schema = schema;
}

fn significant_octobot_log(entry: &OctobotLogEntry) -> bool {
    let level = entry.level.to_ascii_lowercase();
    level.contains("error")
        || level.contains("warn")
        || entry.message.contains("MissingMinimalExchangeTradeVolume")
        || entry.message.contains("ManagerToolCall")
        || entry.message.contains("nvidia upstream error")
}

fn log_level_for_external_entry(entry: &OctobotLogEntry) -> &'static str {
    if entry.level.eq_ignore_ascii_case("ERROR") {
        "error"
    } else if entry.level.to_ascii_lowercase().contains("warn") {
        "warn"
    } else {
        "info"
    }
}

fn octobot_log_fingerprint(entry: &OctobotLogEntry) -> String {
    format!(
        "{}|{}|{}|{}",
        entry.time.as_deref().unwrap_or_default(),
        entry.level,
        entry.source,
        entry.message.chars().take(300).collect::<String>()
    )
}

fn apply_trade_floor_feedback(
    config: &TradingConfig,
    state: &mut TradingState,
    recommended_min_usd: f64,
) {
    if !recommended_min_usd.is_finite() || recommended_min_usd <= 0.0 {
        return;
    }
    let target = recommended_min_usd
        .max(config.micro_trade_min_usd)
        .min(1_000_000.0);
    let current_min = state
        .config_overrides
        .as_ref()
        .and_then(|overrides| overrides.micro_trade_min_usd)
        .unwrap_or(config.micro_trade_min_usd);
    let current_max = state
        .config_overrides
        .as_ref()
        .and_then(|overrides| overrides.micro_trade_max_usd)
        .unwrap_or(config.micro_trade_max_usd);
    let changed_min = target > current_min + f64::EPSILON;
    let changed_max = current_max + f64::EPSILON < target;
    if changed_min || changed_max {
        let mut overrides = state.config_overrides.clone().unwrap_or_default();
        if changed_min {
            overrides.micro_trade_min_usd = Some(target);
        }
        if changed_max {
            overrides.micro_trade_max_usd = Some(target);
        }
        state.set_config_overrides(Some(overrides), OverrideSource::VenueMinimum);
    }
    if changed_min || changed_max {
        state.log(
            "warn",
            "adaptive_schema",
            format!("Adjusted micro-trade sizing from OctoBot exchange minimum: min=${target:.2}"),
            json!({
                "recommended_micro_trade_min_usd": target,
                "micro_trade_min_usd_changed": changed_min,
                "micro_trade_max_usd_changed": changed_max,
            }),
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct BacktestProfitStats {
    mean: f64,
    median: f64,
    min: f64,
}

fn collect_successful_backtest_profits(
    history: &std::collections::VecDeque<backtest::BacktestSummary>,
) -> Vec<f64> {
    history
        .iter()
        .filter_map(|summary| summary.profitability_pct)
        .filter(|profit| profit.is_finite())
        .collect()
}

fn calculate_backtest_profit_stats(values: &[f64]) -> Option<BacktestProfitStats> {
    if values.is_empty() {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    };
    let min = sorted[0];
    Some(BacktestProfitStats { mean, median, min })
}

fn round_tuning_value(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn propose_backtest_tuning_candidate(
    config: &TradingConfig,
    state: &TradingState,
    latest_profit_pct: f64,
    assessment: &backtest::ApproachAssessment,
) -> Option<(TradingConfigOverride, String)> {
    let mut candidate = state.config_overrides.clone().unwrap_or_default();
    let current_threshold = candidate
        .fuzzy_confidence_threshold
        .unwrap_or(config.fuzzy_confidence_threshold);
    let current_min_usd = candidate
        .micro_trade_min_usd
        .unwrap_or(config.micro_trade_min_usd)
        .max(0.01);
    let current_max_usd = candidate
        .micro_trade_max_usd
        .unwrap_or(config.micro_trade_max_usd)
        .max(current_min_usd);
    let current_fuzzy_weight = candidate.fuzzy_weight.unwrap_or(config.fuzzy_weight);
    let current_roi_penalty = candidate
        .decision_roi_feedback_max_confidence_penalty
        .unwrap_or(config.decision_roi_feedback_max_confidence_penalty);
    let current_roi_signal_adjustment = candidate
        .decision_roi_feedback_max_signal_adjustment
        .unwrap_or(config.decision_roi_feedback_max_signal_adjustment);

    let (threshold_step, size_scale, weight_step) = match assessment {
        backtest::ApproachAssessment::Marginal => {
            let scale = if latest_profit_pct < 0.0 { 0.95 } else { 0.98 };
            (0.02, scale, -0.03)
        }
        backtest::ApproachAssessment::Unprofitable => (0.05, 0.88, -0.06),
        _ => return None,
    };

    let mut reasons = Vec::new();

    let new_threshold = (current_threshold + threshold_step).clamp(0.42, 0.92);
    if new_threshold > current_threshold + f64::EPSILON {
        candidate.fuzzy_confidence_threshold = Some(round_tuning_value(new_threshold));
        reasons.push(format!(
            "raise confidence gate {:.2}→{:.2}",
            current_threshold, new_threshold
        ));
    }

    let new_weight = (current_fuzzy_weight + weight_step).clamp(0.15, 0.85);
    if (new_weight - current_fuzzy_weight).abs() > f64::EPSILON {
        candidate.fuzzy_weight = Some(round_tuning_value(new_weight));
        reasons.push(format!(
            "shift fuzzy blend {:.2}→{:.2}",
            current_fuzzy_weight, new_weight
        ));
    }

    let new_max_usd = (current_max_usd * size_scale)
        .max(current_min_usd)
        .max(0.01);
    if new_max_usd + f64::EPSILON < current_max_usd {
        candidate.micro_trade_max_usd = Some(round_tuning_value(new_max_usd));
        reasons.push(format!(
            "cap max trade ${:.2}→${:.2}",
            current_max_usd, new_max_usd
        ));
    }

    // Position capacity is an operator/build policy, not a backtest tuning
    // parameter. Reducing it after a poor replay can permanently strand
    // otherwise valid opportunities behind a runtime override. Keep the
    // configured default (40) stable and tune only signal quality and sizing.

    if latest_profit_pct < 0.0 {
        let penalty_step = if matches!(assessment, backtest::ApproachAssessment::Unprofitable) {
            0.07
        } else {
            0.03
        };
        let new_penalty = (current_roi_penalty + penalty_step).clamp(0.0, 0.95);
        if new_penalty > current_roi_penalty + f64::EPSILON {
            candidate.decision_roi_feedback_max_confidence_penalty =
                Some(round_tuning_value(new_penalty));
            reasons.push(format!(
                "increase ROI confidence penalty {:.2}→{:.2}",
                current_roi_penalty, new_penalty
            ));
        }

        let signal_step = if matches!(assessment, backtest::ApproachAssessment::Unprofitable) {
            0.05
        } else {
            0.02
        };
        let new_signal_adjustment = (current_roi_signal_adjustment + signal_step).clamp(0.0, 0.5);
        if new_signal_adjustment > current_roi_signal_adjustment + f64::EPSILON {
            candidate.decision_roi_feedback_max_signal_adjustment =
                Some(round_tuning_value(new_signal_adjustment));
            reasons.push(format!(
                "increase ROI signal adaptation {:.2}→{:.2}",
                current_roi_signal_adjustment, new_signal_adjustment
            ));
        }
    }

    let candidate_max = candidate
        .micro_trade_max_usd
        .unwrap_or(config.micro_trade_max_usd)
        .max(0.01);
    let candidate_min = candidate
        .micro_trade_min_usd
        .unwrap_or(config.micro_trade_min_usd)
        .max(0.01);
    if candidate_min > candidate_max {
        candidate.micro_trade_min_usd = Some(round_tuning_value(candidate_max));
    }

    if reasons.is_empty() {
        None
    } else {
        Some((candidate, reasons.join("; ")))
    }
}

/// Overrides after a reverted tuning trial: the ones from before the trial,
/// except the owner's regime-overlay exclusions, which tuning never sets.
/// They keep their current value, so a revert cannot undo a coin the owner
/// excluded (or re-included) while the trial ran.
fn revert_tuning_overrides(
    previous: Option<TradingConfigOverride>,
    current: Option<&TradingConfigOverride>,
) -> Option<TradingConfigOverride> {
    let excluded = current.and_then(|current| current.regime_overlay_excluded_assets.clone());
    match previous {
        Some(mut previous) => {
            previous.regime_overlay_excluded_assets = excluded;
            Some(previous)
        }
        None => excluded.map(|excluded| TradingConfigOverride {
            regime_overlay_excluded_assets: Some(excluded),
            ..TradingConfigOverride::default()
        }),
    }
}

fn apply_backtest_auto_tuning(
    config: &TradingConfig,
    state: &mut TradingState,
    latest_summary: &backtest::BacktestSummary,
) {
    let Some(latest_profit_pct) = latest_summary.profitability_pct.filter(|p| p.is_finite()) else {
        return;
    };
    let now = now_ts();

    if let Some(trial) = state.backtest_auto_tune.active_trial.clone() {
        let mut validation_profits = state
            .backtest_history
            .iter()
            .skip(trial.history_len_at_start)
            .filter_map(|summary| summary.profitability_pct)
            .filter(|profit| profit.is_finite())
            .collect::<Vec<_>>();
        if validation_profits.len() >= BACKTEST_AUTOTUNE_VALIDATION_RUNS {
            if validation_profits.len() > BACKTEST_AUTOTUNE_VALIDATION_RUNS {
                let skip = validation_profits.len() - BACKTEST_AUTOTUNE_VALIDATION_RUNS;
                validation_profits = validation_profits.into_iter().skip(skip).collect();
            }
            if let Some(validation_stats) = calculate_backtest_profit_stats(&validation_profits) {
                let mean_improvement = validation_stats.mean - trial.baseline_mean_profit_pct;
                let median_regression = trial.baseline_median_profit_pct - validation_stats.median;
                let acceptable = mean_improvement >= BACKTEST_AUTOTUNE_MIN_MEAN_IMPROVEMENT_PCT
                    && median_regression <= BACKTEST_AUTOTUNE_MAX_MEDIAN_REGRESSION_PCT;

                if acceptable {
                    let action = format!(
                        "Kept adaptive tuning profile (validation mean {:+.2}% vs baseline {:+.2}%, median {:+.2}% vs {:+.2}%)",
                        validation_stats.mean,
                        trial.baseline_mean_profit_pct,
                        validation_stats.median,
                        trial.baseline_median_profit_pct
                    );
                    state.backtest_auto_tune.active_trial = None;
                    state.backtest_auto_tune.cooldown_until = None;
                    state.backtest_auto_tune.last_action = Some(action.clone());
                    state.backtest_auto_tune.last_action_at = Some(now);
                    state.log(
                        "info",
                        "backtest_tuning",
                        action,
                        json!({
                            "validation_runs": validation_profits.len(),
                            "validation_mean_profit_pct": validation_stats.mean,
                            "validation_median_profit_pct": validation_stats.median,
                            "validation_min_profit_pct": validation_stats.min,
                            "baseline_mean_profit_pct": trial.baseline_mean_profit_pct,
                            "baseline_median_profit_pct": trial.baseline_median_profit_pct,
                            "trigger_assessment": trial.trigger_assessment,
                        }),
                    );
                } else {
                    let action = format!(
                        "Reverted adaptive tuning profile (validation mean {:+.2}% vs baseline {:+.2}%)",
                        validation_stats.mean, trial.baseline_mean_profit_pct
                    );
                    let reverted = revert_tuning_overrides(
                        trial.previous_overrides.clone(),
                        state.config_overrides.as_ref(),
                    );
                    state.set_config_overrides(reverted, OverrideSource::AutoTuning);
                    state.backtest_auto_tune.active_trial = None;
                    state.backtest_auto_tune.cooldown_until =
                        Some(now + BACKTEST_AUTOTUNE_COOLDOWN_SECONDS);
                    state.backtest_auto_tune.last_action = Some(action.clone());
                    state.backtest_auto_tune.last_action_at = Some(now);
                    state.log(
                        "warn",
                        "backtest_tuning",
                        action,
                        json!({
                            "validation_runs": validation_profits.len(),
                            "validation_mean_profit_pct": validation_stats.mean,
                            "validation_median_profit_pct": validation_stats.median,
                            "validation_min_profit_pct": validation_stats.min,
                            "baseline_mean_profit_pct": trial.baseline_mean_profit_pct,
                            "baseline_median_profit_pct": trial.baseline_median_profit_pct,
                            "cooldown_seconds": BACKTEST_AUTOTUNE_COOLDOWN_SECONDS,
                            "trigger_assessment": trial.trigger_assessment,
                        }),
                    );
                }
            }
        }
        return;
    }

    if let Some(cooldown_until) = state.backtest_auto_tune.cooldown_until
        && now < cooldown_until
    {
        return;
    }

    if !matches!(
        latest_summary.assessment,
        backtest::ApproachAssessment::Marginal | backtest::ApproachAssessment::Unprofitable
    ) {
        return;
    }

    let successful_profits = collect_successful_backtest_profits(&state.backtest_history);
    if successful_profits.len() < BACKTEST_AUTOTUNE_BASELINE_RUNS {
        return;
    }
    let baseline_slice = &successful_profits[successful_profits
        .len()
        .saturating_sub(BACKTEST_AUTOTUNE_BASELINE_RUNS)..];
    let Some(baseline_stats) = calculate_backtest_profit_stats(baseline_slice) else {
        return;
    };

    let Some((candidate_overrides, rationale)) = propose_backtest_tuning_candidate(
        config,
        state,
        latest_profit_pct,
        &latest_summary.assessment,
    ) else {
        return;
    };
    let previous_overrides = state.config_overrides.clone();
    if previous_overrides.as_ref() == Some(&candidate_overrides) {
        return;
    }

    state.set_config_overrides(
        Some(candidate_overrides.clone()),
        OverrideSource::AutoTuning,
    );
    state.backtest_auto_tune.active_trial = Some(state::BacktestAutoTuneTrial {
        started_at: now,
        history_len_at_start: state.backtest_history.len(),
        baseline_mean_profit_pct: baseline_stats.mean,
        baseline_median_profit_pct: baseline_stats.median,
        baseline_samples: baseline_slice.len(),
        previous_overrides,
        candidate_overrides,
        trigger_assessment: latest_summary.assessment.to_string(),
    });
    let action = format!(
        "Started adaptive tuning trial after {} backtest (profit {:+.2}%): {}",
        latest_summary.assessment, latest_profit_pct, rationale
    );
    state.backtest_auto_tune.last_action = Some(action.clone());
    state.backtest_auto_tune.last_action_at = Some(now);
    state.log(
        "warn",
        "backtest_tuning",
        action,
        json!({
            "baseline_runs": baseline_slice.len(),
            "baseline_mean_profit_pct": baseline_stats.mean,
            "baseline_median_profit_pct": baseline_stats.median,
            "latest_profit_pct": latest_profit_pct,
            "latest_assessment": latest_summary.assessment.to_string(),
            "validation_runs_required": BACKTEST_AUTOTUNE_VALIDATION_RUNS,
            "min_mean_improvement_pct": BACKTEST_AUTOTUNE_MIN_MEAN_IMPROVEMENT_PCT,
        }),
    );
}

fn adaptive_schema_has_observations(schema: &adaptive_schema::AdaptiveApiSchema) -> bool {
    !schema.endpoints.is_empty()
        || !schema.semantic_hints.is_empty()
        || !schema.numeric_hints.is_empty()
        || !schema.recent_adjustments.is_empty()
}

/// What is known now about a market an advisory covered.
fn risk_sample(
    config: &TradingConfig,
    snapshot: &MarketSnapshot,
    features: Option<&MarketHistoricalFeatures>,
    consensus: &advisor::AiConsensus,
    regime: &RegimeTags,
    portfolio: &OctobotPortfolio,
) -> RiskSample {
    // The horizon runs from when the price was read, which can be a whole
    // advisor round before now.
    let at = snapshot.fetched_at;
    RiskSample {
        exchange: snapshot.exchange.clone(),
        symbol: snapshot.symbol.clone(),
        at,
        due_at: at + config.markout_horizon_seconds as f64,
        entry_price: snapshot.price,
        low_price: snapshot.price,
        high_price: snapshot.price,
        advisor_risk: (consensus.responders > 0).then(|| consensus_average_risk(consensus)),
        volatility_day_pct: features.and_then(|features| features.volatility_day_pct),
        regime: regime.clone(),
        cost_bps: assumed_round_trip_cost_bps(config),
        min_edge_bps: config.minimum_net_edge_bps,
        exit_price: None,
        holdings: portfolio.gaps.mark(),
    }
}

/// The advisor risk gate's verdict on this cycle's consensus and target. The
/// target also becomes a sample the gate learns from.
///
/// With quant primary there is no advisor score: its own risk score keeps the
/// rule it always had.
#[allow(clippy::too_many_arguments)]
async fn judge_advisor_risk(
    config: &TradingConfig,
    state: &SharedTradingState,
    consensus: &advisor::AiConsensus,
    target: Option<&MarketSnapshot>,
    features: &HashMap<String, MarketHistoricalFeatures>,
    regime: &RegimeTags,
    portfolio: &OctobotPortfolio,
    quant_primary: bool,
) -> GateVerdict {
    let Some(target) = target.filter(|_| !quant_primary && consensus.responders > 0) else {
        return GateVerdict::bootstrap(consensus_average_risk(consensus));
    };
    let features = features.get(&market_feature_key(&target.exchange, &target.symbol));
    let sample = risk_sample(config, target, features, consensus, regime, portfolio);
    let side = if consensus.signal < 0.0 {
        GateSide::Sell
    } else {
        GateSide::Buy
    };
    let mut current = state.0.lock().await;
    let verdict = current.risk_gate.verdict(side, &sample, &config.risk_gate);
    current.risk_gate.record(sample, &config.risk_gate);
    verdict
}

/// Why the advisory round is not good enough to act on. `risk` is the
/// calibrated risk gate's verdict; the checks of the round itself (responders,
/// coverage, agreement) are apart from it.
pub(crate) fn degraded_live_execution_reason(
    consensus: &advisor::AiConsensus,
    config: &TradingConfig,
    risk: &GateVerdict,
) -> Option<String> {
    if consensus.responders == 0 {
        return Some("No advisor responses available".to_string());
    }

    let requested = config.max_parallel_advisors.max(1);
    let attempted = (consensus.responders + consensus.failures).max(1);
    let expected = requested.min(attempted);
    let coverage = consensus_coverage(consensus);
    let average_risk = consensus_average_risk(consensus);
    let agreement = consensus_agreement(consensus);
    let single_responder_is_strong = consensus.responders == 1
        && consensus.confidence >= 0.62
        && average_risk < 0.68
        && agreement >= 0.55;

    if expected >= 2 && consensus.responders * 2 < expected && !single_responder_is_strong {
        return Some(format!(
            "Advisor quorum too low ({}/{} responders)",
            consensus.responders, expected
        ));
    }

    if consensus.failures > 0 && coverage < 0.35 && !single_responder_is_strong {
        return Some(format!(
            "Advisor coverage too low after failures ({:.0}% coverage)",
            coverage * 100.0
        ));
    }

    if let Some(reason) = risk.reason() {
        return Some(reason);
    }

    if consensus.responders >= 3 && agreement < 0.30 {
        return Some(format!(
            "Advisor disagreement too high ({agreement:.2} agreement)"
        ));
    }

    None
}

fn consensus_coverage(consensus: &advisor::AiConsensus) -> f64 {
    let total = consensus.responders + consensus.failures;
    if total == 0 {
        0.0
    } else {
        consensus.responders as f64 / total as f64
    }
}

fn consensus_agreement(consensus: &advisor::AiConsensus) -> f64 {
    consensus
        .vote_distribution
        .get("agreement")
        .and_then(serde_json::Value::as_f64)
        .map(|value| value.clamp(0.0, 1.0))
        .unwrap_or(1.0)
}

fn consensus_average_risk(consensus: &advisor::AiConsensus) -> f64 {
    if let Some(value) = consensus
        .vote_distribution
        .get("average_risk")
        .and_then(serde_json::Value::as_f64)
        .map(|value| value.clamp(0.0, 1.0))
    {
        return value;
    }

    let mut weighted_risk = 0.0;
    let mut weighted_total = 0.0;
    for advice in consensus.advices.iter().filter(|advice| {
        advice.parsed_ok
            && !advisor::AdvisorPromptVariant::is_experimental_risk_rubric_name(
                &advice.prompt_variant,
            )
    }) {
        let weight = advice.weight.max(0.05);
        weighted_risk += advice.risk_score.clamp(0.0, 1.0) * weight;
        weighted_total += weight;
    }
    if weighted_total > 0.0 {
        (weighted_risk / weighted_total).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Round-trip cost assumed for a trade that was not (yet) made: fees and
/// expected slippage on both sides.
fn assumed_round_trip_cost_bps(config: &TradingConfig) -> f64 {
    2.0 * (bgb_float::effective_fee_bps(config) + config.estimated_slippage_bps)
}

/// How long after its horizon a shadow outcome may still be read: a quarter
/// of the horizon, or one evaluation interval if that is longer.
fn markout_tolerance_seconds(config: &TradingConfig) -> f64 {
    (config.markout_horizon_seconds as f64 / 4.0).max(config.evaluation_interval_seconds as f64)
}

/// Follow the risk gate's samples through fresh prices.
async fn observe_risk_samples(
    state: &SharedTradingState,
    snapshots: &[MarketSnapshot],
    config: &TradingConfig,
) {
    state.0.lock().await.risk_gate.observe(
        snapshots,
        now_ts(),
        markout_tolerance_seconds(config),
        &config.risk_gate,
    );
}

async fn resolve_trade_markouts(
    state: &SharedTradingState,
    snapshots: &[MarketSnapshot],
    config: &TradingConfig,
) {
    if snapshots.is_empty() {
        return;
    }
    observe_risk_samples(state, snapshots, config).await;
    let round_trip_cost_bps = assumed_round_trip_cost_bps(config);
    let mut state = state.0.lock().await;
    state
        .evidence
        .shadow_outcomes
        .resolve_due(snapshots, now_ts(), round_trip_cost_bps);
    let resolved = state
        .outcome_ledger
        .resolve_due(snapshots, now_ts(), round_trip_cost_bps);
    if resolved > 0 {
        state.log(
            "info",
            "outcomes",
            format!("Resolved {resolved} fixed-horizon trade markout(s)"),
            json!({
                "resolved": resolved,
                "horizon_seconds": config.markout_horizon_seconds,
                "round_trip_cost_bps": round_trip_cost_bps,
            }),
        );
    }
}

// ---------------------------------------------------------------------------
// Trade execution
// ---------------------------------------------------------------------------

fn paper_decision_fingerprint(
    build_revision: String,
    elm_model_fingerprint: Option<&str>,
    config: &TradingConfig,
) -> String {
    let prefix = build_revision.clone();
    let mut trading = serde_json::to_value(config)
        .unwrap_or_else(|_| json!({ "invalid_config": format!("{config:?}") }));
    if let Some(fields) = trading.as_object_mut() {
        // Credential rotation must not enter a public qualification fingerprint.
        fields.remove("octobot_password");
        fields.remove("refiner_api_token");
        // The maker grid has its own paper record and readiness verdict and
        // never touches the decision path, so switching it on or off must not
        // reset this build's qualification (and pause overlay orders).
        fields.remove("maker_grid");
        // The reversal arms only write shadow records.
        fields.remove("reversal");
    }
    let material = serde_json::json!({
        "fingerprint_version": 2,
        "build_revision": build_revision,
        "decision_affecting_elm_models": elm_model_fingerprint,
        "trading_decision_config": trading,
    });
    let digest = serde_json::to_vec(&material)
        .map(|bytes| hex::encode(sha2::Sha256::digest(bytes)))
        .unwrap_or_else(|_| "invalid-config".into());
    format!("{prefix}:decision:{digest}")
}

fn paper_qualification_policy(config: &TradingConfig) -> PaperQualificationPolicy {
    PaperQualificationPolicy {
        min_evaluations: config.paper_qualification_min_evaluations,
        min_validated_intents: config.paper_qualification_min_validated_intents,
        validity_seconds: config.paper_qualification_validity_seconds as f64,
        intent_lease_seconds: config.execution_lease_seconds,
        require_ungated_intent: config.paper_qualification_require_ungated_intent,
    }
}

/// `(auto_live_ready, effective_live_execution)` for one order.
///
/// `live_execution_enabled` is an operator permission, not a bypass of
/// qualification: a deployment with that flag set still stays in
/// paper-observation mode until the current build has qualified. The auto
/// gate goes live without the flag once paper qualification and the
/// profitability gate both pass.
fn live_execution_gate(
    config: &TradingConfig,
    paper_qualified: bool,
    profitability_gate_passed: bool,
    overlay_paper_only: bool,
) -> (bool, bool) {
    let auto_live_ready =
        config.live_execution_auto_gate_enabled && paper_qualified && profitability_gate_passed;
    let effective = !overlay_paper_only
        && (config.live_execution_enabled || auto_live_ready)
        && paper_qualified
        && profitability_gate_passed;
    (auto_live_ready, effective)
}

/// Whether an order would go live now, by the gate `execute_if_warranted`
/// applies, for status readers such as the live-trial loss watchdog.
///
/// `decision_policy.live_execution_permission` only echoes the operator
/// flag, which stays false while the auto gate trades live. `effective`
/// covers signal orders and overlay re-entries (they need the profitability
/// gate); `overlay_exits_effective` covers live overlay exits, which may skip
/// it. Signal, risk, freshness, balance and lease gates still apply to each
/// order, and a paused bridge places none.
pub(crate) fn live_execution_status(
    state: &TradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
    now: f64,
) -> serde_json::Value {
    let revision =
        paper_decision_fingerprint(crate::build_info::revision(), elm_model_fingerprint, config);
    let policy = paper_qualification_policy(config);
    let paper_qualified = state
        .paper_qualification
        .is_qualified(&revision, now, policy);
    let profitability_qualified = backtest_profitability_qualified(config, state);
    let overlay_config = &config.quantitative.regime_overlay;
    let (auto_live_ready, effective) =
        live_execution_gate(config, paper_qualified, profitability_qualified, false);
    let (_, overlay_exits_effective) = live_execution_gate(
        config,
        paper_qualified,
        profitability_qualified || overlay_config.exits_exempt_from_backtest_gate(),
        !overlay_config.is_live(),
    );
    json!({
        "effective": effective,
        "overlay_exits_effective": overlay_exits_effective,
        "auto_live_ready": auto_live_ready,
        "operator_permission": config.live_execution_enabled,
        "auto_gate_enabled": config.live_execution_auto_gate_enabled,
        "paper_qualified": paper_qualified,
        "paper_revision_matches": state.paper_qualification.build_revision == revision,
        "paper_qualification_expires_at": state.paper_qualification.ends_at(policy),
        "paper_qualification_ends_soon": state.paper_qualification.ends_soon(
            &revision,
            &state.evaluation_times,
            now,
            policy,
        ),
        "paper_requalification_seconds": state
            .paper_qualification
            .requalification_seconds(&state.evaluation_times, policy),
        // A runtime change does not restart the window, so it is shown here.
        "runtime_setting_changes": state.setting_changes.report(
            state.config_overrides.as_ref(),
            state.paper_qualification.started_at,
        ),
        "profitability_qualified": profitability_qualified,
    })
}

/// Shared execution/status predicate, so the diagnostic API reports the gate
/// that actually controls execution instead of reconstructing a second policy.
fn backtest_profitability_qualified(config: &TradingConfig, state: &TradingState) -> bool {
    !config.backtesting_enabled
        || state.last_backtest.as_ref().is_some_and(|summary| {
            matches!(summary.assessment, backtest::ApproachAssessment::Viable)
                && summary.profitability_pct.is_some_and(|value| {
                    value.is_finite() && value >= config.backtest_profitability_threshold
                })
        })
}

/// What `execute_if_warranted` did with a decision.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ExecutionOutcome {
    /// A gate stopped it; the log says which.
    NotExecuted,
    /// Every read-only gate passed and it was recorded as a paper intent.
    Paper { amount_usd: f64, price: Option<f64> },
    /// The order was placed and recorded.
    Placed {
        amount_usd: f64,
        price: Option<f64>,
        order_id: String,
    },
    /// The order failed or its acknowledgement was lost; the intent lease is
    /// retained until expiry.
    Uncertain,
    /// It waits until the holdings show what an earlier order did
    /// ([`order_hold`]), or it is a purchase and the holdings could not be read
    /// from the exchanges right before it, or do not allow it
    /// ([`holdings::purchase_now`]). Nothing was sent; the next cycle plans it
    /// anew.
    Held,
    /// The order is below the venue's minimal order size and was not
    /// created: OctoBot refused it, or Gail's venue order rules held it
    /// before OctoBot was called (`checked_by: "gail"`). The intent lease
    /// was released.
    RejectedBelowVenueMinimum(VenueMinimumRejection),
}

impl ExecutionOutcome {
    /// For a record that outlives the log.
    fn summary(&self) -> &'static str {
        match self {
            Self::NotExecuted => "stopped by a check right before the order; the log says which",
            Self::Paper { .. } => "recorded on paper",
            Self::Placed { .. } => "ordered",
            Self::Uncertain => "sent, but it failed or its answer was lost",
            Self::Held => "held back until the holdings show or allow it",
            Self::RejectedBelowVenueMinimum(_) => "below the smallest order of the venue",
        }
    }
}

/// Paper-qualification state after one paper intent was observed.
#[derive(Clone, Copy, Debug)]
struct PaperIntentObservation {
    is_new: bool,
    qualified: bool,
    validated_intents: u64,
    observed_evaluations: u64,
}

/// Count a paper intent that passed every read-only execution gate towards the
/// current build's paper qualification, persist the state and log the result.
/// A repeat of `intent_key` within its lease is rejected as a duplicate and
/// does not count again; it still advances the observed evaluation count, so
/// a qualifying window is recognised on the next observation. `context` adds
/// caller-specific fields (live blockers) to the log entry.
async fn observe_paper_intent(
    source: &str,
    state: &SharedTradingState,
    config: &TradingConfig,
    build_revision: &str,
    intent_key: &str,
    paper_policy: PaperQualificationPolicy,
    context: serde_json::Value,
) -> PaperIntentObservation {
    let observation = {
        let mut current = state.0.lock().await;
        // Execution runs before the evaluation counter is advanced, so the
        // cycle in progress is counted.
        let evaluation_count = current.evaluation_count.saturating_add(1);
        let now = now_ts();
        let is_new = current.paper_qualification.observe_intent(
            source,
            build_revision,
            intent_key,
            evaluation_count,
            now,
            paper_policy,
        );
        PaperIntentObservation {
            is_new,
            qualified: current
                .paper_qualification
                .is_qualified(build_revision, now, paper_policy),
            validated_intents: current.paper_qualification.validated_intents,
            observed_evaluations: current.paper_qualification.observed_evaluations,
        }
    };
    state.persist(&PathBuf::from(&config.data_path)).await;
    let mut details = json!({
        "source": source,
        "build_revision": build_revision,
        "intent_key": intent_key,
        "qualified": observation.qualified,
        "validated_intents": observation.validated_intents,
        "observed_evaluations": observation.observed_evaluations,
    });
    if let (Some(details), serde_json::Value::Object(extra)) = (details.as_object_mut(), context) {
        details.extend(extra);
    }
    state
        .log(
            if observation.is_new { "info" } else { "warn" },
            "paper",
            if observation.is_new {
                "Paper intent passed every read-only execution gate"
            } else {
                "Duplicate paper intent rejected"
            },
            details,
        )
        .await;
    observation
}

/// Execute a decision the advisor risk gate has not judged: an overlay order,
/// a maintenance plan or an operator override.
async fn execute_if_warranted(
    octobot: &OctobotClient,
    decision: &TradeDecision,
    state: &SharedTradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
) -> ExecutionOutcome {
    execute_with_gate_record(
        octobot,
        decision,
        state,
        config,
        elm_model_fingerprint,
        &GateRecord::default(),
    )
    .await
}

/// The market right before an order, read anew. Without a current price from the
/// venue the order goes to, nothing is bought, sold or recorded on paper.
async fn price_for_order(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    exchange: &str,
    decision: &TradeDecision,
    side: &str,
) -> Result<MarketSnapshot, ExecutionOutcome> {
    match octobot
        .get_market_snapshot(exchange, &decision.symbol)
        .await
    {
        Ok(snapshot) => Ok(snapshot),
        Err(error) => {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!("Trade skipped: immediate repricing failed: {error}"),
                    json!({ "exchange": exchange, "symbol": decision.symbol, "side": side }),
                )
                .await;
            Err(ExecutionOutcome::NotExecuted)
        }
    }
}

/// Run every execution check, then record the intent on paper or place the
/// order. A decision the gate stopped (`gate.blocked`) is only ever recorded.
async fn execute_with_gate_record(
    octobot: &OctobotClient,
    decision: &TradeDecision,
    state: &SharedTradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
    gate: &GateRecord,
) -> ExecutionOutcome {
    let source = if gate.blocked.is_some() {
        SOURCE_GATED_SHADOW
    } else if decision.override_applied {
        SOURCE_OVERRIDE
    } else if decision.regime_overlay.is_some() {
        SOURCE_OVERLAY
    } else {
        SOURCE_SIGNAL
    };
    let mut adverse_drift_bps = 0.0;
    let mut execution_amount_usd = decision.amount_usd;
    let mut execution_exchange = decision.exchange.clone();
    let mut execution_round_trip_cost_bps = decision.economics.estimated_round_trip_cost_bps;
    let min_execution_usd = effective_micro_trade_floor_usd(state, config).await;

    match &decision.action {
        TradeAction::Hold => {
            debug!("trading: hold — no trade placed");
            return ExecutionOutcome::NotExecuted;
        }
        TradeAction::Cancel => {
            // Nothing to submit. A Cancel override is cleared by
            // `attempt_operator_override`, like every other override.
            debug!("trading: cancel action — no new order to place");
            return ExecutionOutcome::NotExecuted;
        }
        _ => {}
    }

    let side = match &decision.action {
        TradeAction::Buy | TradeAction::StrongBuy => "buy",
        TradeAction::Sell | TradeAction::StrongSell => "sell",
        _ => return ExecutionOutcome::NotExecuted,
    };

    if decision.exchange.is_empty() || decision.symbol.is_empty() {
        warn!("trading: decision has no target exchange/symbol — skipping");
        state
            .log_warn("execute", "No target exchange/symbol — trade skipped")
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    // Regime overlay: no buy of an `off` asset from any path, and an overlay
    // order is dropped if its signal changed since it was planned.
    let overlay_config = &config.quantitative.regime_overlay;
    let overlay_intent = decision.regime_overlay.as_ref();
    if let Some(reason) =
        regime_overlay::execution_block_reason(config, state, decision, side).await
    {
        state
            .log_skip(
                "warn",
                "regime_overlay",
                format!("Trade skipped: {reason}"),
                json!({
                    "exchange": decision.exchange,
                    "symbol": decision.symbol,
                    "side": side,
                    "regime_overlay": overlay_intent,
                }),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    // The BGB fee float is a cost of trading, not a position: no decision
    // path may buy or sell it (its own top-ups do not come through here).
    if let Some(reason) = bgb_float::execution_block_reason(config, &decision.symbol) {
        state
            .log_skip(
                "warn",
                "bgb_fee_float",
                format!("Trade skipped: {reason}"),
                json!({ "exchange": decision.exchange, "symbol": decision.symbol, "side": side }),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    let target = json!({ "exchange": decision.exchange, "symbol": decision.symbol, "side": side });
    if !decision.override_applied {
        let now = now_ts();
        let advisory_age = (now - decision.created_at).max(0.0);
        if advisory_age > config.advisory_ttl_seconds {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!(
                        "Trade skipped: advisory expired ({advisory_age:.1}s > {:.1}s)",
                        config.advisory_ttl_seconds
                    ),
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
        let Some(market_fetched_at) = decision.market_fetched_at else {
            state
                .log_skip(
                    "warn",
                    "execute",
                    "Trade skipped: decision has no market timestamp",
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        };
        let market_age = (now - market_fetched_at).max(0.0);
        if market_age > config.market_snapshot_ttl_seconds {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!(
                        "Trade skipped: source market snapshot expired ({market_age:.1}s > {:.1}s)",
                        config.market_snapshot_ttl_seconds
                    ),
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
        // Overlay orders are book-level rule actions with no per-trade edge
        // estimate; the net-edge gate applies to per-trade signals only.
        if overlay_intent.is_none() && !decision.economics.is_worthwhile() {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!(
                        "Trade skipped: expected net edge {:.1}bps below {:.1}bps",
                        decision.economics.expected_net_edge_bps,
                        decision.economics.required_net_edge_bps
                    ),
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
    }

    if side == "buy"
        && let Some((rerouted_exchange, reason)) = maybe_reroute_execution_exchange(
            state,
            &execution_exchange,
            &decision.symbol,
            side,
            execution_amount_usd,
        )
        .await
    {
        warn!(
            "trading: rerouting buy execution for {} from {} to {} ({})",
            decision.symbol, execution_exchange, rerouted_exchange, reason
        );
        state
            .log_warn(
                "execute",
                format!(
                    "Rerouted BUY execution for {} from {} to {} ({})",
                    decision.symbol, execution_exchange, rerouted_exchange, reason
                ),
            )
            .await;
        execution_exchange = rerouted_exchange;
    }

    // Gail trades crypto spot only. No path (evaluation, discovery, regime
    // re-entry or an operator override) may buy a tokenized stock or ETF, a
    // leveraged token, a denylisted asset, or anything on a venue whose
    // listing metadata has not loaded. Sells are unaffected, so a held
    // excluded asset can still be exited. Checked after rerouting, against
    // both the planned and the final venue, in paper mode as well as live.
    if side == "buy" {
        let exclusions = current_asset_exclusions(state, config).await;
        let base_asset = symbol_base_asset(&decision.symbol).unwrap_or_default();
        let blocked = [decision.exchange.as_str(), execution_exchange.as_str()]
            .into_iter()
            .find_map(|exchange| {
                exclusions
                    .buy_block_reason(exchange, base_asset)
                    .map(|reason| (exchange.to_string(), reason))
            });
        if let Some((exchange, reason)) = blocked {
            warn!(
                "trading: buy of {} on {} blocked: {}",
                decision.symbol, exchange, reason
            );
            state
                .log(
                    "warn",
                    "execute",
                    format!(
                        "Buy of {} on {exchange} blocked: {reason} (Gail buys crypto spot only)",
                        decision.symbol
                    ),
                    json!({
                        "exchange": exchange,
                        "symbol": decision.symbol,
                        "reason": reason,
                        "override_applied": decision.override_applied,
                    }),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
        if let Some(reason) = octobot
            .market_skip_reason(&execution_exchange, &decision.symbol)
            .await
        {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!("Buy skipped: market {reason}"),
                    json!({ "exchange": execution_exchange, "symbol": decision.symbol }),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
    }

    if side == "buy" {
        let quote_asset = symbol_quote_asset(&decision.symbol).unwrap_or("quote");
        // On an error OctoBot goes on listing the old holdings of every venue.
        if let Err(error) = holdings::refresh(octobot, state).await {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!("Buy dropped: the holdings could not be refreshed: {error}"),
                    json!({
                        "exchange": execution_exchange,
                        "symbol": decision.symbol,
                        "source": source,
                    }),
                )
                .await;
            return ExecutionOutcome::Held;
        }
        let Some((max_buy_amount_usd, holdings)) = max_buy_amount_usd_from_balance(
            octobot,
            state,
            config,
            &execution_exchange,
            &decision.symbol,
        )
        .await
        else {
            warn!(
                "trading: buy skipped — {} balance unavailable for {}/{} after portfolio refresh",
                quote_asset, execution_exchange, decision.symbol
            );
            state
                .log_warn(
                    "execute",
                    format!(
                        "Buy skipped for {}/{}: {} balance unavailable after portfolio refresh",
                        execution_exchange, decision.symbol, quote_asset
                    ),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        };

        if max_buy_amount_usd <= 0.0 {
            warn!(
                "trading: buy skipped — non-positive available {} balance for {}/{}",
                quote_asset, execution_exchange, decision.symbol
            );
            state
                .log_warn(
                    "execute",
                    format!(
                        "Buy skipped for {}/{}: non-positive available {} balance",
                        execution_exchange, decision.symbol, quote_asset
                    ),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }

        if execution_amount_usd > max_buy_amount_usd + f64::EPSILON {
            warn!(
                "trading: capping buy amount for {} on {} from ${:.2} to ${:.2} based on available {} balance",
                decision.symbol,
                execution_exchange,
                execution_amount_usd,
                max_buy_amount_usd,
                quote_asset
            );
            state
                .log_warn(
                    "execute",
                    format!(
                        "Capped buy amount for {} on {} from ${:.2} to ${:.2} based on available {} balance",
                        decision.symbol,
                        execution_exchange,
                        execution_amount_usd,
                        max_buy_amount_usd,
                        quote_asset
                    ),
                )
                .await;
            execution_amount_usd = max_buy_amount_usd;
        }

        // Decided on holdings that can be minutes old, or not complete.
        let allowed = holdings::purchase_now(
            &*state.0.lock().await,
            config,
            decision,
            &holdings,
            execution_amount_usd,
            min_execution_usd,
        );
        match allowed {
            Ok(amount_usd) => execution_amount_usd = amount_usd,
            Err(reason) => {
                state
                    .log_skip(
                        "warn",
                        "execute",
                        format!("Buy dropped by the holdings read just now: {reason}"),
                        json!({
                            "exchange": execution_exchange,
                            "symbol": decision.symbol,
                            "source": source,
                            "decided_on_holdings_missing": decision.holdings,
                        }),
                    )
                    .await;
                return ExecutionOutcome::Held;
            }
        }
    }

    let mut fresh_snapshot = None;
    let mut sale_quantity = None;
    if side == "sell" {
        let base_asset = decision
            .symbol
            .split('/')
            .next()
            .map(str::trim)
            .unwrap_or_default();

        if !base_asset.is_empty() {
            let mut sell_availability = ensure_sell_balance_available(
                octobot,
                state,
                &execution_exchange,
                base_asset,
                &decision.symbol,
                config,
            )
            .await;

            // The market candidate may come from an exchange with no base
            // asset. Route to the exchange that actually holds the asset,
            // even when strict exchange selection is enabled; strict means
            // balances must be exchange-scoped, not that an unfunded venue
            // must be used.
            if let Some((rerouted_exchange, reason)) = maybe_reroute_execution_exchange(
                state,
                &execution_exchange,
                &decision.symbol,
                side,
                execution_amount_usd,
            )
            .await
            {
                warn!(
                    "trading: rerouting sell execution for {} from {} to {} ({})",
                    decision.symbol, execution_exchange, rerouted_exchange, reason
                );
                state
                    .log_warn(
                        "execute",
                        format!(
                            "Rerouted SELL execution for {} from {} to {} ({})",
                            decision.symbol, execution_exchange, rerouted_exchange, reason
                        ),
                    )
                    .await;
                execution_exchange = rerouted_exchange;
                sell_availability = ensure_sell_balance_available(
                    octobot,
                    state,
                    &execution_exchange,
                    base_asset,
                    &decision.symbol,
                    config,
                )
                .await;
            }

            match sell_availability {
                SellBalanceAvailability::Available { free, total } => {
                    let snapshot =
                        match price_for_order(octobot, state, &execution_exchange, decision, side)
                            .await
                        {
                            Ok(snapshot) => snapshot,
                            Err(outcome) => return outcome,
                        };
                    let price = Some(snapshot.price);
                    fresh_snapshot = Some(snapshot);
                    let most = sale_size::most(config, &execution_exchange, &decision.symbol, free);
                    if let Some(sale) =
                        sale_size::size(execution_amount_usd, decision.sized_at, most, price)
                    {
                        if sale.amount_usd < 0.01 {
                            warn!(
                                "trading: sell skipped — estimated sellable {} value too small for {} (${:.4})",
                                base_asset, decision.symbol, sale.amount_usd
                            );
                            state
                                .log_warn(
                                    "execute",
                                    format!(
                                        "Sell skipped for {}: estimated sellable {base_asset} value too small (${:.4})",
                                        decision.symbol, sale.amount_usd
                                    ),
                                )
                                .await;
                            return ExecutionOutcome::NotExecuted;
                        }
                        if sale.capped {
                            warn!(
                                "trading: capping sell amount for {} from ${:.2} to ${:.2} based on available {} balance (free={}, total={})",
                                decision.symbol,
                                execution_amount_usd,
                                sale.amount_usd,
                                base_asset,
                                free,
                                total
                            );
                            state
                                .log_warn(
                                    "execute",
                                    format!(
                                        "Capped sell amount for {} from ${:.2} to ${:.2} based on available {base_asset} balance",
                                        decision.symbol, execution_amount_usd, sale.amount_usd
                                    ),
                                )
                                .await;
                        }
                        if (sale.amount_usd - execution_amount_usd).abs() >= 0.01 {
                            execution_amount_usd = sale.amount_usd;
                        }
                        sale_quantity = Some(sale.quantity);
                    }
                }
                SellBalanceAvailability::NonPositive { free, total } => {
                    warn!(
                        "trading: sell skipped — non-positive {base_asset} balance for {} (free={}, total={})",
                        decision.symbol, free, total
                    );
                    state
                        .log_warn(
                            "execute",
                            format!(
                                "Sell skipped for {}: non-positive {} balance (free={}, total={})",
                                decision.symbol, base_asset, free, total
                            ),
                        )
                        .await;
                    return ExecutionOutcome::NotExecuted;
                }
                SellBalanceAvailability::Missing => {
                    warn!(
                        "trading: sell skipped — {base_asset} balance unavailable in OctoBot portfolio for {} after refresh",
                        decision.symbol
                    );
                    state
                        .log_warn(
                            "execute",
                            format!(
                                "Sell skipped for {}: {base_asset} balance unavailable in OctoBot portfolio after refresh",
                                decision.symbol
                            ),
                        )
                        .await;
                    return ExecutionOutcome::NotExecuted;
                }
            }
        }
    }

    if execution_amount_usd + f64::EPSILON < min_execution_usd {
        warn!(
            "trading: {} skipped — execution amount for {} below effective micro-trade floor (${:.2} < ${:.2})",
            side, decision.symbol, execution_amount_usd, min_execution_usd
        );
        state
            .log_warn(
                "execute",
                format!(
                    "{} skipped for {}: amount ${:.2} below effective micro-trade floor ${:.2}",
                    side.to_ascii_uppercase(),
                    decision.symbol,
                    execution_amount_usd,
                    min_execution_usd
                ),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    // Reprice only after venue routing and balance-based amount capping. This
    // ensures both the economics gate and subsequent fill telemetry refer to
    // the exact venue, symbol and notional that will be submitted.
    let fresh_snapshot = match fresh_snapshot {
        Some(snapshot) => snapshot,
        None => match price_for_order(octobot, state, &execution_exchange, decision, side).await {
            Ok(snapshot) => snapshot,
            Err(outcome) => return outcome,
        },
    };
    if !decision.override_applied {
        let fresh_age = (now_ts() - fresh_snapshot.fetched_at).max(0.0);
        if fresh_age > config.market_snapshot_ttl_seconds {
            state
                .log_skip(
                    "warn",
                    "execute",
                    format!("Trade skipped: repricing snapshot is {fresh_age:.1}s old"),
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
        let Some(reference_price) = decision.reference_price else {
            state
                .log_skip(
                    "warn",
                    "execute",
                    "Trade skipped: decision has no reference price",
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        };
        adverse_drift_bps = adverse_reprice_drift_bps(side, reference_price, fresh_snapshot.price);
        let fresh_cost = {
            let current = state.0.lock().await;
            current.execution_telemetry.estimate_round_trip(
                &fresh_snapshot,
                side,
                execution_amount_usd,
                bgb_float::effective_fee_bps(config),
                config.estimated_slippage_bps,
                &config.quantitative.execution_telemetry,
            )
        };
        execution_round_trip_cost_bps = fresh_cost.round_trip_cost_bps;
        let repriced = reprice_net_edge(
            decision.economics.expected_net_edge_bps,
            decision.economics.estimated_round_trip_cost_bps,
            fresh_cost.round_trip_cost_bps,
            adverse_drift_bps,
        );
        let repriced_net_edge_bps = repriced.net_edge_bps;
        let edge_below_requirement = overlay_intent.is_none()
            && repriced_net_edge_bps + f64::EPSILON < decision.economics.required_net_edge_bps;
        if adverse_drift_bps > config.max_reprice_drift_bps || edge_below_requirement {
            state
                .log_skip(
                    "warn",
                    "execute",
                    "Trade skipped after immediate price-drift/economics check",
                    json!({
                        "exchange": execution_exchange,
                        "symbol": decision.symbol,
                        "side": side,
                        "reference_price": reference_price,
                        "current_price": fresh_snapshot.price,
                        "adverse_drift_bps": adverse_drift_bps,
                        "fresh_round_trip_cost_bps": fresh_cost.round_trip_cost_bps,
                        "decision_round_trip_cost_bps": decision.economics.estimated_round_trip_cost_bps,
                        "cost_regression_bps": repriced.cost_regression_bps,
                        "projected_market_cost_bps": fresh_cost.projected_market_cost_bps,
                        "empirical_market_cost_bps": fresh_cost.empirical_market_cost_bps,
                        "empirical_samples": fresh_cost.empirical_samples,
                        "used_cost_fallback": fresh_cost.used_fallback,
                        "max_reprice_drift_bps": config.max_reprice_drift_bps,
                        "repriced_net_edge_bps": repriced_net_edge_bps,
                        "required_net_edge_bps": decision.economics.required_net_edge_bps,
                    }),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
    }
    let execution_reference_price = Some(fresh_snapshot.price);

    let Some(intent_key) = execution_intent_key(side, &execution_exchange, &decision.symbol) else {
        state
            .log_skip(
                "warn",
                "execute",
                "Unable to derive order intent — trade skipped",
                target,
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    };
    let paper_policy = paper_qualification_policy(config);
    let build_revision =
        paper_decision_fingerprint(crate::build_info::revision(), elm_model_fingerprint, config);
    let paper_qualified = {
        let current = state.0.lock().await;
        current
            .paper_qualification
            .is_qualified(&build_revision, now_ts(), paper_policy)
    };
    let profitability_qualified = {
        let current = state.0.lock().await;
        backtest_profitability_qualified(config, &current)
    };
    // A live-mode overlay exit may skip the backtest-profitability gate (see
    // `docs/trading-regime-overlay.md`): it only sells a holding into USDT,
    // so it can reduce exposure but never add any, and the gate exists to stop
    // an unprofitable signal strategy from opening positions. Re-entries and
    // every other decision still need the gate. Operator permission, paper
    // qualification, freshness, balance, venue and lease checks all still apply.
    let overlay_exit_exempt = overlay_intent
        .is_some_and(|intent| intent.kind == OverlayActionKind::Exit)
        && overlay_config.exits_exempt_from_backtest_gate();
    let profitability_gate_passed = profitability_qualified || overlay_exit_exempt;
    // Paper-mode overlay orders never go live, whatever the global setting.
    let overlay_paper_only = overlay_intent.is_some() && !overlay_config.is_live();
    // A flagged deployment stays in paper mode until this build qualifies, so
    // a clean paper window accumulates instead of the live path silently
    // starving qualification evidence (see `live_execution_gate`).
    let (auto_live_ready, effective_live_execution) = live_execution_gate(
        config,
        paper_qualified,
        profitability_gate_passed,
        overlay_paper_only,
    );
    // The markout of this intent, live or on paper.
    let holding_horizon_seconds = decision
        .holding_horizon_seconds
        .unwrap_or(config.markout_horizon_seconds)
        .clamp(60, 30 * 86_400);
    let (regime_tags, holdings_mark, coin_trend) = {
        let current = state.0.lock().await;
        // A sale also goes out on holdings that could not be refreshed.
        let read = current.current_portfolio.as_ref();
        let now = read.and_then(|holdings| holdings.gaps.mark());
        (
            current.evidence.regime_tags.clone(),
            holdings::both_marks(decision.holdings.as_deref(), now.as_deref()),
            overlay_config
                .enabled
                .then(|| second_round::coin_trend(&current, &decision.symbol).to_string()),
        )
    };
    let markout = |order_id: String, executed_at: f64, entry_price: f64| TradeMarkout {
        order_id,
        executed_at,
        due_at: executed_at + holding_horizon_seconds as f64,
        exchange: execution_exchange.clone(),
        symbol: decision.symbol.clone(),
        action: decision.action.clone(),
        amount_usd: execution_amount_usd,
        entry_price,
        providers: decision.provider_keys.clone(),
        regime: decision.market_regime.clone(),
        source: source.to_string(),
        regime_tags: regime_tags.clone(),
        gate_percentile: gate.percentile,
        gate_reason: gate.blocked.clone(),
        path: Some(ExecutionPath {
            decision_age_seconds: (executed_at - decision.created_at).max(0.0),
            adverse_drift_bps,
            round_trip_cost_bps: execution_round_trip_cost_bps,
        }),
        holdings: holdings_mark.clone(),
        coin_trend: coin_trend.clone(),
        ..TradeMarkout::default()
    };

    if !effective_live_execution || gate.blocked.is_some() {
        if decision.override_applied {
            state
                .log_skip(
                    "warn",
                    "paper",
                    "Operator overrides are not counted as paper qualification evidence",
                    target,
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
        // The venue minimum is the one check live orders face later that can
        // be made without sending anything: an order the venue would refuse
        // proves nothing about this build.
        let below_minimum = match octobot.venue_order_rules() {
            Some(rules) => rules
                .preview(
                    &execution_exchange,
                    &decision.symbol,
                    venue_order_rules::OrderSize::Notional {
                        amount_usd: execution_amount_usd,
                        price: execution_reference_price,
                    },
                )
                .await
                .rejection(&execution_exchange, &decision.symbol, side),
            None => None,
        };
        if let Some(intent) = overlay_intent {
            // This overlay order passed the same read-only execution gates as
            // a signal intent: freshness, repricing drift, venue routing,
            // balances and the sell cap, the minimum order, and the asset
            // exclusions for buys. Only the per-trade net-edge checks were
            // skipped, as they are when the overlay is live, because it has no
            // per-trade edge estimate. Paper qualification verifies that this
            // build's pipeline reaches a valid order end to end, so with
            // `paper_intents_qualify` (default true) the intent counts towards
            // it under its own stage key and the usual duplicate lease. Every
            // other live gate is unchanged. See `docs/trading-regime-overlay.md`.
            let priced =
                execution_reference_price.is_some_and(|price| price.is_finite() && price > 0.0);
            let qualification_key = (overlay_config.paper_intents_qualify
                && priced
                && below_minimum.is_none())
            .then(|| {
                regime_overlay::paper_intent_key(intent, &execution_exchange, &decision.symbol)
            })
            .flatten();
            let qualification = match &qualification_key {
                Some(key) => Some(
                    observe_paper_intent(
                        source,
                        state,
                        config,
                        &build_revision,
                        key,
                        paper_policy,
                        json!({
                            "overlay_kind": intent.kind.as_str(),
                            "overlay_stage": intent.stage,
                            "live_blockers": {
                                "overlay_paper_mode": overlay_paper_only,
                                "operator_permission": !(config.live_execution_enabled || config.live_execution_auto_gate_enabled),
                                "paper_qualification": !paper_qualified,
                                "backtest_profitability": !profitability_gate_passed,
                            },
                        }),
                    )
                    .await,
                ),
                None => None,
            };
            state
                .log(
                    "info",
                    "regime_overlay",
                    format!(
                        "Regime overlay {} recorded as a paper intent: {}/{} ${:.2}",
                        intent.kind.as_str(),
                        execution_exchange,
                        decision.symbol,
                        execution_amount_usd
                    ),
                    json!({
                        "intent": intent,
                        "overlay_mode": overlay_config.mode.as_str(),
                        "reference_price": execution_reference_price,
                        "live_blockers": {
                            "overlay_paper_mode": overlay_paper_only,
                            "operator_permission": !(config.live_execution_enabled || config.live_execution_auto_gate_enabled),
                            "paper_qualification": !paper_qualified,
                            "backtest_profitability": !profitability_gate_passed,
                        },
                        "paper_qualification": {
                            "counted": qualification.is_some_and(|observed| observed.is_new),
                            "enabled": overlay_config.paper_intents_qualify,
                            "below_venue_minimum": below_minimum,
                            "intent_key": qualification_key,
                            "validated_intents": qualification.map(|observed| observed.validated_intents),
                            "observed_evaluations": qualification.map(|observed| observed.observed_evaluations),
                            "qualified": qualification.map(|observed| observed.qualified),
                        },
                    }),
                )
                .await;
            return ExecutionOutcome::Paper {
                amount_usd: execution_amount_usd,
                price: execution_reference_price,
            };
        }
        if let Some(rejection) = below_minimum {
            state
                .log_skip(
                    "info",
                    "paper",
                    "Paper intent not counted: below the venue minimum order size",
                    json!({
                        "exchange": execution_exchange,
                        "symbol": decision.symbol,
                        "side": side,
                        "source": source,
                        "detail": rejection.message,
                    }),
                )
                .await;
            return ExecutionOutcome::RejectedBelowVenueMinimum(rejection);
        }
        // A shadow never takes the lease of an order that may still be sent.
        let paper_key = if gate.blocked.is_some() {
            format!("{SOURCE_GATED_SHADOW}|{intent_key}")
        } else {
            intent_key
        };
        let observation = observe_paper_intent(
            source,
            state,
            config,
            &build_revision,
            &paper_key,
            paper_policy,
            json!({
                "gate_reason": gate.blocked,
                "gate_percentile": gate.percentile,
                "live_permission": config.live_execution_enabled,
                "profitability_qualified": profitability_qualified,
                "live_blockers": {
                    "operator_permission": !(config.live_execution_enabled || config.live_execution_auto_gate_enabled),
                    "paper_qualification": !paper_qualified,
                    "backtest_profitability": !profitability_qualified,
                },
            }),
        )
        .await;
        if observation.is_new
            && let Some(entry_price) = execution_reference_price
        {
            let now = now_ts();
            let markout = markout(format!("paper:{paper_key}:{now:.0}"), now, entry_price);
            state
                .0
                .lock()
                .await
                .evidence
                .shadow_outcomes
                .record(markout, config.markout_ledger_size);
        }
        return ExecutionOutcome::Paper {
            amount_usd: execution_amount_usd,
            price: execution_reference_price,
        };
    }
    if auto_live_ready && !config.live_execution_enabled {
        state
            .log(
                "info",
                "execute",
                "LIVE_EXECUTION_AUTO_ENABLED",
                json!({
                    "paper_qualified": paper_qualified,
                    "profitability_qualified": profitability_qualified,
                    "regime_overlay_exit_exempt": overlay_exit_exempt,
                    "backtest_profitability_threshold": config.backtest_profitability_threshold,
                }),
            )
            .await;
    }
    if config.paper_qualification_required {
        if !paper_qualified {
            state
                .log_skip(
                    "error",
                    "execute",
                    "Live order blocked: current build has not passed paper qualification",
                    json!({
                        "exchange": execution_exchange,
                        "symbol": decision.symbol,
                        "build_revision": build_revision,
                        "required_evaluations": config.paper_qualification_min_evaluations,
                        "required_validated_intents": config.paper_qualification_min_validated_intents,
                    }),
                )
                .await;
            return ExecutionOutcome::NotExecuted;
        }
    }
    if config.backtesting_enabled && !profitability_gate_passed {
        state
            .log_skip(
                "warn",
                "execute",
                "Live order blocked: latest backtest has not met profitability gate",
                json!({
                    "exchange": execution_exchange,
                    "symbol": decision.symbol,
                    "required_profitability_pct": config.backtest_profitability_threshold,
                }),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }
    if overlay_exit_exempt && config.backtesting_enabled && !profitability_qualified {
        state
            .log(
                "warn",
                "regime_overlay",
                "Live overlay exit proceeding under the backtest-gate exemption",
                json!({
                    "intent": overlay_intent,
                    "required_profitability_pct": config.backtest_profitability_threshold,
                }),
            )
            .await;
    }
    let waits = state.0.lock().await.order_hold.check(
        &execution_exchange,
        &decision.symbol,
        decision.holdings_reading,
        side == "sell" && overlay_intent.is_some(),
    );
    if let Some(reason) = waits {
        state
            .log_skip(
                "info",
                "execute",
                format!(
                    "Trade held until the next cycle: {side} {}/{}: {reason}",
                    execution_exchange, decision.symbol
                ),
                json!({
                    "exchange": execution_exchange,
                    "symbol": decision.symbol,
                    "side": side,
                    "source": source,
                }),
            )
            .await;
        return ExecutionOutcome::Held;
    }
    if let Err(reason) =
        claim_execution_intent(state, &intent_key, config, decision.override_applied).await
    {
        warn!(
            intent_key = %intent_key,
            reason = %reason,
            "trading: duplicate/in-flight order intent skipped"
        );
        state
            .log(
                "warn",
                "execute",
                format!("Duplicate order intent skipped: {reason}"),
                json!({ "intent_key": intent_key }),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }
    // The lease must be durable before any mutating OctoBot endpoint is called.
    if let Err(err) = state
        .persist_checked(&PathBuf::from(&config.data_path))
        .await
    {
        release_execution_intent(state, &intent_key).await;
        state
            .log_skip(
                "error",
                "execute",
                format!("Trade skipped: unable to persist execution intent lease: {err}"),
                target,
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    // The venue's minimum order size, before OctoBot is asked to activate the
    // pair or place the order: an order the venue would refuse is not sent.
    // It ends exactly like OctoBot's own below-minimum refusal (lease
    // released, RejectedBelowVenueMinimum), and is logged once while it stays
    // held (the regime overlay holds its own orders back until they grow).
    if let Some(rules) = octobot.venue_order_rules() {
        let check = rules
            .check(
                &execution_exchange,
                &decision.symbol,
                side,
                venue_order_rules::OrderSize::Notional {
                    amount_usd: execution_amount_usd,
                    price: execution_reference_price,
                },
            )
            .await;
        if let Some(rejection) = check.rejection(&execution_exchange, &decision.symbol, side) {
            record_live_attempt(state, source, AttemptResult::BelowVenueMinimum).await;
            release_and_persist_execution_intent(state, &intent_key, config).await;
            if check.newly_held {
                state
                    .log(
                        "info",
                        "execute",
                        format!(
                            "{side} order held below the venue minimum order size: {}/{} ${:.2}; not sent to OctoBot, intent lease released",
                            execution_exchange, decision.symbol, execution_amount_usd
                        ),
                        json!({
                            "intent_key": intent_key,
                            "min_cost": rejection.min_cost,
                            "min_amount": rejection.min_amount,
                            "order_cost": rejection.order_cost,
                            "order_quantity": rejection.order_quantity,
                            "published_min_cost": check.minimum.published_min_cost,
                            "floor_min_cost": check.minimum.floor_min_cost,
                            "quantity_step": check.minimum.quantity_step,
                            "rules_known": check.minimum.rules_known,
                            "checked_by": rejection.checked_by,
                            "detail": rejection.message,
                            "regime_overlay": overlay_intent,
                        }),
                    )
                    .await;
            }
            return ExecutionOutcome::RejectedBelowVenueMinimum(rejection);
        }
    }

    let pair = octobot
        .trading_pair_status(&execution_exchange, &decision.symbol)
        .await;
    if pair != TradingPairStatus::Listed {
        record_live_attempt(state, source, AttemptResult::PairInactive).await;
        release_and_persist_execution_intent(state, &intent_key, config).await;
        let reason = if pair == TradingPairStatus::Missing {
            "OctoBot does not trade this pair on this venue, and Gail does not add it"
        } else {
            "OctoBot's trading page does not list this venue now, so it is not known whether the pair is traded"
        };
        state
            .log_skip(
                "warn",
                "execute",
                format!(
                    "{} skipped for {execution_exchange}/{}: {reason}",
                    side.to_ascii_uppercase(),
                    decision.symbol,
                ),
                json!({
                    "exchange": execution_exchange,
                    "symbol": decision.symbol,
                    "side": side,
                    "source": source,
                }),
            )
            .await;
        return ExecutionOutcome::NotExecuted;
    }

    {
        let mut current = state.0.lock().await;
        let current = &mut *current;
        current.order_hold.requested(
            &execution_exchange,
            &decision.symbol,
            side,
            current.current_portfolio.as_ref(),
            &current.open_positions,
        );
    }
    let result = octobot
        .place_order_at(
            &execution_exchange,
            &decision.symbol,
            side,
            execution_amount_usd,
            execution_reference_price,
            sale_quantity,
        )
        .await;
    let refused = match &result {
        Err(OrderPlacementError::BelowVenueMinimum(rejection)) => Some(rejection.message.as_str()),
        Err(OrderPlacementError::Refused(reason)) => Some(reason.as_str()),
        Ok(_) | Err(OrderPlacementError::Failed(_)) => None,
    };
    let refused_again = if matches!(&result, Err(OrderPlacementError::Failed(_))) {
        None
    } else {
        let mut current = state.0.lock().await;
        let hold = &mut current.order_hold;
        hold.answered(&execution_exchange, &decision.symbol, refused)
    };
    if let Some(line) = refused_again {
        warn!("trading: {line}");
        state
            .log(
                "warn",
                "execute",
                line,
                json!({
                    "exchange": execution_exchange,
                    "symbol": decision.symbol,
                    "side": side,
                    "source": source,
                }),
            )
            .await;
    }

    match result {
        Ok(order) => {
            let executed_at = now_ts();
            info!(
                "trading: {} order placed — id={} {}/{} ${:.2}",
                side, order.order_id, execution_exchange, decision.symbol, execution_amount_usd
            );
            let trade = ExecutedTrade {
                ts: executed_at,
                exchange: execution_exchange.clone(),
                symbol: decision.symbol.clone(),
                action: decision.action.clone(),
                amount_usd: execution_amount_usd,
                price: order.price.or(execution_reference_price),
                order_id: Some(order.order_id.clone()),
                confidence: decision.confidence,
                rationale: decision.rationale.clone(),
                ai_votes: serde_json::Value::Null,
                fuzzy_confidence: decision.fuzzy_confidence,
                ai_confidence: decision.ai_confidence,
                source: TradeRecordSource::Gail,
                regime_overlay: overlay_intent.map(|intent| intent.kind),
                strategy: None,
            };
            {
                let mut s = state.0.lock().await;
                s.in_flight_order_intents.remove(&intent_key);
                s.evidence
                    .record_attempt(source, AttemptResult::Placed, executed_at);
                if let (Some(reference_price), Some(fill_price)) =
                    (execution_reference_price, order.price)
                {
                    s.execution_telemetry.record_fill(
                        executed_at,
                        &execution_exchange,
                        &decision.symbol,
                        side,
                        &order.order_id,
                        execution_amount_usd,
                        reference_price,
                        fill_price,
                        bgb_float::effective_fee_bps(config),
                        &config.quantitative.execution_telemetry,
                    );
                }
                s.record_trade(trade);
                // Overlay orders are not signal outcomes: keeping them out of
                // the markout ledger keeps provider/symbol calibration and ROI
                // feedback about the per-trade signals only.
                if overlay_intent.is_none()
                    && let Some(entry_price) = order.price.or(execution_reference_price)
                {
                    s.outcome_ledger.record(
                        markout(order.order_id.clone(), executed_at, entry_price),
                        config.markout_ledger_size,
                    );
                }
            }
            state
                .log(
                    "info",
                    "execute",
                    format!(
                        "{side} order placed: {}/{} ${:.2} id={}",
                        execution_exchange, decision.symbol, execution_amount_usd, order.order_id
                    ),
                    json!({
                        "order_id": order.order_id,
                        "status": order.status,
                        "execution_round_trip_cost_bps": execution_round_trip_cost_bps,
                        "regime_overlay": overlay_intent,
                    }),
                )
                .await;
            // Filled trades are safety-critical history. Persist immediately so
            // a pod restart cannot erase deduplication or ROI feedback records.
            state.persist(&PathBuf::from(&config.data_path)).await;
            ExecutionOutcome::Placed {
                amount_usd: execution_amount_usd,
                price: order.price.or(execution_reference_price),
                order_id: order.order_id.clone(),
            }
        }
        Err(OrderPlacementError::BelowVenueMinimum(rejection)) => {
            record_live_attempt(state, source, AttemptResult::BelowVenueMinimum).await;
            // OctoBot proved that the venue did not create this order and
            // would refuse it again, so no order is pending: release the
            // lease. Retrying the same order is pointless; the regime overlay
            // holds it back until the position reaches the venue minimum.
            release_and_persist_execution_intent(state, &intent_key, config).await;
            warn!(
                side,
                exchange = %execution_exchange,
                symbol = %decision.symbol,
                amount_usd = execution_amount_usd,
                min_cost = ?rejection.min_cost,
                min_amount = ?rejection.min_amount,
                checked_by = ?rejection.checked_by,
                "trading: order rejected below the venue minimum order size; nothing was created, intent lease released"
            );
            state
                .log(
                    "warn",
                    "execute",
                    format!(
                        "{side} order rejected below the venue minimum order size: {}/{} ${:.2}; nothing was created, intent lease released",
                        execution_exchange, decision.symbol, execution_amount_usd
                    ),
                    json!({
                        "intent_key": intent_key,
                        "min_cost": rejection.min_cost,
                        "min_amount": rejection.min_amount,
                        "order_cost": rejection.order_cost,
                        "order_quantity": rejection.order_quantity,
                        "checked_by": rejection.checked_by,
                        "detail": rejection.message,
                        "regime_overlay": overlay_intent,
                    }),
                )
                .await;
            ExecutionOutcome::RejectedBelowVenueMinimum(rejection)
        }
        Err(OrderPlacementError::Refused(reason)) => {
            // Counted with the attempts that ended without an order; an older
            // version must be able to read the saved result.
            record_live_attempt(state, source, AttemptResult::Uncertain).await;
            // No order exists: release the lease. The next evaluation plans
            // the order anew, from holdings read by then.
            release_and_persist_execution_intent(state, &intent_key, config).await;
            state
                .log_warn(
                    "execute",
                    format!(
                        "{side} order refused, no order exists: {execution_exchange}/{} ${execution_amount_usd:.2}: {reason}",
                        decision.symbol
                    ),
                )
                .await;
            ExecutionOutcome::NotExecuted
        }
        Err(OrderPlacementError::Failed(err)) => {
            record_live_attempt(state, source, AttemptResult::Uncertain).await;
            // A transport failure after request submission is ambiguous: the
            // exchange may have accepted the order even though Gail never saw
            // the acknowledgement. Retain the durable lease until expiry so
            // the next evaluation cannot duplicate that economic intent.
            state.persist(&PathBuf::from(&config.data_path)).await;
            warn!(
                "trading: {} order failed or acknowledgement was uncertain; retaining intent lease: {}",
                side, err
            );
            state
                .log_error(
                    "execute",
                    format!(
                        "{side} order failed or acknowledgement was uncertain; intent lease retained until expiry: {err}"
                    ),
                )
                .await;
            ExecutionOutcome::Uncertain
        }
    }
}

async fn record_live_attempt(state: &SharedTradingState, source: &str, result: AttemptResult) {
    state
        .0
        .lock()
        .await
        .evidence
        .record_attempt(source, result, now_ts());
}

/// Result of one operator-override attempt, logged when it is cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverrideOutcome {
    /// A Hold override: no order this cycle.
    Hold,
    /// A Cancel override: nothing to submit; it withdraws any earlier one.
    Cancelled,
    /// The order was placed and recorded.
    Filled,
    /// No order was recorded: an execution gate skipped it, paper mode was
    /// in force, or the order failed or was not acknowledged (the intent
    /// lease is then retained as usual).
    NotFilled,
}

impl OverrideOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::Cancelled => "cancelled",
            Self::Filled => "filled",
            Self::NotFilled => "not_filled",
        }
    }
}

/// Attempt an operator override once, then clear it whatever the outcome
/// (GAIL-G03).
///
/// `DecisionEngine::decide` returns a pending override before any other
/// logic. Previously the override was cleared only after a fill, so a Hold
/// or Cancel override, an override in paper mode, or one whose order was
/// skipped or failed stayed pending: every later cycle bypassed the
/// decision pipeline (no paper evidence, maintenance plans discarded), and a
/// failed Buy/Sell was re-submitted as soon as its intent lease expired.
///
/// The override is cleared only if it is still the one attempted, so an
/// override the operator queues meanwhile stays pending. The cleared state
/// is persisted and the outcome logged in the `override` category; the log
/// entry is an error when the attempt logged an execution error.
async fn attempt_operator_override(
    octobot: &OctobotClient,
    decision: &TradeDecision,
    attempted: &TradeOverride,
    state: &SharedTradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
) -> OverrideOutcome {
    let started_at = now_ts();
    let trades_before = state.0.lock().await.trade_count;
    let mut outcome = match decision.action {
        TradeAction::Hold => OverrideOutcome::Hold,
        TradeAction::Cancel => OverrideOutcome::Cancelled,
        _ => OverrideOutcome::NotFilled,
    };
    if decision_is_actionable(&decision.action) {
        execute_if_warranted(octobot, decision, state, config, elm_model_fingerprint).await;
        if state.0.lock().await.trade_count > trades_before {
            outcome = OverrideOutcome::Filled;
        }
    }

    {
        let mut current = state.0.lock().await;
        let cleared = current.clear_attempted_override(attempted);
        // The execution step's own log says why nothing was filled.
        let execution_entry = current
            .activity_log
            .iter()
            .rev()
            .take_while(|entry| entry.ts >= started_at)
            .find(|entry| matches!(entry.category.as_str(), "execute" | "paper"))
            .map(|entry| (entry.level.clone(), entry.message.clone()));
        let level = match &execution_entry {
            Some((level, _)) if level == "error" => "error",
            _ if outcome == OverrideOutcome::Filled => "info",
            _ if outcome == OverrideOutcome::NotFilled => "warn",
            _ => "info",
        };
        let message = format!(
            "Operator override {} by {} attempted: {}; {}",
            attempted.action,
            attempted.issued_by,
            outcome.as_str(),
            if cleared {
                "override cleared"
            } else {
                "a newer override stays pending"
            }
        );
        info!("trading: {message}");
        current.log(
            level,
            "override",
            message,
            json!({
                "outcome": outcome.as_str(),
                "action": attempted.action,
                "exchange": decision.exchange,
                "symbol": decision.symbol,
                "amount_usd": decision.amount_usd,
                "issued_by": attempted.issued_by,
                "issued_at": attempted.issued_at,
                "reason": attempted.reason,
                "execution_detail": execution_entry.map(|(_, message)| message),
                "cleared": cleared,
            }),
        );
    }
    state.persist(&PathBuf::from(&config.data_path)).await;
    outcome
}

async fn claim_execution_intent(
    state: &SharedTradingState,
    intent_key: &str,
    config: &TradingConfig,
    operator_override: bool,
) -> Result<(), String> {
    let now = now_ts();
    {
        let mut locked = state.0.lock().await;
        locked
            .in_flight_order_intents
            .retain(|_, claim| claim.expires_at > now);
        if let Some(existing) = locked.in_flight_order_intents.get(intent_key) {
            return Err(format!(
                "an equivalent order is leased by authority {} for another {:.0}s",
                existing.authority,
                (existing.expires_at - now).max(0.0)
            ));
        }

        if !operator_override
            && let Some(previous) = locked.recent_trades.iter().rev().find(|trade| {
                trade_action_side(&trade.action)
                    .and_then(|side| execution_intent_key(side, &trade.exchange, &trade.symbol))
                    .as_deref()
                    == Some(intent_key)
            })
        {
            let age = (now - previous.ts).max(0.0);
            if age < config.min_trade_interval_seconds as f64 {
                return Err(format!(
                    "equivalent order filled {:.0}s ago; {:.0}s cooldown remains",
                    age,
                    config.min_trade_interval_seconds as f64 - age,
                ));
            }
        }

        locked.in_flight_order_intents.insert(
            intent_key.to_string(),
            ExecutionIntentClaim {
                authority: config.execution_authority.clone(),
                claimed_at: now,
                expires_at: now + config.execution_lease_seconds,
            },
        );
    }
    Ok(())
}

async fn release_execution_intent(state: &SharedTradingState, intent_key: &str) {
    state
        .0
        .lock()
        .await
        .in_flight_order_intents
        .remove(intent_key);
}

async fn release_and_persist_execution_intent(
    state: &SharedTradingState,
    intent_key: &str,
    config: &TradingConfig,
) {
    release_execution_intent(state, intent_key).await;
    state.persist(&PathBuf::from(&config.data_path)).await;
}

async fn effective_micro_trade_floor_usd(
    state: &SharedTradingState,
    config: &TradingConfig,
) -> f64 {
    let s = state.0.lock().await;
    s.config_overrides
        .as_ref()
        .and_then(|overrides| overrides.micro_trade_min_usd)
        .unwrap_or(config.micro_trade_min_usd)
        .max(0.01)
}

#[derive(Clone, Copy, Debug)]
enum SellBalanceAvailability {
    Available { free: f64, total: f64 },
    Missing,
    NonPositive { free: f64, total: f64 },
}

#[derive(Clone, Debug)]
struct ExchangeAssetBalanceCandidate {
    exchange: String,
    free: f64,
    total: f64,
    value_usd: Option<f64>,
}

async fn maybe_reroute_execution_exchange(
    state: &SharedTradingState,
    requested_exchange: &str,
    symbol: &str,
    side: &str,
    amount_usd: f64,
) -> Option<(String, String)> {
    let s = state.0.lock().await;
    let portfolio = s.current_portfolio.as_ref()?;
    select_execution_exchange_from_portfolio(
        requested_exchange,
        symbol,
        side,
        amount_usd,
        portfolio,
        &s.available_exchanges,
    )
}

fn select_execution_exchange_from_portfolio(
    requested_exchange: &str,
    symbol: &str,
    side: &str,
    amount_usd: f64,
    portfolio: &OctobotPortfolio,
    available_exchanges: &[OctobotExchange],
) -> Option<(String, String)> {
    if portfolio.exchange_currencies.is_empty() {
        return None;
    }

    let tracked_asset = if side.eq_ignore_ascii_case("sell") {
        symbol_base_asset(symbol)?
    } else if side.eq_ignore_ascii_case("buy") {
        symbol_quote_asset(symbol)?
    } else {
        return None;
    };

    let mut candidates: Vec<ExchangeAssetBalanceCandidate> = portfolio
        .exchange_currencies
        .iter()
        .filter(|(exchange, _)| exchange_supports_symbol(available_exchanges, exchange, symbol))
        .filter_map(|(exchange, balances)| {
            let balance = balances
                .iter()
                .find(|(asset, _)| asset.eq_ignore_ascii_case(tracked_asset))
                .map(|(_, balance)| balance)?;
            if !balance.free.is_finite() || balance.free <= 0.0 {
                return None;
            }
            Some(ExchangeAssetBalanceCandidate {
                exchange: exchange.clone(),
                free: balance.free,
                total: balance.total,
                value_usd: balance.value_usd,
            })
        })
        .collect();

    if candidates.is_empty() {
        return None;
    }

    candidates.sort_by(|left, right| {
        right
            .free
            .partial_cmp(&left.free)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                right
                    .total
                    .partial_cmp(&left.total)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                right
                    .value_usd
                    .unwrap_or(0.0)
                    .partial_cmp(&left.value_usd.unwrap_or(0.0))
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| left.exchange.cmp(&right.exchange))
    });

    let requested = candidates
        .iter()
        .find(|candidate| candidate.exchange.eq_ignore_ascii_case(requested_exchange));

    if side.eq_ignore_ascii_case("sell") {
        if let Some(requested) = requested
            && sell_balance_is_sufficient(requested, amount_usd)
        {
            return None;
        }
    } else if let Some(requested) = requested
        && buy_balance_is_sufficient(requested, tracked_asset, amount_usd)
    {
        return None;
    }

    let best = candidates.first()?;
    if best.exchange.eq_ignore_ascii_case(requested_exchange) {
        return None;
    }

    let reason = if side.eq_ignore_ascii_case("sell") {
        format!(
            "{} balance for {} available on {} (free={:.8})",
            tracked_asset, symbol, best.exchange, best.free
        )
    } else {
        format!(
            "{} buy balance for {} is stronger on {} (free={:.8})",
            tracked_asset, symbol, best.exchange, best.free
        )
    };
    Some((best.exchange.clone(), reason))
}

fn exchange_supports_symbol(
    available_exchanges: &[OctobotExchange],
    exchange: &str,
    symbol: &str,
) -> bool {
    if available_exchanges.is_empty() {
        return true;
    }

    let Some(entry) = available_exchanges
        .iter()
        .find(|entry| entry.name.eq_ignore_ascii_case(exchange))
    else {
        // Exchange discovery can be temporarily stale; don't block routing
        // when portfolio data points to a viable exchange.
        return true;
    };
    if entry.symbols.is_empty() {
        return true;
    }
    entry
        .symbols
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(symbol))
}

fn buy_balance_is_sufficient(
    candidate: &ExchangeAssetBalanceCandidate,
    quote_asset: &str,
    amount_usd: f64,
) -> bool {
    if !amount_usd.is_finite() || amount_usd <= 0.0 {
        return candidate.free > 0.0;
    }

    let required = amount_usd * 0.98;
    if is_stablecoin(quote_asset) {
        return candidate.free + f64::EPSILON >= required;
    }

    if let Some(value_usd) = candidate
        .value_usd
        .filter(|value| value.is_finite() && *value >= 0.0)
    {
        return value_usd + f64::EPSILON >= required;
    }

    candidate.free > 0.0
}

fn sell_balance_is_sufficient(candidate: &ExchangeAssetBalanceCandidate, amount_usd: f64) -> bool {
    if !amount_usd.is_finite() || amount_usd <= 0.0 {
        return candidate.free > 0.0;
    }

    let required = amount_usd * 0.98;
    if let Some(value_usd) = candidate
        .value_usd
        .filter(|value| value.is_finite() && *value >= 0.0)
    {
        return value_usd + f64::EPSILON >= required;
    }

    candidate.free > 0.0
}

async fn ensure_sell_balance_available(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    exchange: &str,
    base_asset: &str,
    symbol: &str,
    config: &TradingConfig,
) -> SellBalanceAvailability {
    let strict_exchange_selection = config.strict_exchange_selection;
    let initial = cached_sell_balance(state, exchange, base_asset, strict_exchange_selection).await;

    // Always request one explicit OctoBot refresh cycle before executing a sell.
    // This keeps free balances and lock state aligned with the exchange.
    debug!(
        "trading: refreshing OctoBot portfolio before sell precheck for {} ({})",
        symbol, base_asset
    );
    // If one venue fails, OctoBot goes on listing the old balances of all of
    // them. That must not stop a sale on a venue that works.
    if let Err(err) = holdings::refresh(octobot, state).await {
        state
            .log_skip(
                "warn",
                "execute",
                format!(
                    "The sale goes on with old holdings, because they could not be refreshed: {err}"
                ),
                json!({ "exchange": exchange, "symbol": symbol, "holdings": "old" }),
            )
            .await;
    }

    match holdings::read(octobot, state, config).await {
        Ok(portfolio) => {
            if strict_exchange_selection {
                portfolio_balance_state_for_exchange(&portfolio, exchange, base_asset)
            } else {
                portfolio_balance_state(&portfolio, base_asset)
            }
        }
        Err(err) => {
            warn!(
                "trading: portfolio refetch failed after refresh for {}: {}",
                symbol, err
            );
            initial
        }
    }
}

async fn cached_sell_balance(
    state: &SharedTradingState,
    exchange: &str,
    base_asset: &str,
    strict_exchange_selection: bool,
) -> SellBalanceAvailability {
    let s = state.0.lock().await;
    if let Some(portfolio) = s.current_portfolio.as_ref() {
        if strict_exchange_selection {
            portfolio_balance_state_for_exchange(portfolio, exchange, base_asset)
        } else {
            portfolio_balance_state(portfolio, base_asset)
        }
    } else {
        SellBalanceAvailability::Missing
    }
}

/// What the free quote on `exchange` can buy, with the holdings it was read
/// from. They were refreshed just before.
async fn max_buy_amount_usd_from_balance(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    config: &TradingConfig,
    exchange: &str,
    symbol: &str,
) -> Option<(f64, OctobotPortfolio)> {
    match holdings::read(octobot, state, config).await {
        Ok(portfolio) => {
            let max_buy = max_buy_amount_usd_for_exchange(&portfolio, exchange, symbol)?;
            Some((max_buy, portfolio))
        }
        Err(err) => {
            warn!(
                "trading: portfolio refetch failed after refresh for buy precheck {}/{}: {}",
                exchange, symbol, err
            );
            None
        }
    }
}

fn max_buy_amount_usd_for_exchange(
    portfolio: &OctobotPortfolio,
    exchange: &str,
    symbol: &str,
) -> Option<f64> {
    let quote_asset = symbol_quote_asset(symbol)?;
    let exchange_balances = portfolio
        .exchange_currencies
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(exchange))
        .map(|(_, balances)| balances)?;
    let quote_balance = exchange_balances
        .iter()
        .find(|(asset, _)| asset.eq_ignore_ascii_case(quote_asset))
        .map(|(_, balance)| balance)?;

    let buyable_usd = if is_stablecoin(quote_asset) {
        quote_balance.free.max(0.0)
    } else {
        match sellable_value_usd(
            quote_balance.free,
            quote_balance.total,
            quote_balance.value_usd,
            None,
        ) {
            Some(value) => value.max(0.0),
            None => return None,
        }
    };
    if !buyable_usd.is_finite() {
        return None;
    }

    Some(((buyable_usd * BUY_BALANCE_USD_SAFETY_FACTOR) * 100.0).floor() / 100.0)
}

fn portfolio_balance_state(
    portfolio: &OctobotPortfolio,
    base_asset: &str,
) -> SellBalanceAvailability {
    match portfolio.currencies.get(base_asset) {
        Some(balance) if balance.free > 0.0 => SellBalanceAvailability::Available {
            free: balance.free,
            total: balance.total,
        },
        Some(balance) => SellBalanceAvailability::NonPositive {
            free: balance.free,
            total: balance.total,
        },
        None => SellBalanceAvailability::Missing,
    }
}

fn portfolio_balance_state_for_exchange(
    portfolio: &OctobotPortfolio,
    exchange: &str,
    base_asset: &str,
) -> SellBalanceAvailability {
    let Some(balances) = portfolio
        .exchange_currencies
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(exchange))
        .map(|(_, balances)| balances)
    else {
        return SellBalanceAvailability::Missing;
    };
    match balances
        .iter()
        .find(|(asset, _)| asset.eq_ignore_ascii_case(base_asset))
        .map(|(_, balance)| balance)
    {
        Some(balance) if balance.free.is_finite() && balance.free > 0.0 => {
            SellBalanceAvailability::Available {
                free: balance.free,
                total: balance.total,
            }
        }
        Some(balance) => SellBalanceAvailability::NonPositive {
            free: balance.free,
            total: balance.total,
        },
        None => SellBalanceAvailability::Missing,
    }
}

fn sellable_value_usd(
    free: f64,
    total: f64,
    value_usd: Option<f64>,
    fallback_price: Option<f64>,
) -> Option<f64> {
    if !free.is_finite() || free <= 0.0 {
        return Some(0.0);
    }

    if let Some(value) = value_usd.filter(|value| value.is_finite() && *value > 0.0) {
        let ratio = if total.is_finite() && total > 0.0 {
            (free / total).clamp(0.0, 1.0)
        } else {
            1.0
        };
        return Some(value * ratio);
    }

    fallback_price
        .filter(|price| price.is_finite() && *price > 0.0)
        .map(|price| free * price)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const TARGET_LOCK_CONSENSUS_CONFIDENCE_MIN: f64 = 0.70;
const TARGET_LOCK_CONSENSUS_SIGNAL_MIN: f64 = 0.30;
const TARGET_LOCK_SUPPORT_MIN: f64 = 0.35;
const BUY_BALANCE_USD_SAFETY_FACTOR: f64 = 0.95;
const MARKET_REGIME_CONTAGION_PRICE_WEIGHT: f64 = 0.35;
const MARKET_REGIME_CONTAGION_LEADER_COUNT_MIN: usize = 2;
const MARKET_REGIME_CONTAGION_LEADER_COUNT_MAX: usize = 6;

#[derive(Clone, Debug)]
struct DecisionMarketSelection {
    snapshot: Option<MarketSnapshot>,
    note: String,
    override_reason: Option<String>,
    used_target_signal: bool,
    target_support: f64,
    high_confidence_target: bool,
}

#[derive(Clone, Debug)]
struct TargetSnapshotSupport {
    snapshot: MarketSnapshot,
    signed_support: f64,
    total_support: f64,
    advisors: usize,
}

/// Quant primary owns both direction and market selection. Keeping its exact
/// venue/symbol avoids silently applying a measured strategy to the legacy
/// momentum fallback, while retaining the existing spot-inventory floor.
fn select_quant_primary_market(
    snapshots: &[MarketSnapshot],
    signal: &quant::QuantSignal,
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
) -> DecisionMarketSelection {
    let selected = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.exchange.eq_ignore_ascii_case(&signal.exchange)
                && snapshot.symbol.eq_ignore_ascii_case(&signal.symbol)
                && snapshot_is_usable(snapshot)
        })
        .cloned();
    let Some(snapshot) = selected else {
        let reason = format!(
            "Quant primary target {}/{} is unavailable in the current market snapshot",
            signal.exchange, signal.symbol
        );
        return DecisionMarketSelection {
            snapshot: None,
            note: reason.clone(),
            override_reason: Some(reason),
            used_target_signal: true,
            target_support: 1.0,
            high_confidence_target: true,
        };
    };

    let override_reason = (signal.signal < 0.0
        && !snapshot_sellable_above_floor(&snapshot, portfolio, min_sellable_usd))
    .then(|| {
        format!(
            "Quant sell target {} is below the effective sellable inventory floor ${:.2}",
            snapshot_label(&snapshot),
            min_sellable_usd.max(0.01)
        )
    });
    DecisionMarketSelection {
        note: if override_reason.is_some() {
            "Quant primary target retained for evaluation but blocked by inventory validation"
                .to_string()
        } else {
            format!(
                "Decision market locked to quant primary target {}",
                snapshot_label(&snapshot)
            )
        },
        snapshot: Some(snapshot),
        override_reason,
        used_target_signal: true,
        target_support: 1.0,
        high_confidence_target: true,
    }
}

#[derive(Clone, Debug, Serialize)]
struct ContagionLeader {
    exchange: String,
    symbol: String,
    pressure: f64,
    influence: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MarketRegimeContagion {
    signal: f64,
    confidence: f64,
    leaders: Vec<ContagionLeader>,
}

impl MarketRegimeContagion {
    fn neutral() -> Self {
        Self {
            signal: 0.0,
            confidence: 0.0,
            leaders: Vec::new(),
        }
    }
}

fn quantitative_regime_label(regime: &MarketRegimeContagion) -> &'static str {
    if regime.confidence < 0.30 || regime.signal.abs() < 0.20 {
        "neutral"
    } else if regime.signal > 0.0 {
        "bullish_trend"
    } else {
        "bearish_trend"
    }
}

#[allow(dead_code)]
fn choose_decision_market_candidate(
    snapshots: &[MarketSnapshot],
    consensus: &advisor::AiConsensus,
    fallback_snapshot: Option<&MarketSnapshot>,
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
) -> DecisionMarketSelection {
    let market_regime = compute_market_regime_contagion(snapshots);
    choose_decision_market_candidate_with_regime(
        snapshots,
        consensus,
        fallback_snapshot,
        portfolio,
        min_sellable_usd,
        &market_regime,
    )
}

fn choose_decision_market_candidate_with_regime(
    snapshots: &[MarketSnapshot],
    consensus: &advisor::AiConsensus,
    fallback_snapshot: Option<&MarketSnapshot>,
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
    market_regime: &MarketRegimeContagion,
) -> DecisionMarketSelection {
    choose_decision_market_candidate_with_regime_and_history(
        snapshots,
        consensus,
        fallback_snapshot,
        portfolio,
        min_sellable_usd,
        market_regime,
        &HashMap::new(),
    )
}

fn choose_decision_market_candidate_with_regime_and_history(
    snapshots: &[MarketSnapshot],
    consensus: &advisor::AiConsensus,
    fallback_snapshot: Option<&MarketSnapshot>,
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
    market_regime: &MarketRegimeContagion,
    historical_features: &HashMap<String, MarketHistoricalFeatures>,
) -> DecisionMarketSelection {
    if snapshots.is_empty() {
        return DecisionMarketSelection {
            snapshot: None,
            note: "No market snapshots available for decision targeting".to_string(),
            override_reason: None,
            used_target_signal: false,
            target_support: 0.0,
            high_confidence_target: false,
        };
    }

    let consensus_direction = consensus_direction_sign(consensus.signal);
    let enforce_sell_floor = consensus_direction < 0.0;
    let is_sell_eligible = |snapshot: &MarketSnapshot| {
        snapshot_sellable_above_floor(snapshot, portfolio, min_sellable_usd)
    };
    let snapshot_allowed =
        |snapshot: &MarketSnapshot| !enforce_sell_floor || is_sell_eligible(snapshot);

    let fallback = if enforce_sell_floor {
        select_dynamic_sell_market_candidate(snapshots, portfolio, min_sellable_usd, market_regime)
            .or_else(|| fallback_snapshot.cloned().filter(snapshot_allowed))
            .or_else(|| {
                select_best_market_candidate_with_evidence(
                    snapshots,
                    historical_features,
                    snapshot_allowed,
                    -1.0,
                )
            })
    } else {
        // When the advisors do not provide a target, rank the complete live
        // universe using the same current and historical evidence shown to
        // them. Do not let the research fallback (often the first configured
        // asset) silently win over a stronger market.
        select_best_market_candidate_with_evidence(
            snapshots,
            historical_features,
            snapshot_allowed,
            if consensus_direction > 0.0 { 1.0 } else { 0.0 },
        )
        .or_else(|| fallback_snapshot.cloned().filter(snapshot_allowed))
    };
    let fallback_label = fallback
        .as_ref()
        .map(snapshot_label)
        .unwrap_or_else(|| "none".to_string());

    let mut supports: HashMap<String, TargetSnapshotSupport> = HashMap::new();
    let mut strongest_unresolved_target: Option<(String, f64)> = None;
    for advice in consensus.advices.iter().filter(|advice| advice.parsed_ok) {
        let direction = advisory_action_signal(advice.action.as_str());
        if direction.abs() < f64::EPSILON {
            continue;
        }
        let Some(target_hint) = advice
            .target_symbol
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            continue;
        };

        let weight = advisory_target_support_weight(advice);
        if weight <= 0.0 {
            continue;
        }
        let signed_support = direction * weight;
        let support_abs = signed_support.abs();

        if let Some(snapshot) = resolve_target_snapshot_hint(snapshots, target_hint) {
            if !snapshot_allowed(snapshot) {
                continue;
            }
            let key = market_feature_key(&snapshot.exchange, &snapshot.symbol);
            let entry = supports
                .entry(key)
                .or_insert_with(|| TargetSnapshotSupport {
                    snapshot: snapshot.clone(),
                    signed_support: 0.0,
                    total_support: 0.0,
                    advisors: 0,
                });
            entry.signed_support += signed_support;
            entry.total_support += support_abs;
            entry.advisors += 1;
        } else {
            let should_replace = strongest_unresolved_target
                .as_ref()
                .map(|(_, current_support)| support_abs > *current_support + f64::EPSILON)
                .unwrap_or(true);
            if should_replace {
                strongest_unresolved_target = Some((target_hint.to_string(), support_abs));
            }
        }
    }

    let mut strongest_target: Option<TargetSnapshotSupport> = None;
    for support in supports.values() {
        if consensus_direction > 0.0 && support.signed_support <= 0.0 {
            continue;
        }
        if consensus_direction < 0.0 && support.signed_support >= 0.0 {
            continue;
        }
        let should_replace = strongest_target
            .as_ref()
            .map(|current| {
                support.signed_support.abs() > current.signed_support.abs() + f64::EPSILON
                    || ((support.signed_support.abs() - current.signed_support.abs()).abs()
                        <= f64::EPSILON
                        && snapshot_label(&support.snapshot) < snapshot_label(&current.snapshot))
            })
            .unwrap_or(true);
        if should_replace {
            strongest_target = Some(support.clone());
        }
    }

    if let Some(target) = strongest_target {
        let support_abs = target.signed_support.abs();
        let high_confidence_target =
            should_lock_target_by_consensus(consensus, support_abs, target.advisors);
        if high_confidence_target || fallback.is_none() {
            let selected_label = snapshot_label(&target.snapshot);
            let note = if fallback
                .as_ref()
                .is_some_and(|candidate| same_market(candidate, &target.snapshot))
            {
                format!(
                    "Decision market {} aligns with high-confidence AI target support {:.2}",
                    selected_label, support_abs
                )
            } else {
                format!(
                    "Decision market locked to AI target {} (support {:.2}, responders {})",
                    selected_label, support_abs, target.advisors
                )
            };
            return DecisionMarketSelection {
                snapshot: Some(target.snapshot),
                note,
                override_reason: None,
                used_target_signal: true,
                target_support: support_abs,
                high_confidence_target,
            };
        }

        let selected = fallback.clone();
        let note = format!(
            "Decision market kept at {}: strongest AI target {} support {:.2} below lock threshold",
            fallback_label,
            snapshot_label(&target.snapshot),
            support_abs
        );
        return DecisionMarketSelection {
            snapshot: selected,
            note,
            override_reason: None,
            used_target_signal: false,
            target_support: support_abs,
            high_confidence_target: false,
        };
    }

    if let Some((target_hint, support)) = strongest_unresolved_target
        && should_lock_target_by_consensus(consensus, support, 1)
    {
        let reason = format!(
            "High-confidence AI target `{}` could not be mapped to a live tradable market snapshot",
            target_hint
        );
        let note = format!("{reason}; using fallback market {}", fallback_label);
        return DecisionMarketSelection {
            snapshot: fallback,
            note,
            override_reason: Some(reason),
            used_target_signal: false,
            target_support: support,
            high_confidence_target: true,
        };
    }

    let no_sell_eligible_fallback = enforce_sell_floor && fallback.is_none();
    DecisionMarketSelection {
        snapshot: fallback,
        note: if no_sell_eligible_fallback {
            format!(
                "Decision market unavailable: no sell-eligible symbols above effective floor ${:.2}",
                min_sellable_usd.max(0.01)
            )
        } else {
            format!(
                "Decision market defaulted to {} (no aligned AI target support)",
                fallback_label
            )
        },
        override_reason: None,
        used_target_signal: false,
        target_support: 0.0,
        high_confidence_target: false,
    }
}

fn resolve_target_snapshot_hint<'a>(
    snapshots: &'a [MarketSnapshot],
    target_hint: &str,
) -> Option<&'a MarketSnapshot> {
    let normalized = normalize_target_hint(target_hint)?;
    // `venue/BASE/QUOTE`, as the prompt lists the markets: that very market,
    // or else the coin wherever it trades.
    if let [venue, base, quote] = normalized.split('/').map(str::trim).collect::<Vec<_>>()[..] {
        let symbol = format!("{base}/{quote}");
        return snapshots
            .iter()
            .filter(|snapshot| snapshot_is_usable(snapshot))
            .find(|snapshot| {
                snapshot.exchange.eq_ignore_ascii_case(venue)
                    && snapshot.symbol.eq_ignore_ascii_case(&symbol)
            })
            .or_else(|| resolve_target_snapshot_hint(snapshots, &symbol));
    }
    let normalized_key = normalize_symbol_key(&normalized);
    if !normalized_key.is_empty()
        && let Some(snapshot) = snapshots
            .iter()
            .filter(|snapshot| snapshot_is_usable(snapshot))
            .find(|snapshot| normalize_symbol_key(&snapshot.symbol) == normalized_key)
    {
        return Some(snapshot);
    }

    let base_asset =
        if normalized.contains('/') || normalized.contains('-') || normalized.contains('_') {
            normalized
                .split(['/', '-', '_'])
                .next()
                .map(str::trim)
                .unwrap_or_default()
                .to_string()
        } else {
            normalized.clone()
        };

    if base_asset.is_empty() {
        return None;
    }

    preferred_snapshot_for_asset_ref(snapshots, &base_asset).or_else(|| {
        snapshots
            .iter()
            .filter(|snapshot| snapshot_is_usable(snapshot))
            .find(|snapshot| {
                symbol_base_asset(&snapshot.symbol)
                    .is_some_and(|asset| asset.eq_ignore_ascii_case(base_asset.as_str()))
            })
    })
}

fn normalize_target_hint(value: &str) -> Option<String> {
    let trimmed = value
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim_matches('`');
    if trimmed.is_empty() || matches!(trimmed.to_ascii_lowercase().as_str(), "null" | "none") {
        return None;
    }
    Some(trimmed.to_ascii_uppercase())
}

fn normalize_symbol_key(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase()
}

fn advisory_target_support_weight(advice: &advisor::AiAdvice) -> f64 {
    advice.weight.max(0.05) * advice.confidence.clamp(0.0, 1.0)
}

fn advisory_action_signal(action: &str) -> f64 {
    match action.to_ascii_lowercase().as_str() {
        "strong_buy" => 1.0,
        "buy" => 0.5,
        "sell" => -0.5,
        "strong_sell" => -1.0,
        _ => 0.0,
    }
}

fn consensus_direction_sign(signal: f64) -> f64 {
    if signal > 0.05 {
        1.0
    } else if signal < -0.05 {
        -1.0
    } else {
        0.0
    }
}

fn should_lock_target_by_consensus(
    consensus: &advisor::AiConsensus,
    target_support: f64,
    advisors: usize,
) -> bool {
    consensus.confidence >= TARGET_LOCK_CONSENSUS_CONFIDENCE_MIN
        && consensus.signal.abs() >= TARGET_LOCK_CONSENSUS_SIGNAL_MIN
        && target_support >= TARGET_LOCK_SUPPORT_MIN
        && advisors >= 1
}

fn snapshot_is_usable(snapshot: &MarketSnapshot) -> bool {
    snapshot.price.is_finite() && snapshot.price > 0.0
}

fn same_market(left: &MarketSnapshot, right: &MarketSnapshot) -> bool {
    left.exchange.eq_ignore_ascii_case(&right.exchange)
        && left.symbol.eq_ignore_ascii_case(&right.symbol)
}

fn snapshot_label(snapshot: &MarketSnapshot) -> String {
    format!("{}/{}", snapshot.exchange, snapshot.symbol)
}

/// Select the best candidate market for trading based on signal quality.
/// Prefers high-volume, high-momentum markets.
#[cfg(test)]
fn select_best_market_candidate(snapshots: &[MarketSnapshot]) -> Option<MarketSnapshot> {
    select_best_market_candidate_with_filter(snapshots, |_| true)
}

#[cfg(test)]
fn select_best_market_candidate_with_filter<F>(
    snapshots: &[MarketSnapshot],
    predicate: F,
) -> Option<MarketSnapshot>
where
    F: Fn(&MarketSnapshot) -> bool,
{
    if snapshots.is_empty() {
        return None;
    }
    // Score: abs(24h change) * log(volume + 1) — highest momentum + volume.
    let best = snapshots
        .iter()
        .filter(|snapshot| predicate(snapshot))
        .max_by(|a, b| {
            let score_a = market_score(a);
            let score_b = market_score(b);
            score_a
                .partial_cmp(&score_b)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    best.cloned()
}

/// Select a market using both the live snapshot and the historical feature
/// set that is sent to the advisor. `direction` is positive for entry
/// selection, negative for exit selection, and zero for strongest-move
/// ranking. This prevents a missing ticker percentage from turning a market
/// with valid historical momentum into an artificial zero-score tie.
fn select_best_market_candidate_with_evidence<F>(
    snapshots: &[MarketSnapshot],
    historical_features: &HashMap<String, MarketHistoricalFeatures>,
    predicate: F,
    direction: f64,
) -> Option<MarketSnapshot>
where
    F: Fn(&MarketSnapshot) -> bool,
{
    snapshots
        .iter()
        .filter(|snapshot| predicate(snapshot))
        .filter(|snapshot| snapshot_is_usable(snapshot))
        .max_by(|left, right| {
            let left_score = market_evidence_score(
                left,
                historical_features.get(&market_feature_key(&left.exchange, &left.symbol)),
                direction,
            );
            let right_score = market_evidence_score(
                right,
                historical_features.get(&market_feature_key(&right.exchange, &right.symbol)),
                direction,
            );
            left_score
                .total_cmp(&right_score)
                .then_with(|| market_score(left).total_cmp(&market_score(right)))
                .then_with(|| right.exchange.cmp(&left.exchange))
                .then_with(|| right.symbol.cmp(&left.symbol))
        })
        .cloned()
}

fn compute_market_regime_contagion(snapshots: &[MarketSnapshot]) -> MarketRegimeContagion {
    if snapshots.is_empty() {
        return MarketRegimeContagion::neutral();
    }

    let adaptive_count = ((snapshots.len() as f64).sqrt().round() as usize)
        .clamp(
            MARKET_REGIME_CONTAGION_LEADER_COUNT_MIN,
            MARKET_REGIME_CONTAGION_LEADER_COUNT_MAX,
        )
        .min(snapshots.len().max(1));
    let leaders = select_contagion_leaders(snapshots, adaptive_count);
    if leaders.is_empty() {
        return MarketRegimeContagion::neutral();
    }

    let mut weighted_signal = 0.0;
    let mut total_weight = 0.0;
    for leader in &leaders {
        let weight = leader.influence.max(0.05);
        weighted_signal += leader.pressure * weight;
        total_weight += weight;
    }
    if total_weight <= f64::EPSILON {
        return MarketRegimeContagion::neutral();
    }

    let signal = (weighted_signal / total_weight).clamp(-1.0, 1.0);
    let average_influence = (leaders.iter().map(|leader| leader.influence).sum::<f64>()
        / leaders.len().max(1) as f64)
        .clamp(0.0, 1.0);
    let breadth = contagion_breadth_alignment(snapshots, signal);
    let confidence = (average_influence * 0.6 + breadth * 0.4).clamp(0.0, 1.0);

    MarketRegimeContagion {
        signal,
        confidence,
        leaders,
    }
}

fn select_contagion_leaders(
    snapshots: &[MarketSnapshot],
    leader_count: usize,
) -> Vec<ContagionLeader> {
    if snapshots.is_empty() {
        return Vec::new();
    }

    let mut ranked = snapshots
        .iter()
        .filter(|snapshot| snapshot_is_usable(snapshot))
        .filter(|snapshot| snapshot_has_stable_quote(snapshot))
        .filter_map(|snapshot| {
            let pressure = normalized_price_trend_signal(snapshot);
            let move_strength = pressure.abs().clamp(0.0, 1.0);
            let liquidity = normalized_snapshot_liquidity(snapshot);
            let influence = (move_strength * 0.55 + liquidity * 0.45).clamp(0.0, 1.0);
            if influence <= f64::EPSILON {
                return None;
            }
            Some(ContagionLeader {
                exchange: snapshot.exchange.clone(),
                symbol: snapshot.symbol.clone(),
                pressure,
                influence,
            })
        })
        .collect::<Vec<_>>();

    ranked.sort_by(|left, right| {
        right
            .influence
            .partial_cmp(&left.influence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                right
                    .pressure
                    .abs()
                    .partial_cmp(&left.pressure.abs())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| right.symbol.cmp(&left.symbol))
    });

    let mut seen_assets = HashSet::new();
    ranked
        .into_iter()
        .filter(|leader| {
            symbol_base_asset(&leader.symbol)
                .is_some_and(|asset| seen_assets.insert(asset.trim().to_ascii_uppercase()))
        })
        .take(leader_count.max(1))
        .collect()
}

fn contagion_breadth_alignment(snapshots: &[MarketSnapshot], regime_signal: f64) -> f64 {
    let direction = consensus_direction_sign(regime_signal);
    if direction.abs() < f64::EPSILON {
        return 0.0;
    }

    let mut total = 0usize;
    let mut aligned = 0usize;
    for snapshot in snapshots
        .iter()
        .filter(|snapshot| snapshot_is_usable(snapshot))
        .filter(|snapshot| snapshot_has_stable_quote(snapshot))
    {
        let pressure = normalized_price_trend_signal(snapshot);
        let candidate_direction = consensus_direction_sign(pressure);
        if candidate_direction.abs() < f64::EPSILON {
            continue;
        }
        total += 1;
        if (candidate_direction - direction).abs() <= f64::EPSILON {
            aligned += 1;
        }
    }

    if total == 0 {
        0.0
    } else {
        (aligned as f64 / total as f64).clamp(0.0, 1.0)
    }
}

fn select_dynamic_sell_market_candidate(
    snapshots: &[MarketSnapshot],
    portfolio: &OctobotPortfolio,
    min_sellable_usd: f64,
    market_regime: &MarketRegimeContagion,
) -> Option<MarketSnapshot> {
    if snapshots.is_empty() {
        return None;
    }

    let floor = min_sellable_usd.max(0.01);
    let candidates = snapshots
        .iter()
        .filter(|snapshot| snapshot_is_usable(snapshot))
        .filter(|snapshot| snapshot_has_stable_quote(snapshot))
        .filter_map(|snapshot| {
            let sellable = sellable_value_usd_for_snapshot(portfolio, snapshot)?;
            if sellable + f64::EPSILON < floor {
                return None;
            }
            Some((snapshot, sellable))
        })
        .collect::<Vec<_>>();

    if candidates.is_empty() {
        return None;
    }

    let total_sellable_usd = candidates
        .iter()
        .map(|(_, sellable)| *sellable)
        .sum::<f64>()
        .max(0.01);
    let regime_sell_pressure = (-market_regime.signal).max(0.0) * market_regime.confidence;
    let leader_influence_by_market = market_regime
        .leaders
        .iter()
        .map(|leader| {
            (
                market_feature_key(&leader.exchange, &leader.symbol),
                leader.influence,
            )
        })
        .collect::<HashMap<_, _>>();

    candidates
        .into_iter()
        .max_by(
            |(left_snapshot, left_sellable), (right_snapshot, right_sellable)| {
                let left_score = dynamic_sell_candidate_score(
                    left_snapshot,
                    *left_sellable,
                    total_sellable_usd,
                    regime_sell_pressure,
                    &leader_influence_by_market,
                );
                let right_score = dynamic_sell_candidate_score(
                    right_snapshot,
                    *right_sellable,
                    total_sellable_usd,
                    regime_sell_pressure,
                    &leader_influence_by_market,
                );
                left_score
                    .partial_cmp(&right_score)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| {
                        left_sellable
                            .partial_cmp(right_sellable)
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| right_snapshot.symbol.cmp(&left_snapshot.symbol))
            },
        )
        .map(|(snapshot, _)| snapshot.clone())
}

fn dynamic_sell_candidate_score(
    snapshot: &MarketSnapshot,
    sellable_usd: f64,
    total_sellable_usd: f64,
    regime_sell_pressure: f64,
    leader_influence_by_market: &HashMap<String, f64>,
) -> f64 {
    let local_sell_pressure = (-normalized_price_trend_signal(snapshot)).max(0.0);
    let holding_share = (sellable_usd / total_sellable_usd).clamp(0.0, 1.0);
    let contagion_alignment = (regime_sell_pressure * local_sell_pressure).clamp(0.0, 1.0);
    let leader_influence = leader_influence_by_market
        .get(&market_feature_key(&snapshot.exchange, &snapshot.symbol))
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let liquidity = normalized_snapshot_liquidity(snapshot);

    let base_score = local_sell_pressure * 0.42
        + holding_share * 0.33
        + contagion_alignment * 0.20
        + leader_influence * 0.05;
    (base_score * (0.75 + 0.25 * liquidity)).clamp(0.0, 1.0)
}

fn normalized_price_trend_signal(snapshot: &MarketSnapshot) -> f64 {
    snapshot
        .price_change_pct_24h
        .map(|value| (value / 12.0).clamp(-1.0, 1.0))
        .unwrap_or(0.0)
}

/// Liquidity on a log scale of quote (USD) volume: about 0.77 at $1M and 1.0
/// from about $66M a day. Base-asset volume made SHIB (85 billion units)
/// score as the most liquid market and BTC (4,868 units) as illiquid.
fn normalized_snapshot_liquidity(snapshot: &MarketSnapshot) -> f64 {
    ((snapshot.quote_volume_24h().unwrap_or(0.0) + 1.0).ln() / 18.0).clamp(0.0, 1.0)
}

fn market_score(snap: &MarketSnapshot) -> f64 {
    let change_abs = snap.price_change_pct_24h.unwrap_or(0.0).abs();
    let vol = snap.quote_volume_24h().unwrap_or(0.0);
    change_abs * (vol + 1.0).ln()
}

fn market_evidence_momentum_pct(
    snapshot: &MarketSnapshot,
    historical: Option<&MarketHistoricalFeatures>,
) -> Option<f64> {
    let live = snapshot
        .price_change_pct_24h
        .or(snapshot.price_change_pct_1h)
        .filter(|value| value.is_finite());
    let historical = historical.and_then(|features| {
        let weighted = [
            (features.momentum_short_pct, 0.45),
            (features.momentum_mid_pct, 0.35),
            (features.momentum_long_pct, 0.20),
        ];
        let (sum, weight) =
            weighted
                .into_iter()
                .fold((0.0, 0.0), |(sum, weight), (value, factor)| {
                    if let Some(value) = value.filter(|value| value.is_finite()) {
                        (sum + value * factor, weight + factor)
                    } else {
                        (sum, weight)
                    }
                });
        (weight > f64::EPSILON).then_some(sum / weight)
    });

    match (live, historical) {
        (Some(live), Some(historical)) => Some(live * 0.45 + historical * 0.55),
        (Some(live), None) => Some(live),
        (None, Some(historical)) => Some(historical),
        (None, None) => None,
    }
}

fn market_evidence_score(
    snapshot: &MarketSnapshot,
    historical: Option<&MarketHistoricalFeatures>,
    direction: f64,
) -> f64 {
    let Some(momentum) = market_evidence_momentum_pct(snapshot, historical) else {
        return 0.0;
    };
    let directional_momentum = if direction < 0.0 {
        (-momentum).max(0.0)
    } else if direction > 0.0 {
        momentum.max(0.0)
    } else {
        momentum.abs()
    };
    let movement = (directional_momentum / 30.0).clamp(0.0, 1.0);
    let liquidity = normalized_snapshot_liquidity(snapshot);
    (movement * 0.70 + liquidity * 0.30).clamp(0.0, 1.0)
}

fn build_research_query(config: &TradingConfig, snap: Option<&MarketSnapshot>) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let date = {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        utc_date_from_unix_days((secs / 86_400) as i64)
    };
    let (currency, exchange) = snap
        .map(|s| (s.symbol.clone(), s.exchange.clone()))
        .unwrap_or_else(|| ("BTC/USDT".to_string(), "all".to_string()));

    config
        .research_query_template
        .replace("{currency}", &currency)
        .replace("{exchange}", &exchange)
        .replace("{date}", &date)
}

fn utc_date_from_unix_days(days_since_epoch: i64) -> String {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = year + if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}")
}

fn compute_fuzzy_inputs(
    best_market: Option<&MarketSnapshot>,
    historical_market: Option<&MarketHistoricalFeatures>,
    consensus: &advisor::AiConsensus,
    // Kept so research cannot silently re-enter this input: see
    // research_with_no_matches_is_neutral_not_bearish.
    _research: &refiner::ResearchContext,
    portfolio: &OctobotPortfolio,
    market_regime: Option<&MarketRegimeContagion>,
    config: &TradingConfig,
) -> FuzzyInputs {
    let live_price_trend = best_market
        .and_then(|m| m.price_change_pct_24h)
        .map(|p| (p / 5.0).clamp(-1.0, 1.0))
        .unwrap_or(0.0);

    // The fuzzy input is volume relative to its usual level (1.0 = normal).
    // Absolute 24h volume divided by a constant is not that in any unit: in
    // base units it made SHIB permanently "high volume" and BTC "no volume",
    // and in USD every liquid market would saturate at 2.0. Use the row's
    // relative volume when one exists; otherwise stay neutral and let the
    // datalake's short/long volume ratio below supply the regime.
    let live_volume_ratio = best_market
        .and_then(|m| m.volume_change_pct)
        .filter(|pct| pct.is_finite())
        .map(|pct| (1.0 + pct / 100.0).clamp(0.0, 2.0))
        .unwrap_or(1.0);

    let ai_consensus = consensus.signal.clamp(-1.0, 1.0);

    // Research starts neutral. A match score is retrieval relevance, not
    // tone: Refiner ranks with BM25, whose scores are unbounded (a dated
    // Fear & Greed reading scores about 26), so the old `(avg - 0.5) * 0.4`
    // read every matched query as maximally bullish once the index had
    // content, whatever the content said. The advisors read the research
    // text itself; only the history's risk pressure below moves this input.
    let mut research_sentiment: f64 = 0.0;

    // Portfolio exposure: ratio of non-stablecoin holdings to total.
    let portfolio_exposure = {
        let total = portfolio.total_value_usd.unwrap_or(0.0);
        if total < 0.01 {
            0.0
        } else {
            let stable: f64 = portfolio
                .currencies
                .iter()
                .filter(|(sym, _)| is_stablecoin(sym))
                .map(|(_, b)| b.value_usd.unwrap_or(0.0))
                .sum();
            ((total - stable) / total).clamp(0.0, 1.0)
        }
    };

    let mut price_trend = live_price_trend;
    let mut volume_ratio = live_volume_ratio;
    if let Some(history) = historical_market {
        let weight = config.market_datalake_feature_weight.clamp(0.0, 1.0);
        let historical_momentum = history.momentum_signal();
        let historical_volume = history.volume_regime_ratio().clamp(0.0, 2.0);
        price_trend =
            (live_price_trend * (1.0 - weight) + historical_momentum * weight).clamp(-1.0, 1.0);
        volume_ratio =
            (live_volume_ratio * (1.0 - weight) + historical_volume * weight).clamp(0.0, 2.0);
        let risk_pressure = history.risk_pressure();
        research_sentiment = (research_sentiment - risk_pressure * 0.25).clamp(-1.0, 1.0);
    }
    if let Some(regime) = market_regime {
        let contagion_confidence = regime.confidence.clamp(0.0, 1.0);
        if contagion_confidence > f64::EPSILON {
            let contagion_weight =
                (MARKET_REGIME_CONTAGION_PRICE_WEIGHT * contagion_confidence).clamp(0.0, 1.0);
            let contagion_signal = regime.signal.clamp(-1.0, 1.0);
            price_trend = (price_trend * (1.0 - contagion_weight)
                + contagion_signal * contagion_weight)
                .clamp(-1.0, 1.0);
        }
    }

    FuzzyInputs {
        price_trend,
        volume_ratio,
        ai_consensus,
        research_sentiment,
        portfolio_exposure,
    }
}

/// Leveraged and inverse tokens rebalance daily and decay; discovery must not
/// treat them as spot markets. `BTC3L`/`ETH5S`, `*BULL`/`*BEAR` and `*DOWN`
/// are matched by suffix. `*UP` is matched only when its `*DOWN` twin is
/// listed, because ordinary tokens such as JUP or SYRUP also end in "UP".
fn is_leveraged_token(base: &str, listed_bases: &HashSet<String>) -> bool {
    let base = base.trim().to_ascii_uppercase();
    let prefix_ok = |suffix: &str| {
        base.strip_suffix(suffix).is_some_and(|prefix| {
            prefix.len() >= 2 && prefix.chars().any(|ch| ch.is_ascii_alphabetic())
        })
    };
    let bytes = base.as_bytes();
    let numbered = bytes.len() >= 4
        && matches!(bytes[bytes.len() - 1], b'L' | b'S')
        && matches!(bytes[bytes.len() - 2], b'2'..=b'9')
        && bytes[..bytes.len() - 2]
            .iter()
            .any(|byte| byte.is_ascii_alphabetic());
    numbered
        || prefix_ok("BULL")
        || prefix_ok("BEAR")
        || prefix_ok("DOWN")
        || base.strip_suffix("UP").is_some_and(|prefix| {
            prefix.len() >= 2 && listed_bases.contains(&format!("{prefix}DOWN"))
        })
}

/// A base asset discovery may buy on `exchange`: not a stablecoin (a
/// USDT/TUSD pair has no edge to find), not a leveraged token, and not
/// excluded from buying (a tokenized stock or ETF, a denylisted asset, or a
/// venue whose listing metadata has not loaded).
fn is_discoverable_base_asset(
    exchange: &str,
    base: &str,
    listed_bases: &HashSet<String>,
    exclusions: &AssetExclusions,
) -> bool {
    !base.trim().is_empty()
        && !is_stablecoin(base)
        && !is_leveraged_token(base, listed_bases)
        && exclusions.buy_block_reason(exchange, base).is_none()
}

/// Rank OctoBot's listed spot universe by venue quote volume for discovery.
///
/// Discovery used to score whatever OctoBot's rolling scan returned: a
/// 20-symbol window that walks each venue's listing alphabetically (the "T"
/// symbols on 1 Dec) and is shared with the evaluation cycle. Liquid markets
/// were reached only when the window passed them. This selects the most
/// liquid pairs Gail does not hold, with a fresh venue ticker, a stable quote
/// and a discoverable base, one venue per base asset, most liquid first.
///
/// Tokenized stocks are listed like crypto and can report enough volume to
/// take every top slot. `rules` drops excluded
/// assets and any pair whose quote volume exceeds the venue's plausibility
/// cap. Returns `(exchange, symbol, quote_volume_24h)` and what was filtered
/// out.
fn rank_discovery_universe(
    exchanges: &[OctobotExchange],
    books: &HashMap<String, Arc<VenueTickerBook>>,
    portfolio: &OctobotPortfolio,
    target_currencies: &[String],
    limit: usize,
    now: f64,
    rules: DiscoveryUniverseRules<'_>,
) -> (Vec<(String, String, f64)>, DiscoveryUniverseFilter) {
    let DiscoveryUniverseRules {
        exclusions,
        max_quote_volume_btc_multiple,
    } = rules;
    let mut filter = DiscoveryUniverseFilter::default();
    let mut ranked = Vec::new();
    for exchange in exchanges.iter().filter(|exchange| exchange.enabled) {
        let Some(book) = books.get(&exchange.name.trim().to_ascii_lowercase()) else {
            continue;
        };
        let quote_volume_cap = book.quote_volume_cap(max_quote_volume_btc_multiple);
        let listed_bases = exchange
            .symbols
            .iter()
            .filter_map(|symbol| symbol_base_asset(symbol))
            .map(str::to_ascii_uppercase)
            .collect::<HashSet<_>>();
        let mut seen = HashSet::new();
        for symbol in &exchange.symbols {
            let symbol = symbol.trim();
            if !seen.insert(symbol.to_ascii_uppercase()) {
                continue;
            }
            let (Some(base), Some(quote)) = (symbol_base_asset(symbol), symbol_quote_asset(symbol))
            else {
                continue;
            };
            if !is_stablecoin(quote) || quote.contains(':') {
                continue;
            }
            if let Some(reason) = exclusions.buy_block_reason(&exchange.name, base) {
                filter.excluded.record(reason);
                continue;
            }
            if !is_discoverable_base_asset(&exchange.name, base, &listed_bases, exclusions)
                || portfolio_holds_asset(portfolio, base)
                || (!target_currencies.is_empty()
                    && !target_currencies
                        .iter()
                        .any(|candidate| candidate.eq_ignore_ascii_case(symbol)))
            {
                continue;
            }
            let Some(ticker) = book.get(symbol) else {
                continue;
            };
            let age = now - ticker.observed_at;
            let Some(quote_volume) = ticker
                .quote_volume_24h
                .filter(|volume| volume.is_finite() && *volume > 0.0)
            else {
                continue;
            };
            if !(-60.0..=VENUE_TICKER_MAX_AGE_SECONDS).contains(&age) {
                continue;
            }
            if !quote_volume_is_plausible(quote_volume, quote_volume_cap) {
                filter.implausible_volume += 1;
                continue;
            }
            ranked.push((exchange.name.clone(), symbol.to_string(), quote_volume));
        }
    }
    ranked.sort_by(|left, right| {
        right
            .2
            .total_cmp(&left.2)
            .then_with(|| left.0.cmp(&right.0))
            .then_with(|| left.1.cmp(&right.1))
    });
    let mut seen_assets = HashSet::new();
    let ranked = ranked
        .into_iter()
        .filter(|(_, symbol, _)| {
            symbol_base_asset(symbol)
                .is_some_and(|base| seen_assets.insert(base.trim().to_ascii_uppercase()))
        })
        .take(limit.max(1))
        .collect();
    (ranked, filter)
}

/// What keeps a listed pair out of the discovery ranking, besides its quote,
/// holdings, `target_currencies` and ticker freshness.
#[derive(Clone, Copy)]
struct DiscoveryUniverseRules<'a> {
    /// Assets no path may buy.
    exclusions: &'a AssetExclusions,
    /// `trading.venue_max_quote_volume_btc_multiple`; `0` disables the cap.
    max_quote_volume_btc_multiple: f64,
}

/// Listed pairs the venue-volume ranking left out, logged as discovery's
/// `universe_filter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
struct DiscoveryUniverseFilter {
    /// Pairs whose base asset must not be bought, by reason. Leveraged tokens
    /// are counted only when the venue listing identifies them.
    excluded: ExclusionCounts,
    /// Fresh pairs whose 24h quote volume exceeded the venue's plausibility
    /// cap (`trading.venue_max_quote_volume_btc_multiple` times BTC's).
    implausible_volume: usize,
}

/// Any positive balance of `asset`, the same notion of "held" as
/// `snapshot_in_portfolio`. Dust re-enters discovery through the portfolio
/// snapshots and is ranked after unheld markets.
fn portfolio_holds_asset(portfolio: &OctobotPortfolio, asset: &str) -> bool {
    portfolio.currencies.iter().any(|(held, balance)| {
        held.eq_ignore_ascii_case(asset)
            && balance.free.is_finite()
            && balance.total.is_finite()
            && (balance.free > 0.0 || balance.total > 0.0)
    })
}

/// Where discovery's candidates came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DiscoveryUniverseSource {
    /// Most liquid unheld pairs by venue quote volume.
    VenueQuoteVolume,
    /// OctoBot's rolling universe scan, used when no venue ticker is available.
    RollingScan,
}

/// Fetch the venue-ranked discovery universe's OctoBot snapshots, or fall back
/// to the rolling scan when no supported venue returned tickers.
async fn fetch_discovery_snapshots(
    config: &TradingConfig,
    octobot: &OctobotClient,
    venue_tickers: &VenueTickerClient,
    portfolio: &OctobotPortfolio,
    target_exchanges: &[String],
    target_currencies: &[String],
    exclusions: &AssetExclusions,
) -> (
    Vec<MarketSnapshot>,
    DiscoveryUniverseSource,
    DiscoveryUniverseFilter,
) {
    // OctoBot's documented per-fetch cap applies to explicit targets too.
    let limit = config
        .token_discovery_snapshot_limit
        .clamp(1, OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT);
    let exchanges = octobot
        .get_exchange_info()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|exchange| {
            target_exchanges.is_empty()
                || target_exchanges
                    .iter()
                    .any(|candidate| candidate.eq_ignore_ascii_case(&exchange.name))
        })
        .collect::<Vec<_>>();
    let mut books = HashMap::new();
    for exchange in exchanges.iter().filter(|exchange| exchange.enabled) {
        if let Some(book) = venue_tickers.book(&exchange.name).await {
            books.insert(exchange.name.trim().to_ascii_lowercase(), book);
        }
    }
    let (ranked, filter) = rank_discovery_universe(
        &exchanges,
        &books,
        portfolio,
        target_currencies,
        limit,
        now_ts(),
        DiscoveryUniverseRules {
            exclusions,
            max_quote_volume_btc_multiple: config.venue_max_quote_volume_btc_multiple,
        },
    );
    let targets = ranked
        .into_iter()
        .map(|(exchange, symbol, _)| (exchange, symbol))
        .collect::<Vec<_>>();
    if targets.is_empty() {
        let snapshots = octobot
            .get_all_market_snapshots(target_exchanges, target_currencies, limit)
            .await;
        return (snapshots, DiscoveryUniverseSource::RollingScan, filter);
    }
    (
        octobot.get_market_snapshots_for_targets(&targets).await,
        DiscoveryUniverseSource::VenueQuoteVolume,
        filter,
    )
}

/// Log which markets a pass since `started_at` had to leave out because their
/// venue states no current price, and show every such market in the status.
/// Returns how many the pass left out.
pub(crate) async fn report_price_gaps(
    state: &SharedTradingState,
    octobot: &OctobotClient,
    context: &str,
    started_at: f64,
) -> usize {
    const EXAMPLES: usize = 5;
    let gaps = octobot.price_gaps().await;
    let left_out = gaps
        .iter()
        .filter(|(_, gap)| gap.last_asked_at >= started_at)
        .map(|(market, gap)| format!("{market}: {}", gap.why))
        .collect::<Vec<_>>();
    state.0.lock().await.price_gaps = gaps;
    if !left_out.is_empty() {
        let examples = &left_out[..left_out.len().min(EXAMPLES)];
        state
            .log(
                "warn",
                "market_data",
                format!(
                    "{context}: left out {} market(s) without a current price from their venue ({})",
                    left_out.len(),
                    examples.join("; ")
                ),
                json!({ "markets_without_price": left_out.len(), "examples": examples }),
            )
            .await;
    }
    left_out.len()
}

/// Fill missing 24h statistics from venue tickers and record the coverage.
async fn enrich_with_venue_statistics(
    venue_tickers: &VenueTickerClient,
    snapshots: &mut [MarketSnapshot],
) -> VenueEnrichmentSummary {
    let summary = venue_tickers.enrich_snapshots(snapshots).await;
    if summary.price_mismatch > 0 || summary.stale > 0 {
        debug!(
            ?summary,
            "trading: some venue tickers were rejected as stale or for a mismatched price"
        );
    }
    summary
}

/// Refresh the buy exclusions from venue listing metadata and the configured
/// denylist, and publish them for the execution gate. Cached per venue, so
/// this costs a network request at most once an hour per venue.
async fn refresh_asset_exclusions(
    config: &TradingConfig,
    state: &SharedTradingState,
    venue_assets: &VenueAssetClient,
) -> Arc<AssetExclusions> {
    let exclusions = Arc::new(venue_assets.exclusions(&config.excluded_base_assets).await);
    let unavailable = exclusions
        .unavailable_venues()
        .map(str::to_string)
        .collect::<Vec<_>>();
    state.0.lock().await.asset_exclusions = Some(exclusions.clone());
    if !unavailable.is_empty() {
        state
            .log(
                "warn",
                "asset_exclusions",
                format!(
                    "Venue listing metadata unavailable for {}; nothing there can be bought until it loads",
                    unavailable.join(", ")
                ),
                json!({ "asset_exclusions": exclusions.summary() }),
            )
            .await;
    }
    exclusions
}

/// The exclusions the execution gate applies. The evaluation loop installs
/// fail-closed ones at startup and replaces them from venue metadata at every
/// evaluation and review; without them (only in unit tests) the configured
/// denylist and the leveraged-token rule still apply.
async fn current_asset_exclusions(
    state: &SharedTradingState,
    config: &TradingConfig,
) -> Arc<AssetExclusions> {
    let installed = state.0.lock().await.asset_exclusions.clone();
    installed
        .unwrap_or_else(|| Arc::new(AssetExclusions::from_denylist(&config.excluded_base_assets)))
}

/// Remove the markets Gail must not buy, returning what was removed.
fn exclude_unbuyable_markets(
    snapshots: &mut Vec<MarketSnapshot>,
    exclusions: &AssetExclusions,
) -> ExclusionCounts {
    let mut counts = ExclusionCounts::default();
    snapshots.retain(|snapshot| {
        match exclusions.market_block_reason(&snapshot.exchange, &snapshot.symbol) {
            Some(reason) => {
                counts.record(reason);
                false
            }
            None => true,
        }
    });
    counts
}

fn count_unbuyable_markets(
    snapshots: &[MarketSnapshot],
    exclusions: &AssetExclusions,
) -> ExclusionCounts {
    let mut counts = ExclusionCounts::default();
    for reason in snapshots
        .iter()
        .filter_map(|snapshot| exclusions.market_block_reason(&snapshot.exchange, &snapshot.symbol))
    {
        counts.record(reason);
    }
    counts
}

fn is_stablecoin(sym: &str) -> bool {
    let lower = sym.to_ascii_lowercase();
    lower.contains("usdt")
        || lower.contains("usdc")
        || lower.contains("busd")
        || lower.contains("dai")
        || lower.contains("usd")
        || lower.contains("eur")
}
