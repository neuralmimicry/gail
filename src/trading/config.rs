use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use tracing::warn;

use super::bgb_float::BgbFeeFloatConfig;
use super::quantitative::QuantitativeConfig;
use super::quantitative::maker_grid::MakerGridConfig;
use super::venue_assets::{
    MAX_EXCLUDED_BASE_ASSETS, default_venue_asset_endpoints, normalize_excluded_base_assets,
};
use super::venue_order_rules::{default_venue_min_order_cost_usd, normalize_venue_min_order_costs};
use super::venue_tickers::{DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE, default_venue_ticker_endpoints};

/// The oldest market observation a decision may rest on, whatever is configured.
pub const MAX_MARKET_SNAPSHOT_TTL_SECONDS: f64 = 900.0;

/// Configuration for the Gail crypto-trading bridge.
///
/// All string fields support `${ENV_VAR}` interpolation (applied by GailConfig::load).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TradingConfig {
    /// Whether the trading bridge is active.
    pub enabled: bool,

    /// Base URL of the OctoBot web service (e.g. `http://octobot.octobot.svc.cluster.local:5001`).
    pub octobot_base_url: String,

    /// Optional OctoBot native web-auth password.
    /// Leave unset for shared-auth deployments where `/api/ping` is reachable.
    pub octobot_password: Option<String>,

    /// Base URL for the Refiner RAG service.
    pub refiner_base_url: String,

    /// Bearer token for Refiner API requests.
    pub refiner_api_token: Option<String>,

    /// client_ids that are treated as admins for trading write operations.
    pub admin_client_ids: Vec<String>,

    /// How often Gail runs a full market evaluation (seconds).
    pub evaluation_interval_seconds: u64,

    /// Maximum number of AI providers to consult in parallel per evaluation.
    pub max_parallel_advisors: usize,

    /// Maximum discovery/pruning symbols evaluated concurrently. Each symbol
    /// already fans out to advisors, so this outer bound prevents fan-out
    /// multiplication from overwhelming provider queues.
    pub max_parallel_symbol_evaluations: usize,

    /// Wall-clock budget for an entire advisor round, including fallbacks.
    /// This is deliberately separate from the per-provider timeout: a slow
    /// provider must never extend a trading decision beyond its useful life.
    pub advisor_round_timeout_seconds: f64,

    /// Parsed advisor responses required before an early, usable consensus can
    /// be returned. Remaining stragglers are cancelled once quorum is reached.
    pub advisor_early_quorum: usize,

    /// Maximum number of deterministically ranked market rows included in one
    /// advisory prompt. This bounds prompt size and keeps attention on the
    /// highest-quality candidates.
    pub advisory_candidate_limit: usize,

    /// System prompt the trading advisors receive. "v1" (the default) is the
    /// prompt in use since before this setting existed. "v2" adds the markout
    /// horizon, the round-trip cost and net-edge hurdle computed from this
    /// configuration's fee, slippage and edge settings, and how to read "n/a"
    /// fields and missing research. An unknown value is logged and read as
    /// "v1". The JSON schema and safety rules are the same in every variant.
    pub advisor_prompt_variant: String,

    /// Per-advisor exceptions to `advisor_prompt_variant`, so one advisor can
    /// test a variant while the others keep the default. `provider` is the
    /// provider profile `name` (case-insensitive), which names one host even
    /// when several profiles serve the same model. Entries with an empty
    /// name or an unknown variant are logged and ignored.
    pub advisor_prompt_variant_overrides: Vec<AdvisorPromptVariantOverride>,

    /// Maximum USD value per micro-trade.
    pub micro_trade_max_usd: f64,

    /// Minimum USD value per micro-trade.
    pub micro_trade_min_usd: f64,

    /// Maximum number of simultaneously open positions.
    pub max_open_positions: usize,

    /// Minimum seconds to wait between consecutive trades on the same symbol.
    pub min_trade_interval_seconds: u64,

    /// Restrict trading to these exchanges (empty = all available).
    pub target_exchanges: Vec<String>,

    /// Restrict trading to these currency symbols (empty = all available).
    pub target_currencies: Vec<String>,

    /// Enable periodic discovery of non-portfolio symbols from the wider market universe.
    pub token_discovery_enabled: bool,

    /// How often Gail runs non-portfolio discovery/scoring (seconds).
    pub token_discovery_interval_seconds: u64,

    /// Max symbols requested from OctoBot per discovery/pruning scan.
    pub token_discovery_snapshot_limit: usize,

    /// Number of market-ranked symbols to score with AI+Fuzzy during each
    /// rolling discovery scan. The OctoBot client rotates through the full
    /// exchange-listed universe between scans.
    pub token_discovery_candidate_pool_size: usize,

    /// Minimum composite score required before auto-buying a discovered symbol.
    pub token_discovery_min_composite_score: f64,

    /// Read rolling 24h statistics for every pair from the venues' public
    /// market-data APIs, one request per venue. They fill the 24h change and
    /// volume that OctoBot does not provide for pairs it does not watch, and
    /// let discovery rank the listed universe by quote volume. The source is
    /// read-only and unauthenticated; when it is off or unreachable, missing
    /// statistics stay missing and discovery falls back to OctoBot's rolling
    /// universe scan.
    pub venue_tickers_enabled: bool,

    /// OctoBot exchange name -> public market-data API base URL. Only venues
    /// with a parser (`binance`, `bitget`) are used; others are ignored.
    pub venue_ticker_endpoints: HashMap<String, String>,

    /// Reuse one venue ticker list for this long before refreshing it.
    pub venue_ticker_refresh_seconds: f64,

    /// HTTP timeout for one bulk venue ticker request.
    pub venue_ticker_timeout_seconds: f64,

    /// Largest plausible 24h quote volume of one pair, as a multiple of the
    /// same venue's BTC/USDT quote volume. A ticker above it is not ranked by
    /// discovery and its volume is not copied into a snapshot. On 2 Dec 2026
    /// Bitget reported $5.7-21.8 billion for its tokenized stocks against
    /// $0.26 billion for BTC/USDT, and they took the top discovery slots.
    /// Clamped to 1-1,000; `0` disables the check.
    pub venue_max_quote_volume_btc_multiple: f64,

    /// Base assets no path may buy, on any venue or quote (case-insensitive
    /// codes such as `RNVDA`). They can still be sold when held. Venue listing
    /// metadata already excludes tokenized stocks and ETFs, and leveraged
    /// tokens are excluded by pattern; this list is for anything else.
    /// Entries that are not 1-32 alphanumeric characters, such as a pair
    /// `RNVDA/USDT`, are rejected with a warning.
    pub excluded_base_assets: Vec<String>,

    /// Single markets Gail leaves alone, as `exchange/BASE/QUOTE`
    /// (case-insensitive), e.g. `binance/THIN/USDT`: never observed, advised
    /// on or bought there, while the same coin on another venue is unaffected.
    /// Use `excluded_base_assets` for a coin on every venue. A market a venue
    /// no longer lists needs no entry: it is dropped by itself.
    pub excluded_markets: Vec<String>,

    /// OctoBot exchange name -> public listing-metadata API base URL, used to
    /// identify tokenized stocks and ETFs. Only venues with a parser
    /// (`binance`: www.binance.com product listing, `bitget`: api.bitget.com
    /// spot symbols) are used. Until a configured venue's metadata has loaded
    /// once, nothing on that venue may be bought. Remove a venue, or set its
    /// URL to "", to trade it without metadata (denylist only).
    pub venue_asset_metadata_endpoints: HashMap<String, String>,

    /// Before any order is sent to OctoBot, read the pair's order rules
    /// (minimum cost, minimum quantity, quantity step) from the venue's
    /// public API at `venue_ticker_endpoints`, and hold an order the venue
    /// would refuse as below its minimum. Rules are cached per pair for an
    /// hour; when off or unreachable, `venue_min_order_cost_usd` still applies.
    pub venue_order_rules_enabled: bool,

    /// Smallest order cost in the quote currency (USDT), per OctoBot exchange
    /// name, for a minimum the venue enforces but does not publish. The
    /// effective minimum is the largest of this floor, the venue's published
    /// minimum cost and its minimum quantity at the order price. Bitget: 10
    /// USDT, set by the operator, since Bitget can refuse orders above the
    /// 1 USDT it publishes.
    /// Binance publishes what it enforces and has no floor. Non-positive
    /// values are dropped.
    pub venue_min_order_cost_usd: HashMap<String, f64>,

    /// Enable periodic pruning review of currently held non-stable assets.
    pub portfolio_pruning_enabled: bool,

    /// How often Gail reviews held symbols for potential selloff (seconds).
    pub portfolio_pruning_interval_seconds: u64,

    /// Minimum holding USD value required for a symbol to be considered in pruning.
    pub portfolio_pruning_min_holding_usd: f64,

    /// Include positive non-stable balances below the pruning value floor in
    /// review. These balances may be dust, but can still identify a symbol
    /// worth topping up or exiting when a valid market exists.
    pub portfolio_pruning_include_dust: bool,

    /// Number of held symbols to score with AI+Fuzzy in each pruning cycle.
    pub portfolio_pruning_candidate_pool_size: usize,

    /// Minimum bearish composite score required before auto-selling a held symbol.
    pub portfolio_pruning_min_composite_score: f64,

    /// Combined fuzzy+AI confidence required before placing a trade (0.0–1.0).
    pub fuzzy_confidence_threshold: f64,

    // -----------------------------------------------------------------------
    // Execution economics and freshness
    // -----------------------------------------------------------------------
    /// Maximum age of the market observation used to create a decision, at
    /// most [`MAX_MARKET_SNAPSHOT_TTL_SECONDS`].
    pub market_snapshot_ttl_seconds: f64,

    /// Maximum wall-clock age of a completed advisory decision at execution.
    pub advisory_ttl_seconds: f64,

    /// Maximum adverse price movement between decision and order submission.
    pub max_reprice_drift_bps: f64,

    /// Estimated one-way taker fee used by the pre-trade economics gate.
    pub estimated_fee_bps: f64,

    /// Estimated one-way slippage allowance used by the economics gate.
    pub estimated_slippage_bps: f64,

    /// Gross move represented by a perfect signal/confidence observation.
    pub expected_move_bps: f64,

    /// Required expected profit after fees, slippage, and calibration.
    pub minimum_net_edge_bps: f64,

    /// Reject exchange rerouting at execution time. The decision exchange must
    /// have a fresh, exchange-scoped balance and support the selected symbol.
    pub strict_exchange_selection: bool,

    /// Stable identifier for the only component permitted to create orders.
    /// It is persisted with intent leases for restart-safe idempotency.
    pub execution_authority: String,

    /// Duration of a durable in-flight order intent lease.
    pub execution_lease_seconds: f64,

    /// How often Gail refreshes its unified fill ledger from OctoBot.
    pub trade_history_sync_interval_seconds: u64,

    // -----------------------------------------------------------------------
    // Fixed-horizon outcome calibration
    // -----------------------------------------------------------------------
    /// Seconds after a fill at which fee-adjusted markout ROI is measured.
    pub markout_horizon_seconds: u64,

    /// Maximum persisted pending/resolved outcome observations.
    pub markout_ledger_size: usize,

    /// Minimum resolved samples before provider/symbol/regime calibration is
    /// allowed to alter expected edge and position size.
    pub markout_calibration_min_samples: usize,

    // -----------------------------------------------------------------------
    // Persistent quant shadow evaluation and guarded migration
    // -----------------------------------------------------------------------
    /// Evaluate deterministic quant candidates beside the LLM decision path.
    pub quant_shadow_enabled: bool,

    /// Fixed USDT markout horizon for paired LLM/quant comparisons.
    pub quant_shadow_horizon_seconds: u64,

    /// Additional time allowed to observe the exact venue/symbol after a
    /// markout becomes due before the pending comparison is discarded.
    pub quant_shadow_expiry_seconds: u64,

    /// Maximum pending and resolved quant evaluations retained in each ledger.
    pub quant_shadow_ledger_size: usize,

    /// Paired observations required before selecting a better parameter arm.
    pub quant_tuning_min_samples: usize,

    /// Actionable observations required for a parameter arm to be eligible.
    pub quant_tuning_min_actionable_samples: usize,

    /// Newly resolved observations between parameter-selection checks.
    pub quant_tuning_interval_samples: usize,

    /// Required risk-adjusted improvement before changing parameter arms.
    pub quant_tuning_min_outperformance_bps: f64,

    /// Paired non-overlapping observations required before quant can replace
    /// the LLM as the primary advisory implementation.
    pub quant_migration_min_samples: usize,

    /// Minimum quant trades within the migration comparison window.
    pub quant_migration_min_actionable_samples: usize,

    /// Bounded rolling comparison window for both tuning and migration.
    pub quant_migration_window_samples: usize,

    /// Required mean net-USDT advantage over the LLM path.
    pub quant_migration_min_outperformance_bps: f64,

    /// Maximum allowed increase in average losing-observation magnitude.
    pub quant_migration_max_downside_regression_bps: f64,

    /// Consecutive successful checks required before the persisted cutover.
    pub quant_migration_required_streak: usize,

    /// Modular native replay, calibration, allocation and alpha-sleeve
    /// settings.  This stack remains governed by the shadow migration gate.
    pub quantitative: QuantitativeConfig,

    /// Volatility-gated maker grid with its own one-minute loop. Off by
    /// default; paper (simulated fills) by default when on. Live mode needs
    /// an explicit `mode: live` and never switches itself on.
    pub maker_grid: MakerGridConfig,

    /// Keep a small BGB float so Bitget takes spot fees in BGB at a discount.
    /// Off by default.
    pub bgb_fee_float: BgbFeeFloatConfig,

    /// Template for Refiner research queries.
    /// Supports `{currency}`, `{exchange}`, `{date}` placeholders.
    pub research_query_template: String,

    /// Refiner RAG index name used for trading research lookups.
    pub research_index_name: String,

    /// Source-domain hints used to bias research queries (e.g. `bloomberg.com`).
    /// Gail fans out `site:<domain>` query variants in parallel.
    pub research_site_hints: Vec<String>,

    /// Maximum number of Refiner research queries to run in parallel per cycle.
    /// Includes the base query and any `site:<domain>` variants.
    pub research_max_parallel_queries: usize,

    /// How many top RAG results to request from Refiner.
    pub research_top_k: usize,

    /// Maximum entries kept in the in-memory activity log ring buffer.
    pub log_ring_size: usize,

    /// Maximum entries kept in the recent trades ring buffer.
    pub trade_ring_size: usize,

    /// Path to persist trading state snapshot (JSON).
    pub data_path: String,

    /// Weight given to the fuzzy engine output when blending with AI consensus (0.0–1.0).
    /// AI consensus weight = 1.0 - fuzzy_weight.
    pub fuzzy_weight: f64,

    // -----------------------------------------------------------------------
    // Historical ROI feedback
    // -----------------------------------------------------------------------
    /// Whether Gail should adapt live decisions based on historical buy/sell ROI outcomes.
    pub decision_roi_feedback_enabled: bool,

    /// Number of most recent executed trades to inspect for directional ROI feedback.
    pub decision_roi_feedback_lookback_trades: usize,

    /// Minimum directional samples required before ROI feedback is applied.
    pub decision_roi_feedback_min_samples: usize,

    /// Per-decision ROI target used for normalization, expressed as a percentage.
    pub decision_roi_feedback_target_roi_pct: f64,

    /// Maximum absolute signal adjustment applied by ROI feedback.
    pub decision_roi_feedback_max_signal_adjustment: f64,

    /// Maximum confidence penalty applied when historical ROI performance is poor.
    pub decision_roi_feedback_max_confidence_penalty: f64,

    /// Maximum confidence boost applied when historical ROI performance is strong.
    pub decision_roi_feedback_max_confidence_boost: f64,

    /// Timeout for OctoBot API calls (seconds).
    pub octobot_timeout_seconds: f64,

    /// Timeout for Refiner research calls (seconds).
    pub refiner_timeout_seconds: f64,

    /// Timeout for each AI advisor call (seconds).
    pub advisor_timeout_seconds: f64,

    // -----------------------------------------------------------------------
    // Incremental market datalake
    // -----------------------------------------------------------------------
    /// Whether Gail should persist incremental market snapshots and derive
    /// historical features from cumulative data.
    pub market_datalake_enabled: bool,

    /// JSONL path for incremental market snapshots.
    /// Empty means "derive from `data_path` parent directory".
    pub market_datalake_file_path: String,

    /// Retention horizon for persisted market snapshots (days).
    pub market_datalake_retention_days: u32,

    /// Bucket size (seconds) used for deduplicating snapshots per symbol.
    pub market_datalake_bucket_seconds: u64,

    /// Short momentum window used for historical feature extraction (minutes).
    pub market_datalake_short_window_minutes: u64,

    /// Mid momentum window used for historical feature extraction (hours).
    pub market_datalake_mid_window_hours: u64,

    /// Long momentum window used for historical feature extraction (days).
    pub market_datalake_long_window_days: u64,

    /// Minimum historical samples required before historical features are
    /// considered active for decisioning.
    pub market_datalake_min_samples: usize,

    /// Blend weight applied when mixing historical datalake features into
    /// fuzzy input normalization.
    pub market_datalake_feature_weight: f64,

    /// Whether a build-change bootstrap/backfill should run before normal
    /// incremental datalake collection.
    pub market_datalake_bootstrap_enabled: bool,

    /// Max symbols to include in one bootstrap/backfill run.
    pub market_datalake_bootstrap_symbol_limit: usize,

    /// Time frames requested during bootstrap backfill.
    pub market_datalake_bootstrap_time_frames: Vec<String>,

    /// Retry delay for failed bootstrap attempts (seconds).
    pub market_datalake_bootstrap_retry_seconds: u64,

    /// Seconds between dense snapshots of the markets trading advisories read
    /// (`0` disables it). The evaluation cycle alone observed each advised
    /// pair about once an hour; see [`super::market_sampler`]. The default
    /// keeps every gap under 300 s with room for fetch jitter, so a price
    /// within 5 minutes exists before any advisory and around any 1 h exit.
    pub market_sampler_interval_seconds: u64,

    /// How long after its last advisory a market keeps being densely
    /// sampled (seconds).
    pub market_sampler_advised_window_seconds: u64,

    /// Most markets one dense sampling tick requests, most recently advised
    /// first. Bounds the OctoBot reads per tick.
    pub market_sampler_max_pairs: usize,

    // -----------------------------------------------------------------------
    // Backtesting
    // -----------------------------------------------------------------------
    /// Whether to run periodic backtests as a safety check on the approach.
    pub backtesting_enabled: bool,

    /// How often Gail triggers an automatic backtest (seconds). Default: 3600 (hourly).
    pub backtest_interval_seconds: u64,

    /// Minimum profitability % required for the approach to be assessed as "viable".
    /// 0.0 means any positive return qualifies.  Set higher (e.g. 2.0) for stricter gating.
    pub backtest_profitability_threshold: f64,

    /// Explicit list of OctoBot `.data` file paths to use for backtesting.
    /// When empty, the bridge asks OctoBot for its available data files and uses
    /// all that match `backtest_symbols`.
    pub backtest_data_files: Vec<String>,

    /// Symbols to include in automatic data-file selection (empty = all available).
    pub backtest_symbols: Vec<String>,

    /// How many days of historical data to include in each backtest window.
    pub backtest_lookback_days: u32,

    /// Optional path to persist discovered OctoBot backtest `.data` files (JSON).
    /// Empty means "derive from `data_path` parent directory".
    pub backtest_data_catalog_path: String,

    /// Maximum age of the discovered backtest-data catalog (seconds) before
    /// Gail refreshes it from OctoBot.
    pub backtest_data_catalog_refresh_seconds: u64,

    /// Whether Gail may trigger OctoBot's historical data collector when
    /// no matching backtest `.data` files are available.
    pub backtest_data_collection_enabled: bool,

    /// Exchange used for OctoBot historical data-collector requests.
    pub backtest_data_collection_exchange: String,

    /// Time frames requested when Gail triggers OctoBot historical collection.
    pub backtest_data_collection_time_frames: Vec<String>,

    /// Cooldown between automatic OctoBot collector requests (seconds).
    pub backtest_data_collection_cooldown_seconds: u64,

    /// If `true` and the most recent backtest assessment is `Unprofitable`,
    /// the live trading loop will be paused automatically until the approach is reviewed.
    pub backtest_pause_on_failure: bool,

    /// Whether Gail is allowed to call OctoBot order-placement paths.
    pub live_execution_enabled: bool,

    /// When enabled, Gail promotes paper execution to live execution only
    /// after the current build has passed paper-intent and profitability
    /// gates. A failed/expired gate always falls back to paper or hold-only
    /// behavior; it never enables live orders by configuration accident.
    pub live_execution_auto_gate_enabled: bool,

    /// Require persisted paper evidence from the exact running build before
    /// any OctoBot order-placement path can be called.
    pub paper_qualification_required: bool,

    /// Completed evaluation cycles required in the paper observation window.
    pub paper_qualification_min_evaluations: u64,

    /// Actionable intents that must pass every read-only execution gate.
    pub paper_qualification_min_validated_intents: u64,

    /// Maximum age of a completed paper qualification.
    pub paper_qualification_validity_seconds: u64,

    /// Stricter qualification: at least one counted intent must have passed
    /// the advisor gate as well (source `signal`), not only shadow runs of
    /// gated decisions and overlay orders. Default false. The execution
    /// evidence in `/v1/trading/status` says when the data give a reason to
    /// turn it on; Gail never turns it on by itself.
    pub paper_qualification_require_ungated_intent: bool,

    /// The advisor risk gate: how it is calibrated and refitted.
    pub risk_gate: super::risk_gate::RiskGateConfig,

    /// Shadow-only mean-reversion arms.
    pub reversal: super::reversal::ReversalConfig,
}

impl Default for TradingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            octobot_base_url: String::new(),
            octobot_password: None,
            refiner_base_url: String::new(),
            refiner_api_token: None,
            admin_client_ids: vec!["pbisaacs".to_string()],
            evaluation_interval_seconds: 900,
            max_parallel_advisors: 3,
            max_parallel_symbol_evaluations: 2,
            // The local 35B providers have a measured steady-state EWMA near
            // 12 minutes. Allow 25% scheduling/queue headroom and accept the
            // first valid response from parallel independent advisors.
            advisor_round_timeout_seconds: 900.0,
            advisor_early_quorum: 1,
            advisory_candidate_limit: 8,
            advisor_prompt_variant: super::advisor::AdvisorPromptVariant::default()
                .as_str()
                .to_string(),
            advisor_prompt_variant_overrides: Vec::new(),
            micro_trade_max_usd: 25.0,
            micro_trade_min_usd: 1.0,
            max_open_positions: 40,
            min_trade_interval_seconds: 120,
            target_exchanges: Vec::new(),
            target_currencies: Vec::new(),
            token_discovery_enabled: true,
            token_discovery_interval_seconds: 1_800,
            token_discovery_snapshot_limit: 20,
            token_discovery_candidate_pool_size: 20,
            token_discovery_min_composite_score: 0.55,
            venue_tickers_enabled: true,
            venue_ticker_endpoints: default_venue_ticker_endpoints(),
            venue_ticker_refresh_seconds: 300.0,
            venue_ticker_timeout_seconds: 10.0,
            venue_max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            excluded_base_assets: Vec::new(),
            excluded_markets: Vec::new(),
            venue_asset_metadata_endpoints: default_venue_asset_endpoints(),
            venue_order_rules_enabled: true,
            venue_min_order_cost_usd: default_venue_min_order_cost_usd(),
            portfolio_pruning_enabled: true,
            portfolio_pruning_interval_seconds: 1_800,
            portfolio_pruning_min_holding_usd: 0.0,
            portfolio_pruning_include_dust: true,
            portfolio_pruning_candidate_pool_size: 64,
            portfolio_pruning_min_composite_score: 0.55,
            fuzzy_confidence_threshold: 0.65,
            market_snapshot_ttl_seconds: MAX_MARKET_SNAPSHOT_TTL_SECONDS,
            advisory_ttl_seconds: 120.0,
            max_reprice_drift_bps: 35.0,
            estimated_fee_bps: 10.0,
            estimated_slippage_bps: 12.0,
            expected_move_bps: 250.0,
            minimum_net_edge_bps: 15.0,
            strict_exchange_selection: true,
            execution_authority: "gail".to_string(),
            execution_lease_seconds: 180.0,
            trade_history_sync_interval_seconds: 900,
            markout_horizon_seconds: 900,
            markout_ledger_size: 2_000,
            markout_calibration_min_samples: 8,
            quant_shadow_enabled: true,
            quant_shadow_horizon_seconds: 900,
            quant_shadow_expiry_seconds: 3_600,
            quant_shadow_ledger_size: 2_000,
            quant_tuning_min_samples: 24,
            quant_tuning_min_actionable_samples: 6,
            quant_tuning_interval_samples: 8,
            quant_tuning_min_outperformance_bps: 5.0,
            quant_migration_min_samples: 96,
            quant_migration_min_actionable_samples: 16,
            quant_migration_window_samples: 240,
            quant_migration_min_outperformance_bps: 10.0,
            quant_migration_max_downside_regression_bps: 25.0,
            quant_migration_required_streak: 3,
            quantitative: QuantitativeConfig::default(),
            maker_grid: MakerGridConfig::default(),
            bgb_fee_float: BgbFeeFloatConfig::default(),
            research_query_template: "cryptocurrency market sentiment {currency} {exchange} {date}"
                .to_string(),
            research_index_name: "crypto".to_string(),
            research_site_hints: vec!["bloomberg.com".to_string()],
            research_max_parallel_queries: 3,
            research_top_k: 5,
            log_ring_size: 1000,
            trade_ring_size: 200,
            data_path: "./data/trading_state.json".to_string(),
            fuzzy_weight: 0.4,
            decision_roi_feedback_enabled: true,
            decision_roi_feedback_lookback_trades: 120,
            decision_roi_feedback_min_samples: 8,
            decision_roi_feedback_target_roi_pct: 1.0,
            decision_roi_feedback_max_signal_adjustment: 0.2,
            decision_roi_feedback_max_confidence_penalty: 0.35,
            decision_roi_feedback_max_confidence_boost: 0.1,
            octobot_timeout_seconds: 10.0,
            refiner_timeout_seconds: 15.0,
            advisor_timeout_seconds: 840.0,
            market_datalake_enabled: true,
            market_datalake_file_path: String::new(),
            market_datalake_retention_days: 365,
            market_datalake_bucket_seconds: 60,
            market_datalake_short_window_minutes: 60,
            market_datalake_mid_window_hours: 24,
            market_datalake_long_window_days: 60,
            market_datalake_min_samples: 8,
            market_datalake_feature_weight: 0.45,
            market_datalake_bootstrap_enabled: true,
            market_datalake_bootstrap_symbol_limit: 120,
            market_datalake_bootstrap_time_frames: vec![
                "1h".to_string(),
                "4h".to_string(),
                "1d".to_string(),
            ],
            market_datalake_bootstrap_retry_seconds: 1_800,
            market_sampler_interval_seconds: 240,
            market_sampler_advised_window_seconds: 86_400,
            market_sampler_max_pairs: 160,
            backtesting_enabled: true,
            backtest_interval_seconds: 3_600,
            backtest_profitability_threshold: 0.0,
            backtest_data_files: Vec::new(),
            backtest_symbols: Vec::new(),
            backtest_lookback_days: 30,
            backtest_data_catalog_path: String::new(),
            backtest_data_catalog_refresh_seconds: 900,
            backtest_data_collection_enabled: true,
            backtest_data_collection_exchange: "auto".to_string(),
            backtest_data_collection_time_frames: vec![
                "1h".to_string(),
                "4h".to_string(),
                "1d".to_string(),
            ],
            backtest_data_collection_cooldown_seconds: 900,
            backtest_pause_on_failure: false,
            live_execution_enabled: false,
            live_execution_auto_gate_enabled: true,
            paper_qualification_required: true,
            paper_qualification_min_evaluations: 100,
            paper_qualification_min_validated_intents: 5,
            paper_qualification_validity_seconds: 7 * 24 * 60 * 60,
            paper_qualification_require_ungated_intent: false,
            risk_gate: Default::default(),
            reversal: Default::default(),
        }
    }
}

impl TradingConfig {
    /// Select one replay policy for both scheduled and administrator requests.
    pub fn uses_native_backtest(&self) -> bool {
        self.quantitative.enabled && self.quantitative.native_backtest_enabled
    }

    /// Returns true if the minimum viable configuration is present to start the bridge.
    pub fn is_viable(&self) -> bool {
        self.enabled && !self.octobot_base_url.trim().is_empty()
    }

    /// Clamp and sanitise values after deserialisation.
    pub fn normalize(&mut self) {
        self.micro_trade_max_usd = self.micro_trade_max_usd.max(0.01);
        self.micro_trade_min_usd = self
            .micro_trade_min_usd
            .max(0.01)
            .min(self.micro_trade_max_usd);
        self.fuzzy_confidence_threshold = self.fuzzy_confidence_threshold.clamp(0.0, 1.0);
        self.fuzzy_weight = self.fuzzy_weight.clamp(0.0, 1.0);
        self.decision_roi_feedback_lookback_trades =
            self.decision_roi_feedback_lookback_trades.clamp(10, 5_000);
        self.decision_roi_feedback_min_samples = self
            .decision_roi_feedback_min_samples
            .clamp(2, self.decision_roi_feedback_lookback_trades.max(2));
        self.decision_roi_feedback_target_roi_pct =
            self.decision_roi_feedback_target_roi_pct.clamp(0.1, 50.0);
        self.decision_roi_feedback_max_signal_adjustment = self
            .decision_roi_feedback_max_signal_adjustment
            .clamp(0.0, 0.5);
        self.decision_roi_feedback_max_confidence_penalty = self
            .decision_roi_feedback_max_confidence_penalty
            .clamp(0.0, 0.95);
        self.decision_roi_feedback_max_confidence_boost = self
            .decision_roi_feedback_max_confidence_boost
            .clamp(0.0, 0.5);
        self.evaluation_interval_seconds = self.evaluation_interval_seconds.max(10);
        self.token_discovery_interval_seconds = self.token_discovery_interval_seconds.max(60);
        self.token_discovery_snapshot_limit = self.token_discovery_snapshot_limit.clamp(10, 2_000);
        self.token_discovery_candidate_pool_size =
            self.token_discovery_candidate_pool_size.clamp(1, 64);
        self.token_discovery_min_composite_score =
            self.token_discovery_min_composite_score.clamp(0.0, 2.0);
        // A refresh must land well inside the ticker age limit, or every
        // statistic would expire between refreshes.
        self.venue_ticker_refresh_seconds = if self.venue_ticker_refresh_seconds.is_finite() {
            self.venue_ticker_refresh_seconds.clamp(10.0, 300.0)
        } else {
            300.0
        };
        self.venue_ticker_timeout_seconds = if self.venue_ticker_timeout_seconds.is_finite() {
            self.venue_ticker_timeout_seconds.clamp(1.0, 60.0)
        } else {
            10.0
        };
        self.venue_max_quote_volume_btc_multiple =
            if !self.venue_max_quote_volume_btc_multiple.is_finite() {
                DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE
            } else if self.venue_max_quote_volume_btc_multiple <= 0.0 {
                0.0
            } else {
                self.venue_max_quote_volume_btc_multiple.clamp(1.0, 1_000.0)
            };
        let (excluded_base_assets, rejected) =
            normalize_excluded_base_assets(&self.excluded_base_assets);
        if !rejected.is_empty() {
            warn!(
                ?rejected,
                "trading.excluded_base_assets: ignored entries that are not 1-32 alphanumeric \
                 base-asset codes (name the asset, e.g. RNVDA, not a pair), or beyond {} entries",
                MAX_EXCLUDED_BASE_ASSETS
            );
        }
        self.excluded_base_assets = excluded_base_assets;
        self.venue_min_order_cost_usd =
            normalize_venue_min_order_costs(&self.venue_min_order_cost_usd);
        self.quantitative.regime_overlay.venue_min_order_usd =
            self.venue_min_order_cost_usd.clone();
        self.normalize_excluded_markets();
        self.risk_gate.normalize();
        self.reversal.normalize();
        self.portfolio_pruning_interval_seconds = self.portfolio_pruning_interval_seconds.max(60);
        self.portfolio_pruning_min_holding_usd = self.portfolio_pruning_min_holding_usd.max(0.0);
        self.portfolio_pruning_candidate_pool_size =
            self.portfolio_pruning_candidate_pool_size.clamp(1, 64);
        self.portfolio_pruning_min_composite_score =
            self.portfolio_pruning_min_composite_score.clamp(0.0, 2.0);
        self.max_parallel_advisors = self.max_parallel_advisors.clamp(1, 20);
        self.max_parallel_symbol_evaluations = self.max_parallel_symbol_evaluations.clamp(1, 16);
        self.advisor_timeout_seconds = self.advisor_timeout_seconds.clamp(5.0, 1_740.0);
        // Provider work must finish before the outer round deadline. Ranking,
        // parsing, and cancellation retain a bounded thirty-second margin.
        self.advisor_round_timeout_seconds = self
            .advisor_round_timeout_seconds
            .clamp(5.0, 1_800.0)
            .max((self.advisor_timeout_seconds + 30.0).min(1_800.0));
        self.advisor_early_quorum = self
            .advisor_early_quorum
            .clamp(1, self.max_parallel_advisors.max(1));
        self.advisory_candidate_limit = self.advisory_candidate_limit.clamp(1, 20);
        self.normalize_advisor_prompt_variants();
        if self.market_snapshot_ttl_seconds > MAX_MARKET_SNAPSHOT_TTL_SECONDS {
            warn!(
                configured_seconds = self.market_snapshot_ttl_seconds,
                used_seconds = MAX_MARKET_SNAPSHOT_TTL_SECONDS,
                "trading.market_snapshot_ttl_seconds is above its limit; the limit is used"
            );
        }
        self.market_snapshot_ttl_seconds = self
            .market_snapshot_ttl_seconds
            .clamp(1.0, MAX_MARKET_SNAPSHOT_TTL_SECONDS);
        self.advisory_ttl_seconds = self.advisory_ttl_seconds.clamp(1.0, 900.0);
        self.max_reprice_drift_bps = self.max_reprice_drift_bps.clamp(1.0, 2_500.0);
        self.estimated_fee_bps = self.estimated_fee_bps.clamp(0.0, 500.0);
        self.estimated_slippage_bps = self.estimated_slippage_bps.clamp(0.0, 500.0);
        self.expected_move_bps = self.expected_move_bps.clamp(1.0, 10_000.0);
        self.minimum_net_edge_bps = self.minimum_net_edge_bps.clamp(0.0, 2_500.0);
        self.execution_authority = self.execution_authority.trim().to_ascii_lowercase();
        if self.execution_authority.is_empty() {
            self.execution_authority = "gail".to_string();
        }
        self.execution_lease_seconds = self.execution_lease_seconds.clamp(30.0, 3_600.0);
        self.markout_horizon_seconds = self.markout_horizon_seconds.clamp(60, 86_400);
        self.markout_ledger_size = self.markout_ledger_size.clamp(100, 50_000);
        self.markout_calibration_min_samples = self.markout_calibration_min_samples.clamp(3, 1_000);
        self.quant_shadow_horizon_seconds = self.quant_shadow_horizon_seconds.clamp(60, 86_400);
        self.quant_shadow_expiry_seconds = self
            .quant_shadow_expiry_seconds
            .clamp(self.quant_shadow_horizon_seconds, 7 * 86_400);
        self.quant_shadow_ledger_size = self.quant_shadow_ledger_size.clamp(100, 50_000);
        self.quant_tuning_min_samples = self.quant_tuning_min_samples.clamp(3, 10_000);
        self.quant_tuning_min_actionable_samples = self
            .quant_tuning_min_actionable_samples
            .clamp(1, self.quant_tuning_min_samples);
        self.quant_tuning_interval_samples = self.quant_tuning_interval_samples.clamp(1, 1_000);
        self.quant_tuning_min_outperformance_bps =
            self.quant_tuning_min_outperformance_bps.clamp(0.0, 2_500.0);
        self.quant_migration_min_samples = self.quant_migration_min_samples.clamp(10, 10_000);
        self.quant_migration_min_actionable_samples = self
            .quant_migration_min_actionable_samples
            .clamp(1, self.quant_migration_min_samples);
        self.quant_migration_window_samples = self.quant_migration_window_samples.clamp(
            self.quant_migration_min_samples,
            self.quant_shadow_ledger_size,
        );
        self.quant_migration_min_outperformance_bps = self
            .quant_migration_min_outperformance_bps
            .clamp(0.0, 2_500.0);
        self.quant_migration_max_downside_regression_bps = self
            .quant_migration_max_downside_regression_bps
            .clamp(0.0, 2_500.0);
        self.quant_migration_required_streak = self.quant_migration_required_streak.clamp(1, 100);
        self.quantitative.normalise();
        self.maker_grid
            .normalise(self.micro_trade_min_usd, self.micro_trade_max_usd);
        self.bgb_fee_float.normalise();
        self.max_open_positions = self.max_open_positions.clamp(1, 50);
        self.log_ring_size = self.log_ring_size.clamp(10, 10_000);
        self.trade_ring_size = self.trade_ring_size.clamp(10, 5_000);
        self.octobot_timeout_seconds = self.octobot_timeout_seconds.max(1.0);
        self.trade_history_sync_interval_seconds =
            self.trade_history_sync_interval_seconds.clamp(60, 86_400);
        self.refiner_timeout_seconds = self.refiner_timeout_seconds.max(1.0);
        self.market_datalake_retention_days = self.market_datalake_retention_days.clamp(7, 3650);
        self.market_datalake_bucket_seconds = self.market_datalake_bucket_seconds.clamp(10, 3_600);
        self.market_datalake_short_window_minutes =
            self.market_datalake_short_window_minutes.clamp(5, 24 * 30);
        self.market_datalake_mid_window_hours =
            self.market_datalake_mid_window_hours.clamp(1, 24 * 120);
        self.market_datalake_long_window_days =
            self.market_datalake_long_window_days.clamp(1, 3650);
        self.market_datalake_min_samples = self.market_datalake_min_samples.clamp(3, 10_000);
        self.market_datalake_feature_weight = self.market_datalake_feature_weight.clamp(0.0, 1.0);
        self.market_datalake_bootstrap_symbol_limit =
            self.market_datalake_bootstrap_symbol_limit.clamp(5, 2_000);
        self.market_datalake_bootstrap_retry_seconds = self
            .market_datalake_bootstrap_retry_seconds
            .clamp(60, 86_400);
        if self.market_sampler_interval_seconds > 0 {
            self.market_sampler_interval_seconds =
                self.market_sampler_interval_seconds.clamp(30, 3_600);
        }
        self.market_sampler_advised_window_seconds = self
            .market_sampler_advised_window_seconds
            .clamp(3_600, 30 * 86_400);
        self.market_sampler_max_pairs = self.market_sampler_max_pairs.clamp(1, 500);
        let mut seen_bootstrap_time_frames: HashSet<String> = HashSet::new();
        self.market_datalake_bootstrap_time_frames = self
            .market_datalake_bootstrap_time_frames
            .iter()
            .map(|time_frame| time_frame.trim().to_string())
            .filter(|time_frame| !time_frame.is_empty())
            .filter(|time_frame| seen_bootstrap_time_frames.insert(time_frame.to_ascii_lowercase()))
            .collect();
        if self.market_datalake_bootstrap_time_frames.is_empty() {
            self.market_datalake_bootstrap_time_frames =
                vec!["1h".to_string(), "4h".to_string(), "1d".to_string()];
        }
        if self.research_query_template.trim().is_empty() {
            self.research_query_template =
                "cryptocurrency market sentiment {currency} {exchange} {date}".to_string();
        }
        if self.research_index_name.trim().is_empty() {
            self.research_index_name = "crypto".to_string();
        }
        self.research_max_parallel_queries = self.research_max_parallel_queries.clamp(1, 8);
        self.research_top_k = self.research_top_k.clamp(1, 25);
        let mut seen_site_hints: HashSet<String> = HashSet::new();
        self.research_site_hints = self
            .research_site_hints
            .iter()
            .map(|hint| hint.trim().to_string())
            .filter(|hint| !hint.is_empty())
            .filter(|hint| seen_site_hints.insert(hint.to_ascii_lowercase()))
            .collect();
        if self.data_path.trim().is_empty() {
            self.data_path = "./data/trading_state.json".to_string();
        }
        self.market_datalake_file_path = self.market_datalake_file_path.trim().to_string();
        if self.market_datalake_file_path.is_empty() {
            let fallback = Path::new(&self.data_path)
                .parent()
                .map(|parent| parent.join("market_datalake.jsonl"))
                .unwrap_or_else(|| "./data/market_datalake.jsonl".into());
            self.market_datalake_file_path = fallback.to_string_lossy().to_string();
        }
        if self.market_datalake_mid_window_hours * 60 <= self.market_datalake_short_window_minutes {
            self.market_datalake_mid_window_hours =
                (self.market_datalake_short_window_minutes / 60).saturating_add(1);
        }
        if self.market_datalake_long_window_days * 24 <= self.market_datalake_mid_window_hours {
            self.market_datalake_long_window_days =
                (self.market_datalake_mid_window_hours / 24).saturating_add(1);
        }
        self.backtest_profitability_threshold =
            self.backtest_profitability_threshold.clamp(-100.0, 100.0);
        self.backtest_interval_seconds = self.backtest_interval_seconds.max(300); // at least 5 min
        self.backtest_lookback_days = self.backtest_lookback_days.clamp(1, 365);
        self.backtest_data_catalog_path = self.backtest_data_catalog_path.trim().to_string();
        self.backtest_data_catalog_refresh_seconds =
            self.backtest_data_catalog_refresh_seconds.clamp(60, 86_400);
        self.backtest_data_collection_exchange = self
            .backtest_data_collection_exchange
            .trim()
            .to_ascii_lowercase();
        if self.backtest_data_collection_exchange.is_empty() {
            self.backtest_data_collection_exchange = "auto".to_string();
        }
        let mut seen_backtest_time_frames: HashSet<String> = HashSet::new();
        self.backtest_data_collection_time_frames = self
            .backtest_data_collection_time_frames
            .iter()
            .map(|time_frame| time_frame.trim().to_string())
            .filter(|time_frame| !time_frame.is_empty())
            .filter(|time_frame| seen_backtest_time_frames.insert(time_frame.to_ascii_lowercase()))
            .collect();
        if self.backtest_data_collection_time_frames.is_empty() {
            self.backtest_data_collection_time_frames =
                vec!["1h".to_string(), "4h".to_string(), "1d".to_string()];
        }
        self.backtest_data_collection_cooldown_seconds =
            self.backtest_data_collection_cooldown_seconds.max(60);
        self.paper_qualification_min_evaluations =
            self.paper_qualification_min_evaluations.clamp(1, 1_000_000);
        self.paper_qualification_min_validated_intents = self
            .paper_qualification_min_validated_intents
            .clamp(1, 100_000);
        self.paper_qualification_validity_seconds = self
            .paper_qualification_validity_seconds
            .clamp(300, 90 * 24 * 60 * 60);
    }
}

/// One advisor's exception to `trading.advisor_prompt_variant`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AdvisorPromptVariantOverride {
    /// Provider profile `name`, matched case-insensitively.
    pub provider: String,
    /// Prompt variant for that advisor, for example "v2".
    pub variant: String,
}

impl TradingConfig {
    /// Read the variant names as lower-case known variants. A typo must not
    /// stop the bridge or put an advisor on an unintended prompt, so unknown
    /// values fall back to the default prompt and are logged.
    /// Keep well-formed `exchange/BASE/QUOTE` entries, as lower-case venue and
    /// upper-case pair; drop and report the others.
    fn normalize_excluded_markets(&mut self) {
        let mut markets = Vec::new();
        for entry in std::mem::take(&mut self.excluded_markets) {
            let parts = entry.split('/').map(str::trim).collect::<Vec<_>>();
            let plain = |part: &&str| {
                !part.is_empty()
                    && part
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            };
            let [exchange, base, quote] = parts[..] else {
                warn!(entry = %entry, "trading.excluded_markets: expected exchange/BASE/QUOTE, entry ignored");
                continue;
            };
            if ![exchange, base, quote].iter().all(plain) {
                warn!(entry = %entry, "trading.excluded_markets: expected exchange/BASE/QUOTE, entry ignored");
                continue;
            }
            let market = format!(
                "{}/{}/{}",
                exchange.to_ascii_lowercase(),
                base.to_ascii_uppercase(),
                quote.to_ascii_uppercase()
            );
            if !markets.contains(&market) {
                markets.push(market);
            }
        }
        self.excluded_markets = markets;
    }

    fn normalize_advisor_prompt_variants(&mut self) {
        use super::advisor::AdvisorPromptVariant;
        self.advisor_prompt_variant =
            match AdvisorPromptVariant::parse(&self.advisor_prompt_variant) {
                Some(variant) => variant.as_str().to_string(),
                None => {
                    warn!(
                        variant = %self.advisor_prompt_variant,
                        "trading.advisor_prompt_variant: unknown variant, using v1"
                    );
                    AdvisorPromptVariant::default().as_str().to_string()
                }
            };
        let mut seen = HashSet::new();
        let mut overrides = Vec::new();
        for entry in std::mem::take(&mut self.advisor_prompt_variant_overrides) {
            let provider = entry.provider.trim().to_string();
            let Some(variant) = AdvisorPromptVariant::parse(&entry.variant) else {
                warn!(
                    provider = %provider,
                    variant = %entry.variant,
                    "trading.advisor_prompt_variant_overrides: unknown variant, entry ignored"
                );
                continue;
            };
            if provider.is_empty() {
                warn!("trading.advisor_prompt_variant_overrides: entry without a provider ignored");
                continue;
            }
            if !seen.insert(provider.to_ascii_lowercase()) {
                warn!(
                    provider = %provider,
                    "trading.advisor_prompt_variant_overrides: repeated provider, first entry kept"
                );
                continue;
            }
            overrides.push(AdvisorPromptVariantOverride {
                provider,
                variant: variant.as_str().to_string(),
            });
        }
        self.advisor_prompt_variant_overrides = overrides;
    }
}

/// Runtime-mutable overrides for TradingConfig, settable via the API without restarting Gail.
#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq)]
#[serde(default)]
pub struct TradingConfigOverride {
    pub evaluation_interval_seconds: Option<u64>,
    pub micro_trade_max_usd: Option<f64>,
    pub micro_trade_min_usd: Option<f64>,
    pub max_open_positions: Option<usize>,
    pub fuzzy_confidence_threshold: Option<f64>,
    pub fuzzy_weight: Option<f64>,
    pub decision_roi_feedback_target_roi_pct: Option<f64>,
    pub decision_roi_feedback_max_signal_adjustment: Option<f64>,
    pub decision_roi_feedback_max_confidence_penalty: Option<f64>,
    pub decision_roi_feedback_max_confidence_boost: Option<f64>,
    pub target_exchanges: Option<Vec<String>>,
    pub target_currencies: Option<Vec<String>>,
    /// Replaces `trading.quantitative.regime_overlay.excluded_assets` while
    /// set: the base assets the regime overlay leaves alone. `[]` excludes
    /// nothing, even if the configuration lists assets; unset (`null` or
    /// omitted) uses the configuration. Checked by [`Self::validate`].
    pub regime_overlay_excluded_assets: Option<Vec<String>>,
}

impl TradingConfigOverride {
    /// Check an override sent to `POST /v1/trading/config` and normalise it
    /// in place. Returns why it is refused; nothing is stored then.
    pub fn validate(&mut self) -> Result<(), String> {
        if let Some(entries) = self.regime_overlay_excluded_assets.as_mut() {
            *entries = super::quantitative::regime::validate_excluded_assets(entries)
                .map_err(|error| format!("regime_overlay_excluded_assets: {error}"))?;
        }
        Ok(())
    }
}
