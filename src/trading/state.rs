use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tokio::{fs, sync::Mutex};
use tracing::{debug, warn};
use uuid::Uuid;

use super::backtest::BacktestSummary;
use super::config::TradingConfigOverride;
use super::octobot::{ExchangeCircuitState, OctobotExchange, OctobotOrder, OctobotPortfolio};
use super::outcomes::OutcomeLedger;
use super::qualification::PaperQualificationState;
use super::quant::QuantMigrationState;
use super::quantitative::backtest::NativeBacktestReport;
use super::quantitative::calibration::MultiHorizonCalibrationState;
use super::quantitative::sleeves::{AlphaSleevesState, LlmRiskOverlayState};
use super::quantitative::telemetry::ExecutionTelemetryState;
use crate::{adaptive_schema, adaptive_schema::AdaptiveApiSchema};

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Log entry
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TradingLogEntry {
    pub ts: f64,
    pub level: String,
    pub category: String,
    pub message: String,
    #[serde(default)]
    pub context: serde_json::Value,
}

impl Default for TradingLogEntry {
    fn default() -> Self {
        Self {
            ts: 0.0,
            level: String::new(),
            category: String::new(),
            message: String::new(),
            context: serde_json::Value::Null,
        }
    }
}

impl TradingLogEntry {
    pub fn new(
        level: impl Into<String>,
        category: impl Into<String>,
        message: impl Into<String>,
        context: serde_json::Value,
    ) -> Self {
        Self {
            ts: now_ts(),
            level: level.into(),
            category: category.into(),
            message: message.into(),
            context,
        }
    }
}

// ---------------------------------------------------------------------------
// Trade action
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TradeAction {
    Buy,
    Sell,
    Hold,
    StrongBuy,
    StrongSell,
    Cancel,
}

impl std::fmt::Display for TradeAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Buy => write!(f, "buy"),
            Self::Sell => write!(f, "sell"),
            Self::Hold => write!(f, "hold"),
            Self::StrongBuy => write!(f, "strong_buy"),
            Self::StrongSell => write!(f, "strong_sell"),
            Self::Cancel => write!(f, "cancel"),
        }
    }
}

// ---------------------------------------------------------------------------
// Executed trade record
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutedTrade {
    pub ts: f64,
    pub exchange: String,
    pub symbol: String,
    pub action: TradeAction,
    pub amount_usd: f64,
    pub price: Option<f64>,
    pub order_id: Option<String>,
    pub confidence: f64,
    pub rationale: String,
    pub ai_votes: serde_json::Value,
    pub fuzzy_confidence: f64,
    pub ai_confidence: f64,
    /// Provenance of the fill.  Older persisted Gail fills default to Gail
    /// ownership; imported records are explicitly marked as OctoBot history.
    #[serde(default)]
    pub source: TradeRecordSource,
}

fn trade_identity(trade: &ExecutedTrade) -> String {
    if let Some(order_id) = trade.order_id.as_deref().filter(|id| !id.trim().is_empty()) {
        return format!("order:{}:{}", trade.exchange.to_ascii_lowercase(), order_id);
    }
    format!(
        "fallback:{:.3}|{}|{}|{}|{:.8}|{:.8}",
        trade.ts,
        trade.exchange.to_ascii_lowercase(),
        trade.symbol.to_ascii_uppercase(),
        trade.action,
        trade.amount_usd,
        trade.price.unwrap_or_default()
    )
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TradeRecordSource {
    #[default]
    Gail,
    OctobotImported,
}

/// Durable ownership record for an economic order intent.
///
/// Unlike the previous process-local timestamp map, this value is serialized
/// before order submission. A restarted bridge therefore observes the lease
/// and cannot immediately repeat an ambiguous or still-running order.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExecutionIntentClaim {
    pub authority: String,
    pub claimed_at: f64,
    pub expires_at: f64,
}

// ---------------------------------------------------------------------------
// Override request
// ---------------------------------------------------------------------------

/// One operator trade request from `POST /v1/trading/override`.
///
/// While pending it replaces the decision pipeline for the next evaluation.
/// It is attempted once and then cleared whatever the outcome; see
/// `attempt_operator_override` in `trading/mod.rs`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TradeOverride {
    pub action: TradeAction,
    pub exchange: Option<String>,
    pub symbol: Option<String>,
    pub amount_usd: Option<f64>,
    pub reason: Option<String>,
    pub issued_at: f64,
    pub issued_by: String,
}

impl TradeOverride {
    /// Whether `other` is the same operator request (bitwise on floats, so a
    /// request always matches itself).
    pub fn is_same_request(&self, other: &Self) -> bool {
        self.action == other.action
            && self.exchange == other.exchange
            && self.symbol == other.symbol
            && self.amount_usd.map(f64::to_bits) == other.amount_usd.map(f64::to_bits)
            && self.reason == other.reason
            && self.issued_at.to_bits() == other.issued_at.to_bits()
            && self.issued_by == other.issued_by
    }
}

// ---------------------------------------------------------------------------
// Backtest auto-tuning trial state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BacktestAutoTuneTrial {
    pub started_at: f64,
    pub history_len_at_start: usize,
    pub baseline_mean_profit_pct: f64,
    pub baseline_median_profit_pct: f64,
    pub baseline_samples: usize,
    pub previous_overrides: Option<TradingConfigOverride>,
    pub candidate_overrides: TradingConfigOverride,
    pub trigger_assessment: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct BacktestAutoTuneState {
    pub active_trial: Option<BacktestAutoTuneTrial>,
    pub cooldown_until: Option<f64>,
    pub last_action: Option<String>,
    pub last_action_at: Option<f64>,
}

// ---------------------------------------------------------------------------
// Runtime status snapshot (lightweight, for status endpoint)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TradingStatusSnapshot {
    pub enabled: bool,
    pub paused: bool,
    pub last_evaluation_at: Option<f64>,
    pub last_trade_at: Option<f64>,
    pub evaluation_count: u64,
    pub trade_count: u64,
    pub open_positions: usize,
    pub last_error: Option<String>,
    pub has_pending_override: bool,
    pub config_overrides_active: bool,
    pub last_backtest_assessment: Option<String>,
    pub last_backtest_at: Option<f64>,
    pub api_schema_version: u64,
    pub api_schema_hints: usize,
    pub recent_api_adjustments: usize,
    pub active_intent_leases: usize,
    pub pending_markouts: usize,
    pub resolved_markouts: usize,
    pub quant_mode: String,
    pub quant_active_parameter_id: String,
    pub quant_pending_evaluations: usize,
    pub quant_resolved_evaluations: usize,
    pub quant_promotion_streak: usize,
    pub native_quant_validation_qualified: Option<bool>,
    pub execution_telemetry_observations: usize,
    pub paper_build_revision: String,
    pub paper_observed_evaluations: u64,
    pub paper_validated_intents: u64,
    pub paper_duplicate_intents_rejected: u64,
    pub paper_qualified_at: Option<f64>,
    pub alpha_sleeve_actionable_recommendations: usize,
    pub alpha_sleeve_pending_markouts: usize,
    pub alpha_sleeve_resolved_markouts: usize,
    pub llm_risk_overlay_expires_at: Option<f64>,
    pub llm_risk_overlay_score: Option<f64>,
    pub llm_risk_overlay_veto: bool,
}

// ---------------------------------------------------------------------------
// TradingState — shared across bridge loop and HTTP handlers
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
pub struct TradingState {
    pub paused: bool,
    pub last_evaluation_at: Option<f64>,
    pub last_trade_at: Option<f64>,
    pub evaluation_count: u64,
    pub trade_count: u64,
    pub pending_override: Option<TradeOverride>,
    pub current_portfolio: Option<OctobotPortfolio>,
    pub open_positions: Vec<OctobotOrder>,
    pub available_exchanges: Vec<OctobotExchange>,
    /// Exchange-scoped circuit breakers are durable so a restart preserves a
    /// venue cooldown after repeated API failures.
    #[serde(default)]
    pub exchange_circuit: HashMap<String, ExchangeCircuitState>,
    pub recent_trades: VecDeque<ExecutedTrade>,
    /// Complete unified fill history, including pre-Gail OctoBot records.
    #[serde(default)]
    pub trade_history: VecDeque<ExecutedTrade>,
    pub activity_log: VecDeque<TradingLogEntry>,
    pub last_error: Option<String>,
    pub config_overrides: Option<TradingConfigOverride>,
    pub log_ring_size: usize,
    pub trade_ring_size: usize,
    /// Most recent backtesting run result.
    pub last_backtest: Option<BacktestSummary>,
    /// Prevents overlapping historical replays from competing for the same
    /// OctoBot/Gail data and producing misleading duplicate snapshots.
    #[serde(default)]
    pub backtest_in_progress: bool,
    /// Ring buffer of historical backtest summaries (most recent last).
    pub backtest_history: VecDeque<BacktestSummary>,
    /// Runtime state for guarded backtest-driven strategy tuning.
    #[serde(default)]
    pub backtest_auto_tune: BacktestAutoTuneState,
    /// Adaptive reference of OctoBot API endpoint shapes and semantic hints.
    #[serde(default)]
    pub api_schema: AdaptiveApiSchema,
    /// Fingerprints for external OctoBot log rows already copied into Gail's log.
    #[serde(default)]
    pub observed_external_log_fingerprints: VecDeque<String>,
    /// Durable economic order intent leases, persisted before a mutating call.
    #[serde(default)]
    pub in_flight_order_intents: HashMap<String, ExecutionIntentClaim>,
    /// Fixed-horizon, fee-adjusted outcomes used for live calibration.
    #[serde(default)]
    pub outcome_ledger: OutcomeLedger,
    /// Durable shadow comparisons, selected quant parameters, and migration
    /// mode. This is restored before the evaluation loop starts.
    #[serde(default)]
    pub quant_migration: QuantMigrationState,
    /// Most recent Gail-native replay result.  This is deliberately distinct
    /// from OctoBot's strategy report.
    #[serde(default)]
    pub last_native_quant_backtest: Option<NativeBacktestReport>,
    /// Persistent multi-horizon observations used by the executable-edge gate.
    #[serde(default)]
    pub quant_edge_calibration: MultiHorizonCalibrationState,
    /// Observed fill slippage used to replace static execution assumptions.
    #[serde(default)]
    pub execution_telemetry: ExecutionTelemetryState,
    /// Read-only execution evidence that must qualify the current build before
    /// external order mutation is permitted.
    #[serde(default)]
    pub paper_qualification: PaperQualificationState,
    /// Persistent observations and recommendations from diversifying sleeves.
    #[serde(default)]
    pub alpha_sleeves: AlphaSleevesState,
    /// Last reliable LLM risk view. Its expiry is checked before every use.
    #[serde(default)]
    pub llm_risk_overlay: LlmRiskOverlayState,
}

impl TradingState {
    /// Count economically held, non-cash assets. Open orders are deliberately
    /// excluded: an order is not a position, and treating the two as the same
    /// caused both premature gating and unbounded exposure after filled orders.
    pub fn open_position_count(&self) -> usize {
        let Some(portfolio) = self.current_portfolio.as_ref() else {
            return 0;
        };
        portfolio
            .currencies
            .iter()
            .filter(|(asset, balance)| {
                !is_cash_asset(asset)
                    && balance.total.is_finite()
                    && balance.total > 0.0
                    // Without a reliable USD valuation we cannot establish
                    // that the asset is an economically meaningful position.
                    // Do not let unvalued dust block new entries.
                    && balance
                        .value_usd
                        .is_some_and(|value| value.is_finite() && value > 0.01)
            })
            .count()
    }

    pub fn new(log_ring_size: usize, trade_ring_size: usize) -> Self {
        Self {
            paused: false,
            last_evaluation_at: None,
            last_trade_at: None,
            evaluation_count: 0,
            trade_count: 0,
            pending_override: None,
            current_portfolio: None,
            open_positions: Vec::new(),
            available_exchanges: Vec::new(),
            exchange_circuit: HashMap::new(),
            recent_trades: VecDeque::with_capacity(trade_ring_size),
            trade_history: VecDeque::new(),
            activity_log: VecDeque::with_capacity(log_ring_size),
            last_error: None,
            config_overrides: None,
            log_ring_size,
            trade_ring_size,
            last_backtest: None,
            backtest_in_progress: false,
            backtest_history: VecDeque::with_capacity(20),
            backtest_auto_tune: BacktestAutoTuneState::default(),
            api_schema: AdaptiveApiSchema::default(),
            observed_external_log_fingerprints: VecDeque::with_capacity(500),
            in_flight_order_intents: HashMap::new(),
            outcome_ledger: OutcomeLedger::default(),
            quant_migration: QuantMigrationState::default(),
            last_native_quant_backtest: None,
            quant_edge_calibration: MultiHorizonCalibrationState::default(),
            execution_telemetry: ExecutionTelemetryState::default(),
            paper_qualification: PaperQualificationState::default(),
            alpha_sleeves: AlphaSleevesState::default(),
            llm_risk_overlay: LlmRiskOverlayState::default(),
        }
    }

    pub fn log(
        &mut self,
        level: impl Into<String>,
        category: impl Into<String>,
        message: impl Into<String>,
        context: serde_json::Value,
    ) {
        if self.activity_log.len() >= self.log_ring_size {
            self.activity_log.pop_front();
        }
        self.activity_log
            .push_back(TradingLogEntry::new(level, category, message, context));
    }

    pub fn log_info(&mut self, category: impl Into<String>, message: impl Into<String>) {
        self.log("info", category, message, serde_json::Value::Null);
    }

    pub fn log_warn(&mut self, category: impl Into<String>, message: impl Into<String>) {
        self.log("warn", category, message, serde_json::Value::Null);
    }

    pub fn log_error(&mut self, category: impl Into<String>, message: impl Into<String>) {
        let msg: String = message.into();
        self.last_error = Some(msg.clone());
        self.log("error", category, msg, serde_json::Value::Null);
    }

    pub fn record_trade(&mut self, trade: ExecutedTrade) {
        self.last_trade_at = Some(trade.ts);
        self.trade_count += 1;
        self.append_trade_history(trade.clone());
        self.append_recent_trade(trade);
    }

    /// Merge OctoBot's complete execution history into Gail's durable ledger.
    /// Stable OctoBot order IDs make repeated startup/periodic imports
    /// idempotent, while the fallback fingerprint handles older rows without
    /// an ID.  Imported rows do not increment Gail's own execution counter.
    pub fn import_trade_history<I>(&mut self, trades: I) -> usize
    where
        I: IntoIterator<Item = ExecutedTrade>,
    {
        let mut seen = self
            .trade_history
            .iter()
            .map(trade_identity)
            .collect::<HashSet<_>>();
        let mut imported = 0;
        for trade in trades {
            let identity = trade_identity(&trade);
            if !seen.insert(identity) {
                continue;
            }
            self.trade_history.push_back(trade);
            imported += 1;
        }
        if imported > 0 {
            let mut ordered = self.trade_history.drain(..).collect::<Vec<_>>();
            ordered.sort_by(|left, right| left.ts.total_cmp(&right.ts));
            self.trade_history = ordered.into_iter().collect();
            self.rebuild_recent_trades();
        }
        imported
    }

    pub fn trade_history_len(&self) -> usize {
        self.trade_history.len()
    }

    fn append_trade_history(&mut self, trade: ExecutedTrade) {
        let identity = trade_identity(&trade);
        if let Some(existing) = self
            .trade_history
            .iter_mut()
            .find(|existing| trade_identity(existing) == identity)
        {
            if existing.source == TradeRecordSource::OctobotImported
                && trade.source == TradeRecordSource::Gail
            {
                *existing = trade;
            }
        } else {
            self.trade_history.push_back(trade);
        }
    }

    fn append_recent_trade(&mut self, trade: ExecutedTrade) {
        if self.recent_trades.len() >= self.trade_ring_size {
            self.recent_trades.pop_front();
        }
        self.recent_trades.push_back(trade);
    }

    fn rebuild_recent_trades(&mut self) {
        self.recent_trades = self
            .trade_history
            .iter()
            .rev()
            .take(self.trade_ring_size)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
    }

    pub fn status_snapshot(&self, enabled: bool) -> TradingStatusSnapshot {
        TradingStatusSnapshot {
            enabled,
            paused: self.paused,
            last_evaluation_at: self.last_evaluation_at,
            last_trade_at: self.last_trade_at,
            evaluation_count: self.evaluation_count,
            trade_count: self.trade_count,
            open_positions: self.open_position_count(),
            last_error: self.last_error.clone(),
            has_pending_override: self.pending_override.is_some(),
            config_overrides_active: self.config_overrides.is_some(),
            last_backtest_assessment: self
                .last_backtest
                .as_ref()
                .map(|b| b.assessment.to_string()),
            last_backtest_at: self.last_backtest.as_ref().map(|b| b.run_at),
            api_schema_version: self.api_schema.version,
            api_schema_hints: self.api_schema.semantic_hints.len(),
            recent_api_adjustments: self.api_schema.recent_adjustments.len(),
            active_intent_leases: self.in_flight_order_intents.len(),
            pending_markouts: self
                .outcome_ledger
                .observations
                .iter()
                .filter(|item| item.resolved_at.is_none())
                .count(),
            resolved_markouts: self
                .outcome_ledger
                .observations
                .iter()
                .filter(|item| item.resolved_at.is_some())
                .count(),
            quant_mode: self.quant_migration.mode.as_str().to_string(),
            quant_active_parameter_id: self.quant_migration.active_parameter_id.clone(),
            quant_pending_evaluations: self.quant_migration.pending.len(),
            quant_resolved_evaluations: self.quant_migration.resolved.len(),
            quant_promotion_streak: self.quant_migration.promotion_streak,
            native_quant_validation_qualified: self
                .last_native_quant_backtest
                .as_ref()
                .map(|report| report.promotion_qualified),
            execution_telemetry_observations: self.execution_telemetry.observations.len(),
            paper_build_revision: self.paper_qualification.build_revision.clone(),
            paper_observed_evaluations: self.paper_qualification.observed_evaluations,
            paper_validated_intents: self.paper_qualification.validated_intents,
            paper_duplicate_intents_rejected: self.paper_qualification.duplicate_intents_rejected,
            paper_qualified_at: self.paper_qualification.qualified_at,
            alpha_sleeve_actionable_recommendations: self
                .alpha_sleeves
                .latest_recommendations
                .iter()
                .filter(|recommendation| recommendation.actionable)
                .count(),
            alpha_sleeve_pending_markouts: self.alpha_sleeves.pending.len(),
            alpha_sleeve_resolved_markouts: self.alpha_sleeves.resolved.len(),
            llm_risk_overlay_expires_at: self.llm_risk_overlay.expires_at,
            llm_risk_overlay_score: self
                .llm_risk_overlay
                .updated_at
                .map(|_| self.llm_risk_overlay.risk_score),
            llm_risk_overlay_veto: self.llm_risk_overlay.veto,
        }
    }

    /// Store a backtest result.  Maintains a ring buffer of up to 20 historical runs.
    pub fn record_backtest(&mut self, summary: BacktestSummary) {
        if self.backtest_history.len() >= 20 {
            self.backtest_history.pop_front();
        }
        self.backtest_history.push_back(summary.clone());
        self.last_backtest = Some(summary);
        self.backtest_in_progress = false;
    }

    /// Take any pending override and clear it from the state.
    pub fn take_override(&mut self) -> Option<TradeOverride> {
        self.pending_override.take()
    }

    /// Clear `pending_override` if it is still `attempted`. Returns `false`
    /// when the operator replaced it while the attempt was running; the newer
    /// override then stays pending for the next evaluation.
    pub fn clear_attempted_override(&mut self, attempted: &TradeOverride) -> bool {
        let still_pending = self
            .pending_override
            .as_ref()
            .is_some_and(|pending| pending.is_same_request(attempted));
        if still_pending {
            self.pending_override = None;
        }
        still_pending
    }

    pub fn remember_external_log(&mut self, fingerprint: String) -> bool {
        if self
            .observed_external_log_fingerprints
            .iter()
            .any(|existing| existing == &fingerprint)
        {
            return false;
        }
        if self.observed_external_log_fingerprints.len() >= 500 {
            self.observed_external_log_fingerprints.pop_front();
        }
        self.observed_external_log_fingerprints
            .push_back(fingerprint);
        true
    }
}

fn is_cash_asset(asset: &str) -> bool {
    matches!(
        asset.trim().to_ascii_uppercase().as_str(),
        "USD" | "USDT" | "USDC" | "BUSD" | "DAI" | "EUR" | "GBP"
    )
}

// ---------------------------------------------------------------------------
// Shared handle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SharedTradingState(pub Arc<Mutex<TradingState>>, Arc<Mutex<()>>);

impl SharedTradingState {
    pub fn new(log_ring_size: usize, trade_ring_size: usize) -> Self {
        Self(
            Arc::new(Mutex::new(TradingState::new(
                log_ring_size,
                trade_ring_size,
            ))),
            Arc::new(Mutex::new(())),
        )
    }

    pub async fn log(
        &self,
        level: impl Into<String>,
        category: impl Into<String>,
        message: impl Into<String>,
        context: serde_json::Value,
    ) {
        let mut state = self.0.lock().await;
        state.log(level, category, message, context);
    }

    pub async fn log_info(&self, category: impl Into<String>, message: impl Into<String>) {
        let mut state = self.0.lock().await;
        state.log_info(category, message);
    }

    pub async fn log_warn(&self, category: impl Into<String>, message: impl Into<String>) {
        let mut state = self.0.lock().await;
        state.log_warn(category, message);
    }

    pub async fn log_error(&self, category: impl Into<String>, message: impl Into<String>) {
        let mut state = self.0.lock().await;
        state.log_error(category, message);
    }

    /// Persist state snapshot to disk asynchronously (best-effort).
    pub async fn persist(&self, path: &PathBuf) {
        if let Err(err) = self.persist_checked(path).await {
            warn!(
                "trading: failed to persist state to {}: {err}",
                path.display()
            );
        }
    }

    /// Atomically persist state and report failure to safety-critical callers.
    ///
    /// Most periodic snapshots are best-effort, but order execution must prove
    /// its intent lease is durable before invoking a mutating endpoint.
    pub async fn persist_checked(&self, path: &PathBuf) -> Result<(), String> {
        // Serialize writers so an older concurrent snapshot cannot rename over
        // a newer fill/evaluation snapshot after finishing its disk write.
        let _persist_guard = self.1.lock().await;
        let snapshot = {
            let state = self.0.lock().await;
            serde_json::to_string_pretty(&*state)
                .map_err(|err| format!("failed to serialise state: {err}"))?
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).await.map_err(|err| {
                format!(
                    "failed to create state directory {}: {err}",
                    parent.display()
                )
            })?;
        }
        let file_name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("trading_state.json");
        let temporary_path = path.with_file_name(format!(".{file_name}.{}.tmp", Uuid::new_v4()));
        fs::write(&temporary_path, snapshot).await.map_err(|err| {
            format!(
                "failed to write temporary state {}: {err}",
                temporary_path.display()
            )
        })?;
        if let Err(err) = fs::rename(&temporary_path, path).await {
            let _ = fs::remove_file(&temporary_path).await;
            return Err(format!(
                "failed to atomically replace state {}: {err}",
                path.display()
            ));
        }
        debug!("trading: state persisted to {}", path.display());
        Ok(())
    }

    /// Restore state from disk if the file exists (best-effort, partial restore).
    pub async fn restore(&self, path: &PathBuf) {
        match fs::read_to_string(path).await {
            Ok(raw) => match parse_persisted_state(&raw) {
                Ok((restored, repaired_snapshot)) => {
                    let mut state = self.0.lock().await;
                    // Restore durable decisions and history, but not ephemeral
                    // exchange observations/positions which are refreshed from
                    // OctoBot after startup. A persisted pause is deliberate
                    // operator state and must survive a reboot fail-closed.
                    state.paused = restored.paused;
                    state.evaluation_count = restored.evaluation_count;
                    state.trade_count = restored.trade_count;
                    state.last_evaluation_at = restored.last_evaluation_at;
                    state.last_trade_at = restored.last_trade_at;
                    let restored_recent_trades = restored.recent_trades;
                    state.recent_trades = restored_recent_trades.clone();
                    state.activity_log = restored.activity_log;
                    state.config_overrides = restored.config_overrides;
                    state.last_backtest = restored.last_backtest;
                    state.backtest_history = restored.backtest_history;
                    state.backtest_auto_tune = restored.backtest_auto_tune;
                    state.api_schema = restored.api_schema;
                    state.exchange_circuit = restored.exchange_circuit;
                    state.trade_history = if restored.trade_history.is_empty() {
                        restored_recent_trades
                    } else {
                        restored.trade_history
                    };
                    state.rebuild_recent_trades();
                    state.observed_external_log_fingerprints =
                        restored.observed_external_log_fingerprints;
                    state.in_flight_order_intents = restored.in_flight_order_intents;
                    state.outcome_ledger = restored.outcome_ledger;
                    state.quant_migration = restored.quant_migration;
                    state.quant_migration.normalize();
                    state.last_native_quant_backtest = restored.last_native_quant_backtest;
                    state.quant_edge_calibration = restored.quant_edge_calibration;
                    state.execution_telemetry = restored.execution_telemetry;
                    state.paper_qualification = restored.paper_qualification;
                    state.alpha_sleeves = restored.alpha_sleeves;
                    state.llm_risk_overlay = restored.llm_risk_overlay;
                    state.log_info("startup", "Restored trading state from disk");
                    drop(state);
                    if let Some(snapshot) = repaired_snapshot {
                        warn!(
                            "trading: repaired legacy persisted state format in {}",
                            path.display()
                        );
                        if let Err(err) = fs::write(path, snapshot).await {
                            warn!(
                                "trading: failed to write repaired state to {}: {}",
                                path.display(),
                                err
                            );
                        }
                    }
                }
                Err(err) => {
                    warn!(
                        "trading: failed to parse persisted state from {}: {}",
                        path.display(),
                        err
                    );
                }
            },
            Err(_) => {
                debug!("trading: no persisted state found at {}", path.display());
            }
        }
    }
}

fn parse_persisted_state(raw: &str) -> Result<(TradingState, Option<String>), serde_json::Error> {
    let mut payload = serde_json::from_str::<serde_json::Value>(raw)?;
    let legacy_repaired = repair_legacy_state_payload(&mut payload);
    let mut state = serde_json::from_value::<TradingState>(payload.clone())?;
    let schema_repaired = adaptive_schema::repair_saturated_schema_counters(&mut state.api_schema);
    if schema_repaired {
        if let Some(root) = payload.as_object_mut() {
            root.insert(
                "api_schema".to_string(),
                serde_json::to_value(&state.api_schema)?,
            );
        }
    }
    let repaired_snapshot = if legacy_repaired || schema_repaired {
        Some(serde_json::to_string_pretty(&payload)?)
    } else {
        None
    };
    Ok((state, repaired_snapshot))
}

fn repair_legacy_state_payload(payload: &mut serde_json::Value) -> bool {
    let Some(root) = payload.as_object_mut() else {
        return false;
    };
    let mut repaired = false;

    if let Some(activity_log) = root
        .get_mut("activity_log")
        .and_then(serde_json::Value::as_array_mut)
    {
        for entry in activity_log {
            let Some(entry) = entry.as_object_mut() else {
                continue;
            };
            if !entry.contains_key("context") {
                entry.insert("context".to_string(), serde_json::Value::Null);
                repaired = true;
            }
        }
    }

    if !root.contains_key("api_schema") {
        root.insert("api_schema".to_string(), serde_json::json!({}));
        repaired = true;
    }
    if !root.contains_key("observed_external_log_fingerprints") {
        root.insert(
            "observed_external_log_fingerprints".to_string(),
            serde_json::json!([]),
        );
        repaired = true;
    }
    if !root.contains_key("backtest_auto_tune") {
        root.insert("backtest_auto_tune".to_string(), serde_json::json!({}));
        repaired = true;
    }

    repaired
}
