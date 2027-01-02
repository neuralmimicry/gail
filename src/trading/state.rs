use std::{
    collections::{HashMap, HashSet, VecDeque},
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::{fs, sync::Mutex};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use super::backtest::BacktestSummary;
use super::config::TradingConfigOverride;
use super::octobot::{ExchangeCircuitState, OctobotExchange, OctobotOrder, OctobotPortfolio};
use super::outcomes::OutcomeLedger;
use super::qualification::{EvaluationTimes, PaperQualificationState};
use super::quant::QuantMigrationState;
use super::quantitative::backtest::NativeBacktestReport;
use super::quantitative::calibration::MultiHorizonCalibrationState;
use super::quantitative::regime::{OverlayActionKind, RegimeOverlayState};
use super::quantitative::sleeves::{AlphaSleevesState, LlmRiskOverlayState};
use super::quantitative::telemetry::ExecutionTelemetryState;
use super::venue_assets::AssetExclusions;
use crate::{adaptive_schema, adaptive_schema::AdaptiveApiSchema, api_issues};

/// Reads of an existing state file attempted before an I/O error is treated
/// as persistent. The retries absorb brief shared-storage (NFS) hiccups.
const STATE_READ_ATTEMPTS: u32 = 3;
/// Back-off before read retry `n` is `n` times this.
const STATE_READ_RETRY_STEP: Duration = Duration::from_millis(200);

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
    /// Set when the order was a regime-overlay exit or re-entry rather than a
    /// per-trade signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regime_overlay: Option<OverlayActionKind>,
    /// Set when another strategy placed the order (`maker_grid`,
    /// `bgb_fee_float`), so the live-trial watchdog can account it apart from
    /// the per-trade signal path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<String>,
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

/// What tells one fill in OctoBot's list from another: venue, pair, side, time
/// and price. Neither OctoBot's id nor the amount belongs to it. At each start
/// OctoBot stores old fills again under new ids, and a fill that was stored
/// before it was complete has a larger amount the next time.
///
/// Two fills that agree in all five cannot be told from a repeat and count as
/// one. `None` for Gail's own trades and for rows without a price.
fn listed_fill(trade: &ExecutedTrade) -> Option<String> {
    let price = trade.price.filter(|price| *price > 0.0)?;
    (trade.source == TradeRecordSource::OctobotImported).then(|| {
        format!(
            "{}|{}|{}|{:.3}|{price:.9e}",
            trade.exchange.to_ascii_lowercase(),
            trade.symbol.to_ascii_uppercase(),
            trade.action,
            trade.ts,
        )
    })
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
// Fail-safe state restore
// ---------------------------------------------------------------------------

/// A trading state file that existed at startup but could not be restored.
///
/// Gail then starts with trading paused instead of silently starting fresh
/// (which would drop the operator's pause, execution leases and evidence and
/// overwrite them on the next persist). This record is persisted with the
/// state and reported by `GET /v1/trading/status`, so it survives further
/// restarts; an operator clears it by resuming trading.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StateRestoreFailure {
    pub detected_at: f64,
    /// The configured `trading.data_path`.
    pub state_path: String,
    /// `read` for an I/O error other than "not found"; `parse` when the file
    /// was read but is not a valid trading state.
    pub kind: String,
    pub error: String,
    /// Where the damaged file was moved (`<name>.corrupt-<unix ms>`). `None`
    /// while it could not be moved; Gail then refuses to persist over it.
    pub quarantined_path: Option<String>,
    /// Why moving the file aside failed, if it did.
    pub quarantine_error: Option<String>,
}

/// Result of [`SharedTradingState::restore`].
#[derive(Clone, Debug, PartialEq)]
pub enum StateRestoreOutcome {
    /// No state file existed: a fresh, unpaused start.
    Fresh,
    /// The persisted state was read and applied.
    Restored,
    /// The file existed but could not be read or parsed. Trading starts
    /// paused and the file is preserved (see [`StateRestoreFailure`]).
    FailedSafe(StateRestoreFailure),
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
    /// See [`TradingState::price_gaps`].
    #[serde(default, skip_deserializing)]
    pub markets_without_price: std::collections::BTreeMap<String, super::octobot::PriceGap>,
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
    /// Set when startup found a state file it could not restore; explains
    /// why trading is paused and where the damaged file was moved.
    #[serde(default)]
    pub state_restore_failure: Option<StateRestoreFailure>,
    /// Orders that wait until the holdings show what an earlier one did.
    #[serde(default)]
    pub waiting_orders: Vec<super::order_hold::WaitingOrders>,
    /// What the holdings Gail works with are missing.
    #[serde(default)]
    pub holdings: super::holdings::HoldingsStatus,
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
    /// When and by whom `config_overrides` was changed. Change it through
    /// [`Self::set_config_overrides`], which keeps this record.
    #[serde(default)]
    pub setting_changes: super::setting_overrides::SettingChanges,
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
    /// Says how long the evaluations of a new qualification take.
    #[serde(default)]
    pub evaluation_times: EvaluationTimes,
    /// Revision of the build that wrote this state. Builds without this field
    /// drop it when they save.
    #[serde(default)]
    pub state_writer: String,
    /// Persistent observations and recommendations from diversifying sleeves.
    #[serde(default)]
    pub alpha_sleeves: AlphaSleevesState,
    /// Last reliable LLM risk view. Its expiry is checked before every use.
    #[serde(default)]
    pub llm_risk_overlay: LlmRiskOverlayState,
    /// Per-asset trend signals, switch history and recorded pre-exit sleeve
    /// sizes of the book-level regime overlay.
    #[serde(default)]
    pub regime_overlay: RegimeOverlayState,
    /// Accounting of the BGB fee float (`trading.bgb_fee_float`).
    #[serde(default)]
    pub bgb_float: super::bgb_float::BgbFloatState,
    /// Unacknowledged fail-safe restore (see [`StateRestoreFailure`]).
    /// Cleared when an operator resumes trading.
    #[serde(default)]
    pub state_restore_failure: Option<StateRestoreFailure>,
    /// Markets trading advisories read recently, which the dense market
    /// sampler keeps observing ([`super::market_sampler`]). Restored at
    /// startup so a restart does not thin the sampling for a day.
    #[serde(default)]
    pub advised_markets: Vec<super::market_sampler::AdvisedMarket>,
    /// Markets whose venue stated no current price at their last read.
    #[serde(skip)]
    pub price_gaps: std::collections::BTreeMap<String, super::octobot::PriceGap>,
    /// The advisor risk gate, calibrated from outcomes.
    #[serde(default)]
    pub risk_gate: super::risk_gate::RiskGateState,
    /// Regime tags, shadow outcomes and what they show ([`super::evidence`]).
    #[serde(default)]
    pub evidence: super::evidence::EvidenceState,
    /// Shadow-only mean-reversion arms.
    #[serde(default)]
    pub reversal: super::reversal::ReversalState,
    /// State file that could not be read at startup and could not be moved
    /// aside either. While set, persisting to that path first retries the
    /// move and fails if it still cannot be done, so a fresh snapshot never
    /// replaces state Gail was unable to read. Runtime-only.
    #[serde(skip)]
    unmoved_unreadable_state: Option<PathBuf>,
    /// Assets no path may buy (configured denylist, venue-identified tokenized
    /// equities, leveraged tokens, venues whose metadata has not loaded). The
    /// evaluation loop installs a fail-closed set at startup and refreshes it
    /// at every evaluation and review; the execution gate reads it.
    /// Runtime-only.
    #[serde(skip)]
    pub asset_exclusions: Option<Arc<AssetExclusions>>,
    /// Orders that wait until the holdings show what an earlier one did.
    /// Runtime-only: after a restart every order waits for one new reading.
    #[serde(skip)]
    pub order_hold: super::order_hold::OrderHold,
    /// Venues whose holdings were read before. After a restart nothing is
    /// bought until each of them was read again ([`super::holdings`]).
    #[serde(default)]
    pub venues_read: std::collections::BTreeSet<String>,
    /// Why OctoBot could not read the holdings from the exchanges when it was
    /// last asked to ([`super::holdings::refresh`]). Runtime-only: every
    /// evaluation asks.
    #[serde(skip)]
    pub holdings_not_refreshed: Option<String>,
}

impl TradingState {
    /// Count economically held, non-cash assets. Open orders are deliberately
    /// excluded: an order is not a position, and treating the two as the same
    /// caused both premature gating and unbounded exposure after filled orders.
    pub fn open_position_count(&self) -> usize {
        self.current_portfolio
            .as_ref()
            .map_or(0, |portfolio| portfolio.open_positions().len())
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
            setting_changes: Default::default(),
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
            evaluation_times: EvaluationTimes::default(),
            state_writer: crate::build_info::revision(),
            alpha_sleeves: AlphaSleevesState::default(),
            llm_risk_overlay: LlmRiskOverlayState::default(),
            regime_overlay: RegimeOverlayState::default(),
            bgb_float: super::bgb_float::BgbFloatState::default(),
            state_restore_failure: None,
            advised_markets: Vec::new(),
            price_gaps: Default::default(),
            risk_gate: Default::default(),
            evidence: Default::default(),
            reversal: Default::default(),
            unmoved_unreadable_state: None,
            asset_exclusions: None,
            order_hold: Default::default(),
            venues_read: Default::default(),
            holdings_not_refreshed: None,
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

    /// Records why a decided trade was not placed, and also writes it to the
    /// service log. The activity log is only readable through the admin API,
    /// so without this a Buy or Sell that never reaches OctoBot leaves no
    /// trace in the pod logs.
    pub fn log_skip(
        &mut self,
        level: &str,
        category: impl Into<String>,
        message: impl Into<String>,
        context: serde_json::Value,
    ) {
        let category = category.into();
        let message = message.into();
        let field = |key: &str| context.get(key).and_then(|v| v.as_str()).unwrap_or("-");
        let (exchange, symbol) = (field("exchange"), field("symbol"));
        match level {
            "error" => error!(%category, exchange, symbol, "trading: {message}"),
            "warn" => warn!(%category, exchange, symbol, "trading: {message}"),
            _ => info!(%category, exchange, symbol, "trading: {message}"),
        }
        if level == "error" {
            self.last_error = Some(message.clone());
        }
        self.log(level, category, message, context);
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

    /// Merge OctoBot's complete execution history into Gail's durable ledger
    /// and return the number of new rows. A fill that is known
    /// ([`listed_fill`]) adds none, whatever id it has now; if it is listed
    /// with a larger amount, its row gets that amount. Rows that an earlier
    /// version added for repeats stay. Imported rows do not increment Gail's
    /// own execution counter.
    pub fn import_trade_history<I>(&mut self, trades: I) -> usize
    where
        I: IntoIterator<Item = ExecutedTrade>,
    {
        let mut seen = HashSet::new();
        // Of several rows for one fill, the one with the largest amount.
        let mut fills: HashMap<String, usize> = HashMap::new();
        for (row, trade) in self.trade_history.iter().enumerate() {
            seen.insert(trade_identity(trade));
            if let Some(fill) = listed_fill(trade) {
                let largest = fills.entry(fill).or_insert(row);
                if trade.amount_usd > self.trade_history[*largest].amount_usd {
                    *largest = row;
                }
            }
        }
        let (mut imported, mut grown) = (0, false);
        for trade in trades {
            let fill = listed_fill(&trade);
            if let Some(row) = fill.as_ref().and_then(|fill| fills.get(fill)) {
                let known = &mut self.trade_history[*row];
                if trade.amount_usd > known.amount_usd {
                    known.amount_usd = trade.amount_usd;
                    grown = true;
                }
                continue;
            }
            if !seen.insert(trade_identity(&trade)) {
                continue;
            }
            if let Some(fill) = fill {
                fills.insert(fill, self.trade_history.len());
            }
            self.trade_history.push_back(trade);
            imported += 1;
        }
        if imported > 0 || grown {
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

    /// Replace the runtime overrides and record what changed.
    pub fn set_config_overrides(
        &mut self,
        overrides: Option<TradingConfigOverride>,
        source: super::setting_overrides::OverrideSource,
    ) {
        self.setting_changes.record(
            self.config_overrides.as_ref(),
            overrides.as_ref(),
            source,
            now_ts(),
        );
        self.config_overrides = overrides;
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
            markets_without_price: self.price_gaps.clone(),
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
            state_restore_failure: self.state_restore_failure.clone(),
            waiting_orders: self.order_hold.waiting(),
            holdings: self.holdings_status(),
        }
    }

    /// Clear the fail-safe restore record when an operator resumes trading,
    /// returning it so the caller can log and resolve the API issue.
    pub fn acknowledge_state_restore_failure(&mut self) -> Option<StateRestoreFailure> {
        let failure = self.state_restore_failure.take()?;
        self.log(
            "info",
            "control",
            "Operator acknowledged the fail-safe state restore by resuming trading",
            json!({ "state_restore_failure": failure }),
        );
        Some(failure)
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

pub(super) fn is_cash_asset(asset: &str) -> bool {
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

    /// See [`TradingState::log_skip`].
    pub async fn log_skip(
        &self,
        level: &str,
        category: impl Into<String>,
        message: impl Into<String>,
        context: serde_json::Value,
    ) {
        let mut state = self.0.lock().await;
        state.log_skip(level, category, message, context);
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
    ///
    /// If startup found an unreadable state file at `path` and could not move
    /// it aside, this first retries the move and returns an error while it
    /// still fails: the snapshot must never replace state Gail could not read.
    pub async fn persist_checked(&self, path: &PathBuf) -> Result<(), String> {
        // Serialize writers so an older concurrent snapshot cannot rename over
        // a newer fill/evaluation snapshot after finishing its disk write.
        let _persist_guard = self.1.lock().await;
        self.move_aside_unreadable_state(path).await?;
        let snapshot = {
            let state = self.0.lock().await;
            serde_json::to_string_pretty(&*state)
                .map_err(|err| format!("failed to serialise state: {err}"))?
        };
        write_atomically(path, snapshot.as_bytes()).await?;
        debug!("trading: state persisted to {}", path.display());
        Ok(())
    }

    /// Retry moving aside a state file that startup could neither read nor
    /// move. Called with the persist guard held.
    async fn move_aside_unreadable_state(&self, path: &Path) -> Result<(), String> {
        let pending = self.0.lock().await.unmoved_unreadable_state.clone();
        if pending.as_deref() != Some(path) {
            return Ok(());
        }
        let target = quarantine_path_for(path).await;
        let moved = match fs::rename(path, &target).await {
            Ok(()) => Some(target),
            // Removed by an operator: nothing is left to protect.
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => {
                return Err(format!(
                    "refusing to overwrite trading state at {} that could not be read; \
                     moving it aside to {} still fails: {err}",
                    path.display(),
                    target.display()
                ));
            }
        };
        let mut state = self.0.lock().await;
        state.unmoved_unreadable_state = None;
        let quarantined_path = moved.as_ref().map(|target| target.display().to_string());
        if let Some(failure) = state.state_restore_failure.as_mut() {
            failure.quarantined_path = quarantined_path.clone();
            failure.quarantine_error = if moved.is_some() {
                None
            } else {
                Some("the file disappeared before it could be moved aside".to_string())
            };
        }
        let message = match quarantined_path.as_deref() {
            Some(target) => format!(
                "Moved unreadable trading state {} aside to {target}; trading stays paused until resumed",
                path.display()
            ),
            None => format!(
                "Unreadable trading state {} was removed before it could be moved aside",
                path.display()
            ),
        };
        warn!("trading: {message}");
        state.log(
            "warn",
            "startup",
            message,
            json!({ "quarantined_path": quarantined_path }),
        );
        Ok(())
    }

    /// Restore state from `path` at startup.
    ///
    /// Only a missing file means a fresh start. Any other outcome that
    /// prevents a full restore fails safe (GAIL-G06): an I/O error that
    /// persists across [`STATE_READ_ATTEMPTS`] reads, invalid UTF-8, or
    /// JSON that is not a valid trading state. In that case the file is
    /// moved to `<name>.corrupt-<unix ms>` (never deleted), trading starts
    /// **paused** so no new orders are placed until an operator resumes it,
    /// and the failure is logged, raised as a critical API issue and
    /// reported in the trading status. Previously any such error was
    /// treated as "no state" and the next persist overwrote the file,
    /// silently dropping the operator's pause, in-flight execution leases,
    /// paper/quant evidence and trade history.
    pub async fn restore(&self, path: &Path) -> StateRestoreOutcome {
        self.0.lock().await.order_hold = super::order_hold::OrderHold::after_restart();
        let raw = match read_state_file(path).await {
            Ok(Some(raw)) => raw,
            Ok(None) => {
                debug!("trading: no persisted state found at {}", path.display());
                return StateRestoreOutcome::Fresh;
            }
            Err(err) => return self.fail_safe_restore(path, "read", err.to_string()).await,
        };
        let parsed = std::str::from_utf8(&raw)
            .map_err(|err| format!("state file is not valid UTF-8: {err}"))
            .and_then(|raw| parse_persisted_state(raw).map_err(|err| err.to_string()));
        let (restored, repaired_snapshot) = match parsed {
            Ok(parsed) => parsed,
            Err(err) => return self.fail_safe_restore(path, "parse", err).await,
        };

        // Durable decisions and history are restored; exchange observations and
        // positions are refreshed from OctoBot after startup. Naming every
        // field, without `..`, makes a forgotten one a compile error: it would
        // be lost at each restart. A persisted pause is deliberate operator
        // state and must survive a reboot fail-closed.
        let TradingState {
            paused,
            last_evaluation_at,
            last_trade_at,
            evaluation_count,
            trade_count,
            exchange_circuit,
            activity_log,
            recent_trades,
            trade_history,
            config_overrides,
            setting_changes,
            last_backtest,
            backtest_history,
            backtest_auto_tune,
            api_schema,
            observed_external_log_fingerprints,
            in_flight_order_intents,
            outcome_ledger,
            mut quant_migration,
            last_native_quant_backtest,
            quant_edge_calibration,
            execution_telemetry,
            paper_qualification,
            evaluation_times,
            state_writer,
            alpha_sleeves,
            llm_risk_overlay,
            regime_overlay,
            bgb_float,
            state_restore_failure,
            advised_markets,
            risk_gate,
            evidence,
            reversal,
            venues_read,
            // Everything below is left out on purpose.
            // Read again from OctoBot; saved values would be out of date.
            current_portfolio: _,
            open_positions: _,
            available_exchanges: _,
            // A one-off operator order must not fire after a restart, however
            // long it took. The operator issues it again.
            pending_override: _,
            // Describes the previous process.
            last_error: _,
            price_gaps: _,
            // A replay ends with its process; restoring `true` would block
            // every later one.
            backtest_in_progress: _,
            // Set from the configuration.
            log_ring_size: _,
            trade_ring_size: _,
            // Never saved.
            unmoved_unreadable_state: _,
            asset_exclusions: _,
            order_hold: _,
            holdings_not_refreshed: _,
        } = restored;

        let mut state = self.0.lock().await;
        state.paused = paused;
        state.evaluation_count = evaluation_count;
        state.trade_count = trade_count;
        state.last_evaluation_at = last_evaluation_at;
        state.last_trade_at = last_trade_at;
        state.trade_history = if trade_history.is_empty() {
            recent_trades.clone()
        } else {
            trade_history
        };
        state.recent_trades = recent_trades;
        state.activity_log = activity_log;
        state.config_overrides = config_overrides;
        state.setting_changes = setting_changes;
        state.last_backtest = last_backtest;
        state.backtest_history = backtest_history;
        state.backtest_auto_tune = backtest_auto_tune;
        state.api_schema = api_schema;
        state.exchange_circuit = exchange_circuit;
        state.rebuild_recent_trades();
        state.observed_external_log_fingerprints = observed_external_log_fingerprints;
        state.in_flight_order_intents = in_flight_order_intents;
        state.outcome_ledger = outcome_ledger;
        quant_migration.normalize();
        state.quant_migration = quant_migration;
        state.last_native_quant_backtest = last_native_quant_backtest;
        state.quant_edge_calibration = quant_edge_calibration;
        state.execution_telemetry = execution_telemetry;
        // Only evaluations of this build count towards its paper window. After
        // a rollback the older build runs evaluations too, and can leave this
        // build's window in place.
        let same_writer = state_writer == state.state_writer;
        if same_writer {
            state.paper_qualification = paper_qualification;
        }
        state.evaluation_times = evaluation_times;
        state.alpha_sleeves = alpha_sleeves;
        state.llm_risk_overlay = llm_risk_overlay;
        state.regime_overlay = regime_overlay;
        state.bgb_float = bgb_float;
        state.advised_markets = advised_markets;
        state.risk_gate = risk_gate;
        state.evidence = evidence;
        state.reversal = reversal;
        state.venues_read = venues_read;
        // An earlier fail-safe start stays visible until an operator resumes.
        state.state_restore_failure = state_restore_failure;
        if !same_writer {
            state.log_info(
                "startup",
                "Another build wrote the trading state; paper qualification starts again",
            );
        }
        state.log_info("startup", "Restored trading state from disk");
        drop(state);
        if let Some(snapshot) = repaired_snapshot {
            warn!(
                "trading: repaired legacy persisted state format in {}",
                path.display()
            );
            // Atomic, so a crash mid-write cannot leave a truncated file.
            if let Err(err) = write_atomically(path, snapshot.as_bytes()).await {
                warn!("trading: failed to write repaired state: {err}");
            }
        }
        StateRestoreOutcome::Restored
    }

    /// Start paused after a state file at `path` could not be restored, and
    /// preserve the file by moving it aside.
    async fn fail_safe_restore(
        &self,
        path: &Path,
        kind: &str,
        error: String,
    ) -> StateRestoreOutcome {
        let target = quarantine_path_for(path).await;
        let (quarantined_path, quarantine_error, still_in_place) =
            match fs::rename(path, &target).await {
                Ok(()) => (Some(target.display().to_string()), None, false),
                Err(err) => (
                    None,
                    Some(format!("failed to move it to {}: {err}", target.display())),
                    err.kind() != ErrorKind::NotFound,
                ),
            };
        let failure = StateRestoreFailure {
            detected_at: now_ts(),
            state_path: path.display().to_string(),
            kind: kind.to_string(),
            error,
            quarantined_path,
            quarantine_error,
        };
        let message = match &failure.quarantined_path {
            Some(moved) => format!(
                "Trading state at {} could not be restored ({kind} error: {}). The file was moved to \
                 {moved} and trading started PAUSED; review that file, then resume trading explicitly.",
                failure.state_path, failure.error
            ),
            None => format!(
                "Trading state at {} could not be restored ({kind} error: {}) and could not be moved \
                 aside ({}). Trading started PAUSED and Gail will not overwrite the file until it can \
                 be moved; fix access to it, then resume trading explicitly.",
                failure.state_path,
                failure.error,
                failure
                    .quarantine_error
                    .as_deref()
                    .unwrap_or("unknown error")
            ),
        };
        error!(
            state_path = %failure.state_path,
            quarantined_path = ?failure.quarantined_path,
            kind,
            "trading: {message}"
        );
        {
            let mut state = self.0.lock().await;
            state.paused = true;
            if still_in_place {
                state.unmoved_unreadable_state = Some(path.to_path_buf());
            }
            state.state_restore_failure = Some(failure.clone());
            state.log_error("startup", message.clone());
            if let Some(entry) = state.activity_log.back_mut() {
                entry.context = json!({ "state_restore_failure": failure });
            }
        }
        api_issues::observe_state_restore_failure(
            "trading",
            &failure.state_path,
            &message,
            &failure.error,
            json!(failure),
        )
        .await;
        StateRestoreOutcome::FailedSafe(failure)
    }
}

/// Read the whole state file. `Ok(None)` means it does not exist; other I/O
/// errors are retried a few times before being returned.
async fn read_state_file(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    let mut attempt = 1;
    loop {
        match fs::read(path).await {
            Ok(raw) => return Ok(Some(raw)),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) if attempt >= STATE_READ_ATTEMPTS => return Err(err),
            Err(err) => {
                warn!(
                    "trading: reading persisted state {} failed (attempt {attempt}/{STATE_READ_ATTEMPTS}): {err}",
                    path.display()
                );
                tokio::time::sleep(STATE_READ_RETRY_STEP * attempt).await;
                attempt += 1;
            }
        }
    }
}

/// An unused sibling path `<file name>.corrupt-<unix ms>[-n]` for a state
/// file that could not be restored.
async fn quarantine_path_for(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("trading_state.json");
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis())
        .unwrap_or_default();
    let base = format!("{file_name}.corrupt-{stamp}");
    let mut candidate = path.with_file_name(&base);
    let mut suffix = 1;
    while fs::try_exists(&candidate).await.unwrap_or(false) {
        candidate = path.with_file_name(format!("{base}-{suffix}"));
        suffix += 1;
    }
    candidate
}

/// Write `bytes` to a unique temporary sibling and rename it over `path`, so
/// readers only ever see the previous or the new complete file.
async fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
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
    fs::write(&temporary_path, bytes).await.map_err(|err| {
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
    Ok(())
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
