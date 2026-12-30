//! `--role elm-dataset-build`: a point-in-time training dataset of Gail's
//! trading advisories, with realised-outcome labels, time splits, a
//! datasheet, quality checks, adversarial validation (E1), a challenge set
//! (E2) and a predictability check, written as one immutable version under
//! `elm.dataset_root`.
//!
//! A version is a pure function of its inputs (ledger and lake rows up to
//! `--as-of`, realised fills), the code commit and the trading config: no
//! wall-clock time enters it. Every version is written with
//! `permitted: false` and `approval.state: pending`; nothing here changes
//! what the live ELM gate reads.
//!
//! Every row, feature, file and manifest is `personal_trading_only`
//! (`crate::personal_data`): the version is written for the operator's account
//! only, readable by nobody else on the host.
//!
//! Statistical conventions, stated where used: one-sided α 0.05 and power 0.8
//! for sizes, 95 % intervals and null quantiles, 99 permutations, 10 000
//! bootstrap resamples (the trainer's method).

pub mod adversarial;
pub mod challenge;
pub mod datasheet;
pub mod inputs;
pub mod predictability;
pub mod prices;
pub mod rows;
pub mod stats;

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write as _,
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use self::{
    adversarial::{AucTest, LeakageProbe},
    challenge::{ChallengeInput, ChallengeReport},
    inputs::{InputLineage, InputSources, Inputs},
    predictability::{HorizonReport, PredRow},
    prices::{LabelGap, RepeatStats},
    rows::{Action, BuiltRow, ExtractStats, RowSettings},
    stats::{Z_ALPHA_ONE_SIDED_05, Z_POWER_08, mean, sd},
};
use crate::{
    config::GailConfig,
    elm::{
        data::{DatasetManifest, DatasetRecord},
        model::TaskKind,
    },
    personal_data::{PERSONAL_TRADING_ONLY, POLICY, POLICY_DATE, venue_status},
    trading::{
        datalake::HistoryReplay,
        slippage::{SlippageModel, SlippageSource, VenueSlippageSummary, fill_observations},
    },
};

pub const FORMAT: &str = "gail-elm-dataset/1";
/// Spot sells need a holding of at least this value: Gail lists holdings
/// above its $1 dust threshold in the prompt, so a smaller one is invisible
/// to the advisor.
const SELL_MIN_HOLDING_USD: f64 = 1.0;
const SEED: u64 = 20_261_230;

/// What the CLI passes in. The output root is `elm.dataset_root` only.
#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    pub as_of: f64,
    /// First advisory time to include (default: all).
    pub since: Option<f64>,
    /// Label horizon (default: `trading.markout_horizon_seconds`).
    pub horizon_seconds: Option<f64>,
    pub ledger_jsonl: Option<PathBuf>,
    pub lake_jsonl: Option<PathBuf>,
    pub fills_json: Option<PathBuf>,
    pub include_datasheets: Vec<PathBuf>,
    /// The command line, recorded in the manifest (not hashed).
    pub command: String,
    /// Minimum per-decision effect the evaluation splits and challenge set
    /// are sized to detect. Default: the served model's realised gap to
    /// always-hold.
    pub min_effect_bps: Option<f64>,
}

/// `1798000000`, `1798000000.5` or `2026-12-30T12:00:00Z`.
pub fn parse_time(value: &str) -> Result<f64, String> {
    if let Ok(ts) = value.trim().parse::<f64>() {
        return Ok(ts);
    }
    let value = value.trim().trim_end_matches('Z');
    let (date, time) = value.split_once('T').ok_or_else(|| {
        format!("time {value:?} is neither unix seconds nor YYYY-MM-DDTHH:MM:SSZ")
    })?;
    let parse = |text: &str| {
        text.parse::<i64>()
            .map_err(|_| format!("bad time {value:?}"))
    };
    let date = date.split('-').map(parse).collect::<Result<Vec<_>, _>>()?;
    let time = time.split(':').map(parse).collect::<Result<Vec<_>, _>>()?;
    if date.len() != 3 || time.is_empty() || time.len() > 3 {
        return Err(format!("bad time {value:?}"));
    }
    let days = days_from_civil(date[0], date[1], date[2]);
    let seconds = time[0] * 3_600 + time.get(1).unwrap_or(&0) * 60 + time.get(2).unwrap_or(&0);
    Ok((days * 86_400 + seconds) as f64)
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `YYYY-MM-DDTHH:MM:SSZ`.
pub fn utc(ts: f64) -> String {
    let seconds = ts.floor() as i64;
    let days = seconds.div_euclid(86_400);
    let rest = seconds.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

// ---------------------------------------------------------------------------
// Manifest types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct Approval {
    pub state: &'static str,
    pub approved_by: Option<String>,
    pub approved_ts: Option<f64>,
    /// Set by the approver to the `manifest.json` line of `SHA256SUMS`.
    pub manifest_sha256: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Build {
    pub as_of: f64,
    pub as_of_utc: String,
    pub since: Option<f64>,
    pub code_commit: String,
    pub build_version: String,
    pub command: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Settings {
    pub rows: RowSettings,
    pub purge_seconds: f64,
    pub tolerance_sources: BTreeMap<&'static str, &'static str>,
    pub slippage_bootstrap_bps_per_side: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitPlan {
    pub method: String,
    pub purge_seconds: f64,
    pub train_end_ts: f64,
    pub validation_start_ts: f64,
    pub validation_end_ts: f64,
    pub heldout_start_ts: f64,
    pub independent_decisions: usize,
    pub sigma_bps: Option<f64>,
    pub delta_bps: Option<f64>,
    pub delta_source: String,
    pub n_required_per_eval_split: Option<usize>,
    pub power_sufficient: bool,
    /// Smallest per-decision difference the held-out split detects at the
    /// stated α and power.
    pub heldout_mde_bps: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SplitCounts {
    pub rows: usize,
    pub independent_decisions: usize,
    pub unique_observations: usize,
    pub symbols: usize,
    pub first_ts: Option<f64>,
    pub last_ts: Option<f64>,
    pub labels: BTreeMap<String, usize>,
    pub incumbent: BTreeMap<String, usize>,
    pub exact_zero_returns: usize,
    pub repeat_touched: usize,
    /// Rows under the operator's venue-data policy (all of them).
    pub personal_trading_only_rows: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct PitCheck {
    pub rows_checked: usize,
    pub feature_after_decision: usize,
    pub entry_after_decision: usize,
    pub exit_before_horizon: usize,
    pub max_feature_lag_seconds: Option<f64>,
    pub pass: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PurgeSensitivity {
    pub label: String,
    pub purge_multipliers: Vec<f64>,
    pub train_rows: Vec<usize>,
    pub validation_auc: Vec<Option<f64>>,
    pub null_q50: Option<f64>,
    pub null_q95: Option<f64>,
    /// The AUC with no purge beats the purged AUC by more than the null's
    /// q95 - q50 spread: labels leak across the boundary.
    pub sensitive: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct E1Report {
    pub classifier: String,
    pub permutations: usize,
    pub effective_n: BTreeMap<String, usize>,
    pub train_vs_validation: Option<AucTest>,
    pub train_vs_heldout: Option<AucTest>,
    pub live_vs_train: Option<AucTest>,
    /// Smallest AUC each test detects at the stated α and power
    /// (Hanley-McNeil variance at AUC 0.5).
    pub mde_auc: BTreeMap<String, f64>,
    pub leakage_probe: Option<LeakageProbe>,
    /// Single-feature AUCs separating train from held-out and train from
    /// live, largest |AUC - 0.5| first: which features carry the drift.
    pub drift_by_feature: BTreeMap<String, Vec<(String, f64)>>,
    pub purge_sensitivity: Option<PurgeSensitivity>,
    pub pit: PitCheck,
    pub pass: bool,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Predictability {
    pub edge: bool,
    pub edge_per_decision_bps: Option<f64>,
    pub best_train_rule: Option<String>,
    pub table: HorizonReport,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlippageGroup {
    pub rows: usize,
    pub source: SlippageSource,
    pub level: String,
    pub n: usize,
    pub bps_per_side: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlippageReport {
    pub method: String,
    pub fills_seen: usize,
    pub fill_observations: usize,
    pub bootstrap_bps_per_side: f64,
    pub venues: BTreeMap<String, VenueSlippageSummary>,
    /// Which estimate each pair's rows used.
    pub row_groups: BTreeMap<String, SlippageGroup>,
    pub rows_by_source: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Quality {
    pub duplicate_answers: usize,
    pub duplicate_ids: usize,
    pub rows_sharing_an_observation: usize,
    pub staleness: RepeatStats,
    pub stale_entry_rows: usize,
    pub repeat_touched_rows: usize,
    pub exact_zero_returns: usize,
    pub exact_zero_share: Option<f64>,
    pub missing_feature_values: BTreeMap<String, usize>,
    pub rows_without_features: usize,
    pub missing_prompt_features: BTreeMap<String, usize>,
    pub known_gaps: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LicenceSource {
    pub id: String,
    pub description: String,
    pub status: String,
    pub restriction: Option<String>,
    pub rows: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Licence {
    /// The operator's policy the restriction comes from.
    pub policy: String,
    pub restriction: &'static str,
    pub sources: Vec<LicenceSource>,
    pub feature_sources: BTreeMap<String, String>,
    pub restrictions: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FileEntry {
    pub name: String,
    pub sha256: String,
    pub rows: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Manifest {
    pub format: &'static str,
    pub dataset_id: String,
    pub permitted: bool,
    /// Use restriction on the version and everything made from it.
    pub restriction: &'static str,
    pub approval: Approval,
    pub build: Build,
    pub settings: Settings,
    pub lineage: InputLineage,
    pub feature_schema: crate::elm_config::FeatureSchema,
    pub extract: ExtractStats,
    pub exclusions: BTreeMap<String, usize>,
    pub split_plan: SplitPlan,
    pub splits: BTreeMap<String, SplitCounts>,
    pub slippage: SlippageReport,
    pub quality: Quality,
    pub predictability: Predictability,
    pub e1: E1Report,
    pub e2: ChallengeReport,
    pub licence: Licence,
    pub included_datasheets: Vec<FileEntry>,
    pub files: Vec<FileEntry>,
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// Build one dataset version; returns its directory.
pub async fn run(config: &GailConfig, options: BuildOptions) -> Result<PathBuf, String> {
    let root = config
        .elm
        .dataset_root
        .clone()
        .ok_or("elm.dataset_root is unset; the dataset builder writes nowhere else")?;
    if !options.as_of.is_finite() || options.as_of <= 0.0 {
        return Err("--as-of is required".into());
    }
    let trading = &config.trading;
    let replay = HistoryReplay::from_trading_config(trading);
    let horizon = options
        .horizon_seconds
        .unwrap_or(trading.markout_horizon_seconds as f64);
    let settings = RowSettings {
        horizon_seconds: horizon,
        entry_tolerance_seconds: trading.market_snapshot_ttl_seconds,
        exit_tolerance_seconds: trading.quant_shadow_expiry_seconds as f64,
        as_of: options.as_of,
        fee_bps_per_side: trading.estimated_fee_bps,
        sell_min_holding_usd: SELL_MIN_HOLDING_USD,
    };
    let ledger_since = options.since.unwrap_or(0.0);
    let lake_since =
        (ledger_since - replay.long_window_seconds() - settings.entry_tolerance_seconds).max(0.0);
    let inputs = load_inputs(config, &options, ledger_since, lake_since).await?;
    let version = build(config, &options, &settings, inputs)?;
    let directory = root.join(&version.manifest.dataset_id);
    write_version(&root, &directory, version, &options.include_datasheets)?;
    Ok(directory)
}

async fn load_inputs(
    config: &GailConfig,
    options: &BuildOptions,
    ledger_since: f64,
    lake_since: f64,
) -> Result<Inputs, String> {
    let until = options.as_of;
    let mut sources = InputSources::default();
    let (ledger, lake) = match (&options.ledger_jsonl, &options.lake_jsonl) {
        (Some(ledger), Some(lake)) => {
            sources.ledger = format!("file:{}", file_name(ledger));
            sources.lake = format!("file:{}", file_name(lake));
            (
                inputs::read_ledger_jsonl(ledger, ledger_since, until)?,
                inputs::read_lake_jsonl(lake, lake_since, until)?,
            )
        }
        (None, None) => {
            let dsn = config
                .storage
                .postgres_dsn
                .as_deref()
                .filter(|dsn| !dsn.trim().is_empty())
                .ok_or("storage.postgres_dsn is unset and no --dataset-ledger-jsonl/--dataset-lake-jsonl given")?;
            sources.ledger = "postgres:gail_llm_interactions (read only)".into();
            sources.lake = "postgres:gail_market_snapshots (read only)".into();
            inputs::read_postgres(dsn, ledger_since, lake_since, until).await?
        }
        _ => {
            return Err(
                "give both --dataset-ledger-jsonl and --dataset-lake-jsonl, or neither".into(),
            );
        }
    };
    let fills_path = options
        .fills_json
        .clone()
        .unwrap_or_else(|| PathBuf::from(&config.trading.data_path));
    let fills = if fills_path.exists() {
        sources.fills = format!("file:{}", file_name(&fills_path));
        inputs::read_fills_state(&fills_path, until)?
    } else {
        sources.fills = "none (no trading state readable)".into();
        Vec::new()
    };
    Ok(Inputs {
        ledger,
        lake,
        fills,
        sources,
    })
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// A built version, before it is written.
pub struct Version {
    pub manifest: Manifest,
    pub splits: BTreeMap<String, Vec<Value>>,
    pub challenge: Vec<Value>,
    pub elm_manifest: DatasetManifest,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Split {
    Train,
    Validation,
    Heldout,
}

impl Split {
    fn name(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Validation => "validation",
            Split::Heldout => "heldout",
        }
    }
}

fn pred_row(row: &BuiltRow) -> Option<PredRow> {
    let realised = row.realised.as_ref().ok()?;
    let features = &row.decision.prompt_features;
    Some(PredRow {
        ts: row.decision.decision_ts,
        key: row.pair_key(),
        ret_bps: realised.ret_bps,
        cost_bps: row.cost_bps,
        features: [
            features.chg_24h_pct,
            features.m_short_pct,
            features.m_mid_pct,
            features.m_long_pct,
        ],
    })
}

fn thinned(rows: &[&BuiltRow], horizon: f64) -> Vec<PredRow> {
    let mut pred = rows
        .iter()
        .filter_map(|row| pred_row(row))
        .collect::<Vec<_>>();
    pred.sort_by(|left, right| {
        left.ts
            .total_cmp(&right.ts)
            .then_with(|| left.key.cmp(&right.key))
    });
    predictability::thin(&pred, horizon)
}

/// One row per real observation of a pair (rows reading the same lake row
/// carry the same information).
fn unique_observations<'a>(rows: &[&'a BuiltRow]) -> Vec<&'a BuiltRow> {
    let mut seen = BTreeSet::new();
    rows.iter()
        .copied()
        .filter(|row| {
            let ts = row
                .observation_ts
                .or(row.feature_source_ts)
                .unwrap_or(row.decision.decision_ts);
            seen.insert((row.pair_key(), ts.to_bits()))
        })
        .collect()
}

fn matrix(rows: &[&BuiltRow]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| {
            row.features
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|value| if value.is_finite() { *value } else { 0.0 })
                .collect()
        })
        .collect()
}

fn mde_auc(a: usize, b: usize) -> Option<f64> {
    if a == 0 || b == 0 {
        return None;
    }
    let (a, b) = (a as f64, b as f64);
    Some(0.5 + (Z_ALPHA_ONE_SIDED_05 + Z_POWER_08) * ((a + b + 1.0) / (12.0 * a * b)).sqrt())
}

fn buys_clear_cost(row: &BuiltRow) -> bool {
    row.realised
        .as_ref()
        .is_ok_and(|realised| realised.ret_bps - row.cost_bps > 0.0)
}

pub fn build(
    config: &GailConfig,
    options: &BuildOptions,
    settings: &RowSettings,
    mut inputs: Inputs,
) -> Result<Version, String> {
    let trading = &config.trading;
    let horizon = settings.horizon_seconds;
    let purge = horizon + settings.exit_tolerance_seconds;
    let lineage = inputs.canonicalise();
    let replay = HistoryReplay::from_trading_config(trading);
    let prepared = replay.prepare(inputs.lake.clone());
    let (book, repeat_stats) = prices::PriceBook::build(&prepared, horizon);

    // Slippage from realised fills against the observed price at the fill.
    let observations = fill_observations(
        &inputs.fills,
        |exchange, symbol, ts| book.observed_at(exchange, symbol, ts),
        settings.entry_tolerance_seconds,
    );
    let slippage = SlippageModel::fit(&observations, trading.estimated_slippage_bps);

    let (decisions, extract) = rows::extract_decisions(&inputs.ledger);
    let features = rows::FeatureSource::new(HistoryReplay::from_trading_config(trading), prepared);
    let built = rows::build_rows(decisions, &features, &book, &slippage, settings);

    // Point-in-time check over every row with features or a label.
    let mut pit = PitCheck {
        rows_checked: 0,
        feature_after_decision: 0,
        entry_after_decision: 0,
        exit_before_horizon: 0,
        max_feature_lag_seconds: None,
        pass: true,
    };
    for row in &built {
        pit.rows_checked += 1;
        if let Some(ts) = row.feature_source_ts {
            if ts > row.decision.decision_ts {
                pit.feature_after_decision += 1;
            }
        }
        if let Ok(realised) = &row.realised {
            if realised.entry_ts > row.decision.decision_ts {
                pit.entry_after_decision += 1;
            }
            if realised.exit_ts < row.decision.decision_ts + horizon {
                pit.exit_before_horizon += 1;
            }
        }
    }
    pit.pass = pit.feature_after_decision == 0
        && pit.entry_after_decision == 0
        && pit.exit_before_horizon == 0;

    // Exclusions and the labelled pool.
    let mut exclusions: BTreeMap<String, usize> = BTreeMap::new();
    let mut pool = Vec::new();
    let mut live = Vec::new();
    for row in &built {
        // Gail never decides on a snapshot older than its TTL; neither does
        // a row.
        let fresh = row
            .feature_source_ts
            .is_some_and(|ts| row.decision.decision_ts - ts <= settings.entry_tolerance_seconds);
        if row.features.is_some() && !fresh {
            *exclusions.entry("stale_features".into()).or_default() += 1;
            continue;
        }
        if let (Ok(_), Some(ts)) = (&row.realised, row.feature_source_ts) {
            let lag = row.decision.decision_ts - ts;
            pit.max_feature_lag_seconds = Some(
                pit.max_feature_lag_seconds
                    .map_or(lag, |max: f64| max.max(lag)),
            );
        }
        match (&row.realised, row.features.is_some()) {
            (Ok(_), true) => pool.push(row),
            (Err(LabelGap::NotDue), true) => {
                *exclusions.entry("label_not_due".into()).or_default() += 1;
                live.push(row);
            }
            (Err(gap), _) => {
                *exclusions
                    .entry(format!(
                        "label_{}",
                        serde_json::to_value(gap)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_default()
                    ))
                    .or_default() += 1;
            }
            (Ok(_), false) => *exclusions.entry("no_lake_features".into()).or_default() += 1,
        }
    }
    pool.sort_by(|left, right| {
        left.decision
            .decision_ts
            .total_cmp(&right.decision.decision_ts)
            .then_with(|| left.decision.id.cmp(&right.decision.id))
    });
    if pool.len() < 6 {
        return Err(format!(
            "only {} labelled rows; too few for any split",
            pool.len()
        ));
    }

    // Splits by time, sized for power on independent decisions.
    let pool_thinned = thinned(&pool, horizon);
    let sigma = sd(&pool_thinned
        .iter()
        .map(|row| row.ret_bps - row.cost_bps)
        .collect::<Vec<_>>());
    let incumbent_pnls = pool
        .iter()
        .filter_map(|row| row.incumbent_action().and_then(|action| row.pnl(action)))
        .collect::<Vec<_>>();
    let incumbent_gap = mean(&incumbent_pnls)
        .map(f64::abs)
        .filter(|delta| *delta > 0.0);
    let (delta, delta_source) = match (options.min_effect_bps, incumbent_gap) {
        (Some(delta), _) => (
            Some(delta),
            format!(
                "operator-set minimum effect of interest (--dataset-min-effect-bps); the served model's own \
                 gap to always-hold is {}",
                incumbent_gap.map_or_else(|| "0 (it always holds)".to_string(), |gap| format!("{gap:.2} bps"))
            ),
        ),
        (None, Some(gap)) => (
            Some(gap),
            "|mean realised P&L per decision of the served model's recorded call| over the labelled pool \
             (the gap to always-hold a replacement must resolve)"
                .to_string(),
        ),
        (None, None) => (
            None,
            "none: the served model's recorded calls earn exactly always-hold, so there is no gap to size for, \
             and no --dataset-min-effect-bps was given"
                .to_string(),
        ),
    };
    let n_required = match (sigma, delta) {
        (Some(sigma), Some(delta)) => stats::power_rows(sigma, delta),
        _ => None,
    };
    let times = pool_thinned.iter().map(|row| row.ts).collect::<Vec<_>>();
    let independent = times.len();
    let (method, eval_size, sufficient) = match n_required {
        Some(needed) if independent >= 3 * needed => (
            "time-ordered; held-out and validation each the power-sized count of independent decisions; train the rest".to_string(),
            needed,
            true,
        ),
        _ => (
            "time-ordered equal thirds of independent decisions (fallback: the pool is smaller than three power-sized splits)"
                .to_string(),
            independent / 3,
            false,
        ),
    };
    let eval_size = eval_size.max(1);
    let heldout_start = times[independent.saturating_sub(eval_size)];
    let validation_end = heldout_start - purge;
    let before = times.partition_point(|ts| *ts < validation_end);
    let validation_start = times[before.saturating_sub(eval_size)];
    let train_end = validation_start - purge;
    let assign = |ts: f64| {
        if ts >= heldout_start {
            Some(Split::Heldout)
        } else if ts >= validation_start && ts < validation_end {
            Some(Split::Validation)
        } else if ts < train_end {
            Some(Split::Train)
        } else {
            None
        }
    };
    let mut by_split: BTreeMap<Split, Vec<&BuiltRow>> = BTreeMap::new();
    for row in &pool {
        match assign(row.decision.decision_ts) {
            Some(split) => by_split.entry(split).or_default().push(row),
            None => *exclusions.entry("purge_gap".into()).or_default() += 1,
        }
    }
    let train = by_split.remove(&Split::Train).unwrap_or_default();
    let validation = by_split.remove(&Split::Validation).unwrap_or_default();
    let heldout = by_split.remove(&Split::Heldout).unwrap_or_default();
    if train.is_empty() || heldout.is_empty() {
        return Err("the time split left an empty train or held-out split".into());
    }
    let split_plan = SplitPlan {
        method,
        purge_seconds: purge,
        train_end_ts: train_end,
        validation_start_ts: validation_start,
        validation_end_ts: validation_end,
        heldout_start_ts: heldout_start,
        independent_decisions: independent,
        sigma_bps: sigma,
        delta_bps: delta,
        delta_source: delta_source.clone(),
        n_required_per_eval_split: n_required,
        power_sufficient: sufficient,
        heldout_mde_bps: sigma.map(|sigma| {
            (Z_ALPHA_ONE_SIDED_05 + Z_POWER_08) * sigma
                / (thinned(&heldout, horizon).len().max(1) as f64).sqrt()
        }),
    };

    // Predictability on this version's own split.
    let train_pred = thinned(&train, horizon);
    let validation_pred = thinned(&validation, horizon);
    let heldout_pred = thinned(&heldout, horizon);
    let table = predictability::check(horizon, &train_pred, &validation_pred, &heldout_pred);
    let train_rule = predictability::best_train_rule(&train_pred);
    let predictability = Predictability {
        edge: table.edge,
        edge_per_decision_bps: table.edge_per_decision_bps,
        best_train_rule: train_rule.as_ref().map(|rule| rule.description.clone()),
        table,
    };

    // E1.
    let schema = crate::trading::quant_net_edge_feature_schema();
    let train_u = unique_observations(&train);
    let validation_u = unique_observations(&validation);
    let heldout_u = unique_observations(&heldout);
    let live_u = unique_observations(&live);
    let (train_x, validation_x, heldout_x, live_x) = (
        matrix(&train_u),
        matrix(&validation_u),
        matrix(&heldout_u),
        matrix(&live_u),
    );
    let mut notes = Vec::new();
    let train_vs_validation = adversarial::two_sample_test(&train_x, &validation_x, SEED);
    let train_vs_heldout = adversarial::two_sample_test(&train_x, &heldout_x, SEED + 1);
    let live_vs_train = adversarial::two_sample_test(&train_x, &live_x, SEED + 2);
    if live_vs_train.is_none() {
        notes.push(format!(
            "live-vs-train not computed: {} unlabelled recent decisions with features (needs at least 2)",
            live_u.len()
        ));
    }
    let mut mde = BTreeMap::new();
    for (name, b) in [
        ("train_vs_validation", validation_x.len()),
        ("train_vs_heldout", heldout_x.len()),
        ("live_vs_train", live_x.len()),
    ] {
        if let Some(value) = mde_auc(train_x.len(), b) {
            mde.insert(name.to_string(), value);
        }
    }
    let train_label = train_u
        .iter()
        .map(|row| buys_clear_cost(row))
        .collect::<Vec<_>>();
    let leakage_probe = adversarial::leakage_probe(
        &train_x,
        &train_label,
        &schema.names,
        "buy_clears_cost",
        SEED + 3,
    );
    if leakage_probe.is_none() {
        notes.push("leakage probe not computed: the train label has one class".into());
    }
    let purge_sensitivity = purge_sensitivity(&pool, &validation_u, validation_start, purge);
    let flagged = leakage_probe
        .as_ref()
        .map(|probe| !probe.flagged.is_empty())
        .unwrap_or(false);
    if flagged {
        notes.push(
            "leakage probe flagged features associated with the label beyond the family-wise null; the \
             point-in-time check rules out look-ahead in their source times, so each is genuine signal or a \
             leak through a path the check cannot see, and needs a reviewed explanation before approval"
                .into(),
        );
    }
    let sensitive = purge_sensitivity
        .as_ref()
        .is_some_and(|value| value.sensitive);
    let effective_n = BTreeMap::from([
        ("train".to_string(), train_u.len()),
        ("validation".to_string(), validation_u.len()),
        ("heldout".to_string(), heldout_u.len()),
        ("live".to_string(), live_u.len()),
    ]);
    let mut drift_by_feature = BTreeMap::new();
    for (name, other) in [("train_vs_heldout", &heldout_x), ("live_vs_train", &live_x)] {
        let drift = feature_drift(&train_x, other, &schema.names);
        if !drift.is_empty() {
            drift_by_feature.insert(name.to_string(), drift);
        }
    }
    let e1 = E1Report {
        classifier:
            "Gail ELM (crate::elm, 32 hidden units, class-balanced, 2-fold cross-fitted AUC)".into(),
        permutations: adversarial::PERMUTATIONS,
        effective_n,
        train_vs_validation,
        train_vs_heldout,
        live_vs_train,
        mde_auc: mde,
        leakage_probe,
        drift_by_feature,
        purge_sensitivity,
        pass: pit.pass && !sensitive,
        pit: pit.clone(),
        notes,
    };

    // E2 on held-out independent decisions.
    let heldout_ids = heldout_pred
        .iter()
        .map(|row| (row.key.clone(), row.ts.to_bits()))
        .collect::<BTreeSet<_>>();
    let challenge_pool_rows = heldout
        .iter()
        .copied()
        .filter(|row| heldout_ids.contains(&(row.pair_key(), row.decision.decision_ts.to_bits())))
        .collect::<Vec<_>>();
    let pool_x = matrix(&challenge_pool_rows);
    let (shift_reference, shift_name) = if live_x.len() >= 2 {
        (&live_x, "live")
    } else {
        (&heldout_x, "heldout")
    };
    let regime = adversarial::propensity(&train_x, shift_reference, &pool_x, SEED + 4);
    let train_vol = train_u
        .iter()
        .filter_map(|row| row.realised_vol_pct)
        .collect::<Vec<_>>();
    let vol_median = stats::quantile(&train_vol, 0.5);
    let (calm, volatile): (Vec<&BuiltRow>, Vec<&BuiltRow>) = train_u
        .iter()
        .copied()
        .filter(|row| row.realised_vol_pct.is_some())
        .partition(|row| {
            vol_median.is_some_and(|median| row.realised_vol_pct.unwrap_or(0.0) <= median)
        });
    let high_vol = adversarial::propensity(&matrix(&calm), &matrix(&volatile), &pool_x, SEED + 5);
    let regime_method = format!(
        "fallback until a regime model (T2) exists: regime_shifted = ELM propensity of looking like the {shift_name} set \
         rather than train, above its permutation-null q95; high_vol = propensity of looking like train rows above the \
         train median realised hourly volatility, above its permutation-null q95"
    );
    let inputs_e2 = challenge_pool_rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let realised = row.realised.as_ref().expect("pool rows are labelled");
            let label = row.label().unwrap_or(Action::Hold);
            let incumbent = row.incumbent_action();
            ChallengeInput {
                id: row.decision.id.clone(),
                ts: row.decision.decision_ts,
                key: row.pair_key(),
                ret_bps: realised.ret_bps,
                cost_bps: row.cost_bps,
                label,
                incumbent,
                incumbent_pnl: incumbent.and_then(|action| row.pnl(action)),
                label_pnl: row.pnl(label).unwrap_or(0.0),
                sell_executable: row.sell_executable,
                rule_direction: train_rule
                    .as_ref()
                    .zip(pred_row(row))
                    .map(|(rule, pred)| rule.direction(&pred))
                    .unwrap_or(0),
                regime_shifted: regime
                    .as_ref()
                    .is_some_and(|(scores, q95)| scores[index] > *q95),
                high_vol: high_vol
                    .as_ref()
                    .is_some_and(|(scores, q95)| scores[index] > *q95),
            }
        })
        .collect::<Vec<_>>();
    let e2 = challenge::build(&inputs_e2, sigma, delta, &delta_source, &regime_method);

    // Targets from the train split's own frequencies.
    let mut train_label_counts: BTreeMap<Action, usize> = BTreeMap::new();
    for row in &train {
        if let Some(label) = row.label() {
            *train_label_counts.entry(label).or_default() += 1;
        }
    }
    let train_n = train.len().max(1) as f64;
    let risk = train
        .iter()
        .filter(|row| row.pnl(Action::Buy).is_some_and(|pnl| pnl < 0.0))
        .count() as f64
        / train_n;

    // Regime tags for held-out rows.
    let mut regime_tags: BTreeMap<String, Vec<&'static str>> = BTreeMap::new();
    for entry in &e2.entries {
        regime_tags.insert(entry.id.clone(), entry.tags.clone());
    }

    let feature_schema_id = schema.id.clone();
    let row_json = |row: &BuiltRow, split: Split| -> Value {
        let label = row.label().unwrap_or(Action::Hold);
        let confidence = train_label_counts.get(&label).copied().unwrap_or(0) as f64 / train_n;
        let target = rows::target_answer(row, label, confidence, risk);
        let realised = row.realised.as_ref().ok();
        let outcomes = row.outcome_by_action().unwrap_or_default();
        let incumbent = row.incumbent_action();
        json!({
            "id": row.decision.id,
            "split": split.name(),
            "decision_ts": row.decision.decision_ts,
            "exchange": row.decision.exchange,
            "symbol": row.decision.symbol,
            "system_sha256": row.decision.system_sha256,
            "prompt_sha256": row.decision.prompt_sha256,
            "prompt_variant": row.decision.prompt_variant,
            "messages": [
                {"role": "system", "content": row.decision.system_prompt},
                {"role": "user", "content": row.decision.user_prompt},
            ],
            "target": {"role": "assistant", "content": target.to_string()},
            "label": {
                "action": label.as_str(),
                "ret_bps": realised.map(|value| value.ret_bps),
                "cost_bps": row.cost_bps,
                "horizon_s": settings.horizon_seconds,
                "entry_ts": realised.map(|value| value.entry_ts),
                "exit_ts": realised.map(|value| value.exit_ts),
                "entry_price": realised.map(|value| value.entry_price),
                "exit_price": realised.map(|value| value.exit_price),
                "price_exchange": row.decision.exchange,
            },
            "outcome_by_action": outcomes
                .iter()
                .map(|(action, value)| (action.as_str().to_string(), json!(value)))
                .collect::<serde_json::Map<_, _>>(),
            "incumbent_action": incumbent.map(Action::as_str),
            "incumbent_source": {
                "kind": "recorded_majority",
                "answers": row.decision.answers.len(),
                "models": row
                    .decision
                    .answers
                    .iter()
                    .filter_map(|answer| answer.model.clone())
                    .collect::<BTreeSet<_>>(),
            },
            "recorded_response": row.decision.answers.iter().map(|answer| json!({
                "request_id": answer.request_id,
                "created_ts": answer.created_ts,
                "provider": answer.provider,
                "model": answer.model,
                "action": answer.action.map(Action::as_str),
                "schema_ok": answer.schema_ok,
                "content": answer.response,
            })).collect::<Vec<_>>(),
            "features": row.features,
            "feature_schema": feature_schema_id,
            "feature_source_ts": row.feature_source_ts,
            "prompt_features": row.decision.prompt_features,
            "regime": {
                "fear_greed": row.decision.fng,
                "realised_hourly_vol_pct": row.realised_vol_pct,
                "challenge_tags": regime_tags.get(&row.decision.id),
            },
            "data_quality": {
                "repeat_touched": row.repeat_touched,
                "exact_zero_return": realised.is_some_and(|value| value.ret_bps == 0.0),
                "slippage_source": row.slippage.source,
                "slippage_level": row.slippage.level,
                "slippage_n": row.slippage.n,
                "slippage_bps_per_side": row.slippage.bps_per_side,
                "sell_executable": row.sell_executable,
                "holding_usd": row.decision.holding_usd,
            },
            "licence": row_licence(&row.decision.exchange, row.decision.fng.is_some()),
        })
    };
    let mut split_rows: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut splits: BTreeMap<String, SplitCounts> = BTreeMap::new();
    for (split, rows_of) in [
        (Split::Train, &train),
        (Split::Validation, &validation),
        (Split::Heldout, &heldout),
    ] {
        split_rows.insert(
            split.name().into(),
            rows_of.iter().map(|row| row_json(row, split)).collect(),
        );
        splits.insert(split.name().into(), split_counts(rows_of, horizon));
    }
    let by_id = heldout
        .iter()
        .map(|row| (row.decision.id.clone(), *row))
        .collect::<BTreeMap<_, _>>();
    let challenge_rows = e2
        .entries
        .iter()
        .filter_map(|entry| {
            let row = by_id.get(&entry.id)?;
            let mut value = row_json(row, Split::Heldout);
            value["challenge"] = serde_json::to_value(entry).unwrap_or(Value::Null);
            Some(value)
        })
        .collect::<Vec<_>>();

    // Slippage per row group.
    let mut row_groups: BTreeMap<String, SlippageGroup> = BTreeMap::new();
    let mut rows_by_source: BTreeMap<String, usize> = BTreeMap::new();
    for row in train.iter().chain(&validation).chain(&heldout) {
        let estimate = &row.slippage;
        let group = row_groups
            .entry(row.pair_key())
            .or_insert_with(|| SlippageGroup {
                rows: 0,
                source: estimate.source,
                level: serde_json::to_value(estimate.level)
                    .ok()
                    .and_then(|value| value.as_str().map(str::to_string))
                    .unwrap_or_default(),
                n: estimate.n,
                bps_per_side: estimate.bps_per_side,
                ci_low: estimate.ci_low,
                ci_high: estimate.ci_high,
            });
        group.rows += 1;
        *rows_by_source
            .entry(match estimate.source {
                SlippageSource::Fitted => "fitted".into(),
                SlippageSource::Bootstrap => "bootstrap".into(),
            })
            .or_default() += 1;
    }
    let slippage_report = SlippageReport {
        method: "per side: (fill / observed lake price at the fill - 1) x 1e4, signed so a worse fill costs; \
                 observed price no older than the entry tolerance; per-venue mean with pairs partially pooled \
                 toward their venue (method-of-moments between-pair variance); 95 % normal interval; a venue \
                 with fewer than 2 fills uses the configured slippage as a labelled bootstrap"
            .into(),
        fills_seen: inputs.fills.len(),
        fill_observations: observations.len(),
        bootstrap_bps_per_side: trading.estimated_slippage_bps,
        venues: slippage.summary(),
        row_groups,
        rows_by_source,
    };

    // Quality.
    let all_split = train
        .iter()
        .chain(&validation)
        .chain(&heldout)
        .copied()
        .collect::<Vec<_>>();
    let mut missing_values: BTreeMap<String, usize> = BTreeMap::new();
    for row in &all_split {
        for (name, value) in schema
            .names
            .iter()
            .zip(row.features.as_deref().unwrap_or_default())
        {
            // Each optional input carries a `_missing` indicator.
            if !value.is_finite() || (name.ends_with("_missing") && *value == 1.0) {
                *missing_values.entry(name.clone()).or_default() += 1;
            }
        }
    }
    let mut missing_prompt: BTreeMap<String, usize> = BTreeMap::new();
    for row in &all_split {
        let features = &row.decision.prompt_features;
        for (name, value) in [
            ("24h_chg", features.chg_24h_pct),
            ("m_short", features.m_short_pct),
            ("m_mid", features.m_mid_pct),
            ("m_long", features.m_long_pct),
            ("vol", features.vol_pct),
            ("dd", features.dd_pct),
            ("v_reg", features.v_reg),
        ] {
            if value.is_none() {
                *missing_prompt.entry(name.into()).or_default() += 1;
            }
        }
        if row.decision.fng.is_none() {
            *missing_prompt.entry("fear_greed".into()).or_default() += 1;
        }
    }
    let zero = all_split
        .iter()
        .filter(|row| {
            row.realised
                .as_ref()
                .is_ok_and(|value| value.ret_bps == 0.0)
        })
        .count();
    let ids = all_split
        .iter()
        .map(|row| row.decision.id.as_str())
        .collect::<BTreeSet<_>>();
    let quality = Quality {
        duplicate_answers: extract.duplicate_answers,
        duplicate_ids: all_split.len() - ids.len(),
        rows_sharing_an_observation: all_split.len() - unique_observations(&all_split).len(),
        staleness: repeat_stats,
        stale_entry_rows: exclusions.get("label_stale_entry").copied().unwrap_or(0),
        repeat_touched_rows: all_split.iter().filter(|row| row.repeat_touched).count(),
        exact_zero_returns: zero,
        exact_zero_share: (!all_split.is_empty()).then(|| zero as f64 / all_split.len() as f64),
        missing_feature_values: missing_values,
        rows_without_features: exclusions.get("no_lake_features").copied().unwrap_or(0),
        missing_prompt_features: missing_prompt,
        known_gaps: vec![
            format!(
                "multi-market advisory prompts are excluded in this format version ({} prompts)",
                extract.multi_market_prompts
            ),
            "price_change_1h and volume_change are not stored in the lake, so the reconstructed quant_net_edge \
             vector always carries them as missing (the live vector had them when the ticker did)"
                .into(),
            "the quant_net_edge vector is reconstructed from lake rows; the live vector came from the fresher \
             in-memory snapshot"
                .into(),
            "no regime model (T2) yet: regime_shifted and high_vol use the propensity fallback".into(),
        ],
    };

    let mut venues: BTreeMap<String, usize> = BTreeMap::new();
    for row in &all_split {
        *venues
            .entry(row.decision.exchange.to_ascii_lowercase())
            .or_default() += 1;
    }
    let fear_greed_rows = all_split
        .iter()
        .filter(|row| row.decision.fng.is_some())
        .count();
    let licence = licence_report(&venues, fear_greed_rows, &schema.names);
    let feature_schema = schema.clone();

    // Identity: inputs, settings and code.
    let settings_json = serde_json::to_string(settings).unwrap_or_default();
    let identity = sha256_hex(
        format!(
            "{}|{}|{}|{}|{}|{}|{:?}|{:?}",
            lineage.ledger_sha256,
            lineage.lake_sha256,
            lineage.fills_sha256,
            env!("GAIL_GIT_COMMIT"),
            settings_json,
            trading.estimated_slippage_bps,
            options.min_effect_bps,
            options.since
        )
        .as_bytes(),
    );
    let as_of_compact = utc(options.as_of).replace(['-', ':'], "");
    let dataset_id = format!(
        "gail-advisory-{}s-{}-{}",
        horizon as u64,
        as_of_compact,
        &identity[..8]
    );

    let elm_manifest = DatasetManifest {
        format_version: 1,
        dataset_id: format!("{dataset_id}-quant-net-edge"),
        permitted: false,
        fixture_only: false,
        tenant_scope: "local".into(),
        domain_scope: "trading".into(),
        task_id: "quant_net_edge".into(),
        task_kind: TaskKind::Regression,
        feature_schema: schema.clone(),
        target_schema_id: "gail-quant-net-edge-realised:v1".into(),
        target_names: vec!["net_edge_bps".into()],
        target_units: vec!["bps".into()],
        class_mapping: Vec::new(),
        horizon_seconds: Some(horizon as u64),
        provenance: format!(
            "gail elm-dataset-build {dataset_id}: train and validation rows; target = realised long (buy) return \
             minus the round-trip cost"
        ),
        restriction: Some(PERSONAL_TRADING_ONLY.into()),
        records: train
            .iter()
            .chain(&validation)
            .filter_map(|row| {
                let realised = row.realised.as_ref().ok()?;
                let features = row.features.clone()?;
                if !features.iter().all(|value| value.is_finite()) {
                    return None;
                }
                let observed = row.feature_source_ts?;
                Some(DatasetRecord {
                    record_id: row.decision.id.clone(),
                    group_id: row.pair_key(),
                    subgroup_id: row.decision.exchange.clone(),
                    event_time: observed,
                    observation_time: observed,
                    decision_time: row.decision.decision_ts,
                    label_available_time: realised.exit_ts,
                    features,
                    target: vec![realised.ret_bps - row.cost_bps],
                })
            })
            .collect(),
    };

    let manifest = Manifest {
        format: FORMAT,
        dataset_id,
        permitted: false,
        restriction: PERSONAL_TRADING_ONLY,
        approval: Approval {
            state: "pending",
            approved_by: None,
            approved_ts: None,
            manifest_sha256: None,
        },
        build: Build {
            as_of: options.as_of,
            as_of_utc: utc(options.as_of),
            since: options.since,
            code_commit: env!("GAIL_GIT_COMMIT").into(),
            build_version: env!("GAIL_BUILD_VERSION").into(),
            command: options.command.clone(),
        },
        settings: Settings {
            rows: settings.clone(),
            purge_seconds: purge,
            tolerance_sources: BTreeMap::from([
                (
                    "horizon_seconds",
                    "trading.markout_horizon_seconds (or --dataset-horizon-seconds)",
                ),
                (
                    "entry_tolerance_seconds",
                    "trading.market_snapshot_ttl_seconds",
                ),
                (
                    "exit_tolerance_seconds",
                    "trading.quant_shadow_expiry_seconds",
                ),
                ("fee_bps_per_side", "trading.estimated_fee_bps"),
                (
                    "sell_min_holding_usd",
                    "advisor dust threshold for listing holdings",
                ),
            ]),
            slippage_bootstrap_bps_per_side: trading.estimated_slippage_bps,
        },
        lineage,
        feature_schema,
        extract,
        exclusions,
        split_plan,
        splits,
        slippage: slippage_report,
        quality,
        predictability,
        e1,
        e2,
        licence,
        included_datasheets: Vec::new(),
        files: Vec::new(),
    };
    Ok(Version {
        manifest,
        splits: split_rows,
        challenge: challenge_rows,
        elm_manifest,
    })
}

/// Single-feature AUCs of `b` against `a`, largest |AUC - 0.5| first.
fn feature_drift(a: &[Vec<f64>], b: &[Vec<f64>], names: &[String]) -> Vec<(String, f64)> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let labels = std::iter::repeat_n(false, a.len())
        .chain(std::iter::repeat_n(true, b.len()))
        .collect::<Vec<_>>();
    let mut drift = names
        .iter()
        .enumerate()
        .filter_map(|(column, name)| {
            let values = a.iter().chain(b).map(|row| row[column]).collect::<Vec<_>>();
            stats::auc(&values, &labels).map(|value| (name.clone(), value))
        })
        .collect::<Vec<_>>();
    drift.sort_by(|left, right| {
        (right.1 - 0.5)
            .abs()
            .total_cmp(&(left.1 - 0.5).abs())
            .then_with(|| left.0.cmp(&right.0))
    });
    drift
}

fn purge_sensitivity(
    pool: &[&BuiltRow],
    validation: &[&BuiltRow],
    validation_start: f64,
    purge: f64,
) -> Option<PurgeSensitivity> {
    if validation.len() < 2 {
        return None;
    }
    let validation_x = matrix(validation);
    let validation_y = validation
        .iter()
        .map(|row| buys_clear_cost(row))
        .collect::<Vec<_>>();
    let multipliers = vec![0.0, 1.0, 2.0];
    let mut train_rows = Vec::new();
    let mut aucs = Vec::new();
    let mut null = Vec::new();
    for multiplier in &multipliers {
        let end = validation_start - multiplier * purge;
        let train = unique_observations(
            &pool
                .iter()
                .copied()
                .filter(|row| row.decision.decision_ts < end)
                .collect::<Vec<_>>(),
        );
        train_rows.push(train.len());
        let x = matrix(&train);
        let y = train
            .iter()
            .map(|row| buys_clear_cost(row))
            .collect::<Vec<_>>();
        let scores = adversarial::fit_and_score(&x, &y, &validation_x, SEED + 10);
        aucs.push(scores.and_then(|scores| stats::auc(&scores, &validation_y)));
        if *multiplier == 1.0 {
            let mut rng = stats::SplitMix64::new(SEED + 11);
            let mut permuted = y.clone();
            for round in 0..adversarial::PERMUTATIONS {
                rng.shuffle(&mut permuted);
                if let Some(value) = adversarial::fit_and_score(
                    &x,
                    &permuted,
                    &validation_x,
                    SEED + 100 + round as u64,
                )
                .and_then(|scores| stats::auc(&scores, &validation_y))
                {
                    null.push(value);
                }
            }
        }
    }
    let q50 = stats::quantile(&null, 0.5);
    let q95 = stats::quantile(&null, 0.95);
    let sensitive = match (aucs[0], aucs[1], q50, q95) {
        (Some(unpurged), Some(purged), Some(q50), Some(q95)) => unpurged - purged > q95 - q50,
        _ => false,
    };
    Some(PurgeSensitivity {
        label: "buy_clears_cost".into(),
        purge_multipliers: multipliers,
        train_rows,
        validation_auc: aucs,
        null_q50: q50,
        null_q95: q95,
        sensitive,
    })
}

fn split_counts(rows: &[&BuiltRow], horizon: f64) -> SplitCounts {
    let mut counts = SplitCounts {
        rows: rows.len(),
        independent_decisions: thinned(rows, horizon).len(),
        unique_observations: unique_observations(rows).len(),
        symbols: rows
            .iter()
            .map(|row| row.pair_key())
            .collect::<BTreeSet<_>>()
            .len(),
        first_ts: rows
            .iter()
            .map(|row| row.decision.decision_ts)
            .min_by(f64::total_cmp),
        last_ts: rows
            .iter()
            .map(|row| row.decision.decision_ts)
            .max_by(f64::total_cmp),
        ..SplitCounts::default()
    };
    for row in rows {
        if let Some(label) = row.label() {
            *counts.labels.entry(label.as_str().into()).or_default() += 1;
        }
        let incumbent = row.incumbent_action().map(Action::as_str).unwrap_or("none");
        *counts.incumbent.entry(incumbent.into()).or_default() += 1;
        if row
            .realised
            .as_ref()
            .is_ok_and(|value| value.ret_bps == 0.0)
        {
            counts.exact_zero_returns += 1;
        }
        counts.repeat_touched += usize::from(row.repeat_touched);
        counts.personal_trading_only_rows += 1;
    }
    counts
}

fn venue_source(exchange: &str) -> String {
    format!("{}_rest_market_data", exchange.to_ascii_lowercase())
}

/// Every row quotes a venue's prices and the operator's account there, so every
/// row is restricted, with everything computed from it.
fn row_licence(exchange: &str, quotes_fear_greed: bool) -> Value {
    let mut sources = vec![venue_source(exchange), "gail_portfolio_state".to_string()];
    if quotes_fear_greed {
        sources.push("alternative_me_fear_greed".into());
    }
    sources.push("served_model_responses".into());
    json!({
        "sources": sources,
        "tags": [PERSONAL_TRADING_ONLY],
        "restriction": PERSONAL_TRADING_ONLY,
        "status": venue_status(exchange),
    })
}

/// Licences of a version holding `venues` (rows per venue).
fn licence_report(
    venues: &BTreeMap<String, usize>,
    fear_greed_rows: usize,
    feature_names: &[String],
) -> Licence {
    let rows = venues.values().sum::<usize>();
    let restricted = || Some(PERSONAL_TRADING_ONLY.to_string());
    let mut sources = venues
        .iter()
        .map(|(venue, count)| LicenceSource {
            id: venue_source(venue),
            description: format!(
                "{venue} public ticker read by Gail via OctoBot and stored in the market lake"
            ),
            status: venue_status(venue),
            restriction: restricted(),
            rows: *count,
        })
        .collect::<Vec<_>>();
    sources.push(LicenceSource {
        id: "alternative_me_fear_greed".into(),
        description: "alternative.me Crypto Fear & Greed Index, quoted in the advisory prompt"
            .into(),
        status: "free API; the provider asks for attribution".into(),
        restriction: None,
        rows: fear_greed_rows,
    });
    sources.push(LicenceSource {
        id: "gail_portfolio_state".into(),
        description: "the operator's own venue account, quoted in the advisory prompt".into(),
        status: format!("account data; policy of {POLICY_DATE}"),
        restriction: restricted(),
        rows,
    });
    sources.push(LicenceSource {
        id: "served_model_responses".into(),
        description:
            "recorded answers of the advisory models Gail served to prompts holding the data above \
                      (recorded_response, incumbent_action)"
                .into(),
        status:
            "model output derived from restricted prompts; each served model's licence also applies"
                .into(),
        restriction: restricted(),
        rows,
    });
    let feature_sources = feature_names
        .iter()
        .map(|name| {
            (
                name.clone(),
                format!(
                    "venue ticker via the market lake (licence of the row's venue; {PERSONAL_TRADING_ONLY})"
                ),
            )
        })
        .collect();
    Licence {
        policy: format!("{POLICY_DATE}: \"{POLICY}\""),
        restriction: PERSONAL_TRADING_ONLY,
        sources,
        feature_sources,
        restrictions: vec![format!(
            "{PERSONAL_TRADING_ONLY}: this version, its challenge set and every model or report made from it serve \
             the operator's own trading only. They are never published, shared or exported, and never used to answer \
             another principal"
        )],
    }
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// A file only the operator's account can read.
fn private_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// A directory only the operator's account can enter.
fn private_directory(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

fn write_file(directory: &Path, name: &str, bytes: &[u8]) -> Result<FileEntry, String> {
    let path = directory.join(name);
    if let Some(parent) = path.parent() {
        private_directory(parent)
            .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    let mut file =
        private_file(&path).map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    Ok(FileEntry {
        name: name.into(),
        sha256: sha256_hex(bytes),
        rows: None,
    })
}

fn jsonl(rows: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
        out.extend(serde_json::to_vec(row).unwrap_or_default());
        out.push(b'\n');
    }
    out
}

/// Write the version into a hidden staging directory, then rename it into
/// place. An existing version is never overwritten.
pub fn write_version(
    root: &Path,
    directory: &Path,
    mut version: Version,
    include_datasheets: &[PathBuf],
) -> Result<(), String> {
    if directory.exists() {
        return Err(format!(
            "{} already exists; versions are immutable",
            directory.display()
        ));
    }
    std::fs::create_dir_all(root)
        .map_err(|error| format!("cannot create {}: {error}", root.display()))?;
    let staging = root.join(format!(".{}.partial", version.manifest.dataset_id));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)
            .map_err(|error| format!("cannot clear {}: {error}", staging.display()))?;
    }
    private_directory(&staging)
        .map_err(|error| format!("cannot create {}: {error}", staging.display()))?;
    let mut files = Vec::new();
    for (name, rows) in &version.splits {
        let mut entry = write_file(&staging, &format!("{name}.jsonl"), &jsonl(rows))?;
        entry.rows = Some(rows.len());
        files.push(entry);
    }
    let mut entry = write_file(&staging, "challenge.jsonl", &jsonl(&version.challenge))?;
    entry.rows = Some(version.challenge.len());
    files.push(entry);
    let elm =
        serde_json::to_vec_pretty(&version.elm_manifest).map_err(|error| error.to_string())?;
    let mut entry = write_file(&staging, "elm_quant_net_edge.json", &elm)?;
    entry.rows = Some(version.elm_manifest.records.len());
    files.push(entry);
    for path in include_datasheets {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let entry = write_file(&staging, &format!("included/{}", file_name(path)), &bytes)?;
        version.manifest.included_datasheets.push(entry.clone());
        files.push(entry);
    }
    version.manifest.files = files.clone();
    let sheet = datasheet::render(&version.manifest);
    let sheet_entry = write_file(&staging, "datasheet.md", sheet.as_bytes())?;
    files.push(sheet_entry);
    version.manifest.files = files.clone();
    let manifest =
        serde_json::to_vec_pretty(&version.manifest).map_err(|error| error.to_string())?;
    files.push(write_file(&staging, "manifest.json", &manifest)?);
    files.sort_by(|left, right| left.name.cmp(&right.name));
    let sums = files
        .iter()
        .map(|entry| format!("{}  {}\n", entry.sha256, entry.name))
        .collect::<String>();
    write_file(&staging, "SHA256SUMS", sums.as_bytes())?;
    std::fs::rename(&staging, directory)
        .map_err(|error| format!("cannot move {} into place: {error}", staging.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_round_trip() {
        let ts = parse_time("2026-12-30T12:34:56Z").unwrap();
        assert_eq!(utc(ts), "2026-12-30T12:34:56Z");
        assert_eq!(parse_time("1798000000").unwrap(), 1_798_000_000.0);
        assert_eq!(utc(0.0), "1970-01-01T00:00:00Z");
        assert!(parse_time("yesterday").is_err());
    }

    #[test]
    fn every_venue_row_is_personal_trading_only_under_the_policy() {
        for venue in ["binance", "bitget"] {
            let licence = row_licence(venue, true);
            assert_eq!(licence["restriction"], PERSONAL_TRADING_ONLY, "{venue}");
            assert_eq!(licence["tags"], json!([PERSONAL_TRADING_ONLY]), "{venue}");
            assert!(
                licence["status"]
                    .as_str()
                    .unwrap()
                    .starts_with("policy of 2026-12-30"),
                "{licence}"
            );
        }
        let venues = BTreeMap::from([("binance".to_string(), 3), ("bitget".to_string(), 5)]);
        let report = licence_report(&venues, 4, &["price".to_string()]);
        assert_eq!(report.restriction, PERSONAL_TRADING_ONLY);
        assert!(report.policy.contains(POLICY));
        for source in &report.sources {
            let expected = (source.id != "alternative_me_fear_greed")
                .then(|| PERSONAL_TRADING_ONLY.to_string());
            assert_eq!(source.restriction, expected, "{}", source.id);
            assert!(!source.status.contains("pending"), "{}", source.status);
            assert!(!source.status.contains("unreviewed"), "{}", source.status);
        }
        assert!(report.feature_sources["price"].contains(PERSONAL_TRADING_ONLY));
        assert!(!report.restrictions.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn version_files_are_readable_by_the_operator_only() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("version");
        write_file(&directory, "included/sheet.md", b"x").unwrap();
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&directory), 0o700);
        assert_eq!(mode(&directory.join("included")), 0o700);
        assert_eq!(mode(&directory.join("included/sheet.md")), 0o600);
    }

    #[test]
    fn auc_detection_limit_shrinks_with_rows() {
        let small = mde_auc(50, 50).unwrap();
        let large = mde_auc(5_000, 5_000).unwrap();
        assert!(small > large && large > 0.5);
    }
}
