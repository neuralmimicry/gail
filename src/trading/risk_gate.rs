//! The advisor risk gate, calibrated and refitted from outcomes.
//!
//! Gail used to stop every order whose average advisor risk score was 0.72 or
//! more, a number picked by hand. Here the score is not assumed to predict an
//! adverse move: it is calibrated and checked against logged outcomes.
//!
//! This module keeps one sample per market and horizon (what was known at the
//! decision, then what the price did) and every few hours it
//!
//! 1. **calibrates** the probability of an adverse move by walk-forward
//!    logistic regression. It starts from the base rate and adds a feature
//!    group (the market's own volatility, the advisors' risk score, the market
//!    regime) only when that lowers the out-of-sample Brier score with a 95 %
//!    interval that excludes zero. With no accepted group there is no model.
//! 2. **moves the threshold**. The gate compares the *percentile* of the
//!    calibrated probability with a threshold that starts at
//!    [`BOOTSTRAP_GATE`]. It moves only when a threshold chosen on the earlier
//!    outcomes also separates the later ones, each group is large enough to
//!    detect the minimum net edge, and by no more than the uncertainty of the
//!    choice itself. It returns to the bootstrap when later outcomes reject it.
//!
//! Buys and sells are calibrated apart: a fall hurts one and a rise the other.
//! Without a model, or without the volatility of the market at hand, the gate
//! falls back to the old rule, the raw score against [`BOOTSTRAP_GATE`].

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    datalake::market_feature_key,
    octobot::MarketSnapshot,
    outcomes::TradeMarkout,
    regime_tags::RegimeTags,
    state::TradeAction,
    stats::{
        LogisticModel, Standardiser, auc, brier, central_interval, cluster_bootstrap,
        clusters_by_key, fit_logistic, mean_and_sd, quantile, required_sample_size,
    },
};

/// BOOTSTRAP value, not fitted: the hand-picked risk limit Gail shipped with.
/// It is the starting threshold and the fallback, and nothing else.
pub const BOOTSTRAP_GATE: f64 = 0.72;

/// Conventional error rates of the tests below (one-sided 5 %, 80 % power).
const ALPHA: f64 = 0.05;
const POWER: f64 = 0.8;
/// Resamples behind each interval, and behind each choice of threshold.
const RESAMPLES: usize = 1_000;
const THRESHOLD_RESAMPLES: usize = 200;
/// Chunks of the expanding walk-forward: the first only trains.
const FOLDS: usize = 6;
/// Resolution of the threshold search.
const GRID_STEP: f64 = 0.05;
/// Markets move together, so outcomes in the same hour count as one.
const CLUSTER_SECONDS: f64 = 3_600.0;
/// Differences in Brier score up to this are arithmetic, not evidence.
const ROUNDING: f64 = 1e-9;
/// Threshold changes remembered for the status report.
const CHANGES_KEPT: usize = 50;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RiskGateConfig {
    /// Calibrate the gate from outcomes. When off, the raw advisor risk is
    /// compared with the bootstrap value.
    pub enabled: bool,
    /// Resolved samples kept.
    pub ledger_size: usize,
    /// How often the gate is refitted and the trading evidence recomputed.
    pub refit_interval_seconds: u64,
}

impl Default for RiskGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ledger_size: 4_000,
            refit_interval_seconds: 6 * 3_600,
        }
    }
}

impl RiskGateConfig {
    pub fn normalize(&mut self) {
        self.ledger_size = self.ledger_size.clamp(100, 20_000);
        self.refit_interval_seconds = self.refit_interval_seconds.clamp(600, 7 * 86_400);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateSide {
    Buy,
    Sell,
}

impl GateSide {
    pub fn of(action: &TradeAction) -> Self {
        match action {
            TradeAction::Sell | TradeAction::StrongSell => Self::Sell,
            _ => Self::Buy,
        }
    }
}

/// What one market looked like at a decision, and what it did next.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RiskSample {
    pub exchange: String,
    pub symbol: String,
    pub at: f64,
    pub due_at: f64,
    pub entry_price: f64,
    pub low_price: f64,
    pub high_price: f64,
    /// The advisors' average risk score.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advisor_risk: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volatility_day_pct: Option<f64>,
    pub regime: RegimeTags,
    /// Round-trip cost and the net edge a trade needs, when it was taken.
    pub cost_bps: f64,
    pub min_edge_bps: f64,
    /// First price at or after the horizon.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_price: Option<f64>,
    /// What the holdings the advisors were shown missed, if anything.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holdings: Option<String>,
}

impl RiskSample {
    fn move_bps(&self, price: f64) -> f64 {
        (price / self.entry_price - 1.0) * 10_000.0
    }

    /// Whether the price moved against `side` within the horizon by at least
    /// what a round trip costs plus the edge a trade needs.
    fn adverse(&self, side: GateSide) -> bool {
        let limit = self.cost_bps + self.min_edge_bps;
        match side {
            GateSide::Buy => self.move_bps(self.low_price) <= -limit,
            GateSide::Sell => self.move_bps(self.high_price) >= limit,
        }
    }

    /// Return of acting on `side` at the horizon, after costs.
    fn net_bps(&self, side: GateSide) -> Option<f64> {
        let move_bps = self.move_bps(self.exit_price?);
        Some(match side {
            GateSide::Buy => move_bps - self.cost_bps,
            GateSide::Sell => -move_bps - self.cost_bps,
        })
    }

    fn features(&self, group: FeatureGroup) -> Vec<f64> {
        let ln = |value: Option<f64>| value.filter(|value| *value > 0.0).map_or(f64::NAN, f64::ln);
        match group {
            FeatureGroup::MarketVolatility => vec![ln(self.volatility_day_pct)],
            FeatureGroup::AdvisorRisk => vec![self.advisor_risk.unwrap_or(f64::NAN)],
            FeatureGroup::Regime => vec![
                ln(self.regime.market_volatility_pct),
                self.regime.trend_pct.unwrap_or(f64::NAN),
                self.regime.fear_greed.unwrap_or(f64::NAN),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureGroup {
    MarketVolatility,
    AdvisorRisk,
    Regime,
}

const FEATURE_GROUPS: [FeatureGroup; 3] = [
    FeatureGroup::MarketVolatility,
    FeatureGroup::AdvisorRisk,
    FeatureGroup::Regime,
];

fn feature_row(sample: &RiskSample, groups: &[FeatureGroup]) -> Vec<f64> {
    groups
        .iter()
        .flat_map(|group| sample.features(*group))
        .collect()
}

/// A calibrated probability of an adverse move, with the training
/// distribution that turns it into a percentile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiskModel {
    pub groups: Vec<FeatureGroup>,
    pub scale: Standardiser,
    pub logistic: LogisticModel,
    /// Ascending quantiles (0 %, 1 %, ... 100 %) of the training predictions.
    pub reference: Vec<f64>,
}

impl RiskModel {
    fn fit(samples: &[&RiskSample], side: GateSide, groups: &[FeatureGroup]) -> Option<Self> {
        let rows = samples
            .iter()
            .map(|sample| feature_row(sample, groups))
            .collect::<Vec<_>>();
        let labels = samples
            .iter()
            .map(|sample| sample.adverse(side))
            .collect::<Vec<_>>();
        let scale = Standardiser::fit(&rows);
        let scaled = rows.iter().map(|row| scale.apply(row)).collect::<Vec<_>>();
        let logistic = fit_logistic(&scaled, &labels)?;
        let predictions = scaled
            .iter()
            .map(|row| logistic.predict(row))
            .collect::<Vec<_>>();
        let reference = (0..=100)
            .filter_map(|percent| quantile(&predictions, f64::from(percent) / 100.0))
            .collect();
        Some(Self {
            groups: groups.to_vec(),
            scale,
            logistic,
            reference,
        })
    }

    fn probability(&self, sample: &RiskSample) -> f64 {
        self.logistic
            .predict(&self.scale.apply(&feature_row(sample, &self.groups)))
    }

    /// Share of the training predictions below `probability`.
    fn percentile(&self, probability: f64) -> f64 {
        let below = self
            .reference
            .partition_point(|reference| *reference < probability);
        below as f64 / self.reference.len().max(1) as f64
    }
}

/// Out-of-sample evidence for the model in use.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationReport {
    pub samples: usize,
    pub out_of_sample: usize,
    pub adverse_rate: Option<f64>,
    pub base_rate_brier: Option<f64>,
    pub model_brier: Option<f64>,
    pub model_auc: Option<f64>,
    /// AUC of the raw advisor score, for comparison.
    pub advisor_risk_auc: Option<f64>,
    /// Each group tried, in order, with the change in Brier score.
    pub steps: Vec<CalibrationStep>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationStep {
    pub group: FeatureGroup,
    pub brier_change: f64,
    pub interval_95: [f64; 2],
    pub accepted: bool,
}

/// One review of the threshold.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThresholdReview {
    pub at: f64,
    /// `gate_intents` (the gate's own decisions) or `all_markets`.
    pub population: String,
    pub outcomes: usize,
    /// Outcomes each group needs to detect the minimum net edge.
    pub required_per_group: Option<usize>,
    /// Threshold that did best on the earlier outcomes.
    pub candidate: Option<f64>,
    /// Later outcomes: mean net return passed minus blocked.
    pub lift_bps: Option<f64>,
    pub lift_interval_95: Option<[f64; 2]>,
    pub passed: usize,
    pub blocked: usize,
    pub from: f64,
    pub to: f64,
    pub reason: String,
}

/// The gate for one side.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SideGate {
    pub threshold: f64,
    pub model: Option<RiskModel>,
    pub fitted_at: Option<f64>,
    pub calibration: CalibrationReport,
    pub review: ThresholdReview,
    /// Reviews that changed the threshold, oldest first.
    pub changes: VecDeque<ThresholdReview>,
}

impl Default for SideGate {
    fn default() -> Self {
        Self {
            threshold: BOOTSTRAP_GATE,
            model: None,
            fitted_at: None,
            calibration: CalibrationReport::default(),
            review: ThresholdReview::default(),
            changes: VecDeque::new(),
        }
    }
}

/// Persisted gate state (`TradingState::risk_gate`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RiskGateState {
    pub pending: VecDeque<RiskSample>,
    pub resolved: VecDeque<RiskSample>,
    pub expired: u64,
    pub buy: SideGate,
    pub sell: SideGate,
}

/// The gate's answer for one decision.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GateVerdict {
    pub blocked: bool,
    /// What was compared with `threshold`.
    pub score: f64,
    pub threshold: f64,
    /// `calibrated_percentile` or `bootstrap_advisor_risk`.
    pub method: &'static str,
    /// Calibrated probability of an adverse move.
    pub probability: Option<f64>,
}

impl GateVerdict {
    /// The bootstrap rule: the advisors' average risk against 0.72.
    pub fn bootstrap(advisor_risk: f64) -> Self {
        Self {
            blocked: advisor_risk >= BOOTSTRAP_GATE,
            score: advisor_risk,
            threshold: BOOTSTRAP_GATE,
            method: "bootstrap_advisor_risk",
            probability: None,
        }
    }

    pub fn reason(&self) -> Option<String> {
        if !self.blocked {
            return None;
        }
        Some(match self.probability {
            Some(probability) => format!(
                "Calibrated risk too high (percentile {:.2} >= {:.2}; {:.0}% chance of an adverse move)",
                self.score,
                self.threshold,
                probability * 100.0
            ),
            None => format!(
                "Consensus risk too high ({:.2} >= {:.2})",
                self.score, self.threshold
            ),
        })
    }
}

impl RiskGateState {
    fn side(&self, side: GateSide) -> &SideGate {
        match side {
            GateSide::Buy => &self.buy,
            GateSide::Sell => &self.sell,
        }
    }

    /// Judge one decision. `sample` carries what is known now.
    pub fn verdict(
        &self,
        side: GateSide,
        sample: &RiskSample,
        config: &RiskGateConfig,
    ) -> GateVerdict {
        let gate = self.side(side);
        let known = |groups: &[FeatureGroup]| {
            groups.iter().all(|group| {
                sample
                    .features(*group)
                    .iter()
                    .any(|value| value.is_finite())
            })
        };
        match gate.model.as_ref().filter(|model| known(&model.groups)) {
            Some(model) if config.enabled => {
                let probability = model.probability(sample);
                let score = model.percentile(probability);
                GateVerdict {
                    blocked: score >= gate.threshold,
                    score,
                    threshold: gate.threshold,
                    method: "calibrated_percentile",
                    probability: Some(probability),
                }
            }
            // No advisor score means nothing vouches for the decision.
            _ => GateVerdict::bootstrap(sample.advisor_risk.unwrap_or(1.0)),
        }
    }

    /// Start following a market. One sample per market at a time, so the
    /// outcomes of a market never overlap.
    pub fn record(&mut self, sample: RiskSample, config: &RiskGateConfig) -> bool {
        let valid = sample.entry_price.is_finite()
            && sample.entry_price > 0.0
            && sample.due_at > sample.at
            && !sample.symbol.is_empty();
        let same_market = |other: &RiskSample| {
            other.exchange.eq_ignore_ascii_case(&sample.exchange)
                && other.symbol.eq_ignore_ascii_case(&sample.symbol)
        };
        if !config.enabled
            || !valid
            || self.pending.iter().any(same_market)
            || self
                .resolved
                .iter()
                .rev()
                .any(|other| same_market(other) && other.due_at > sample.at)
        {
            return false;
        }
        while self.pending.len() >= config.ledger_size {
            self.pending.pop_front();
        }
        self.pending.push_back(sample);
        true
    }

    /// Follow pending samples through fresh prices, and resolve those whose
    /// horizon has passed. A sample not observed within `tolerance_seconds`
    /// of its horizon is dropped: a later price would answer another question.
    pub fn observe(
        &mut self,
        snapshots: &[MarketSnapshot],
        now: f64,
        tolerance_seconds: f64,
        config: &RiskGateConfig,
    ) -> usize {
        if self.pending.is_empty() {
            return 0;
        }
        let prices = snapshots
            .iter()
            .filter(|snapshot| snapshot.price.is_finite() && snapshot.price > 0.0)
            .map(|snapshot| {
                (
                    market_feature_key(&snapshot.exchange, &snapshot.symbol),
                    snapshot.price,
                )
            })
            .collect::<HashMap<_, _>>();
        let mut resolved = 0;
        let mut waiting = VecDeque::with_capacity(self.pending.len());
        for mut sample in std::mem::take(&mut self.pending) {
            if now > sample.due_at + tolerance_seconds {
                self.expired = self.expired.saturating_add(1);
                continue;
            }
            let Some(price) = prices
                .get(&market_feature_key(&sample.exchange, &sample.symbol))
                .copied()
                .filter(|_| now > sample.at)
            else {
                waiting.push_back(sample);
                continue;
            };
            sample.low_price = sample.low_price.min(price);
            sample.high_price = sample.high_price.max(price);
            if now < sample.due_at {
                waiting.push_back(sample);
                continue;
            }
            sample.exit_price = Some(price);
            self.resolved.push_back(sample);
            resolved += 1;
        }
        self.pending = waiting;
        while self.resolved.len() > config.ledger_size {
            self.resolved.pop_front();
        }
        resolved
    }

    pub fn status_json(&self, config: &RiskGateConfig) -> Value {
        let side = |gate: &SideGate| {
            json!({
                "method": if config.enabled && gate.model.is_some() {
                    "calibrated_percentile"
                } else {
                    "bootstrap_advisor_risk"
                },
                "threshold": if gate.model.is_some() { gate.threshold } else { BOOTSTRAP_GATE },
                "features": gate.model.as_ref().map(|model| model.groups.clone()),
                "fitted_at": gate.fitted_at,
                "calibration": gate.calibration,
                "last_review": gate.review,
                "changes": gate.changes,
            })
        };
        json!({
            "enabled": config.enabled,
            "bootstrap_threshold": BOOTSTRAP_GATE,
            "pending_samples": self.pending.len(),
            "resolved_samples": self.resolved.len(),
            "expired_samples": self.expired,
            "buy": side(&self.buy),
            "sell": side(&self.sell),
        })
    }
}

/// An outcome the threshold is judged on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredOutcome {
    pub at: f64,
    /// Gate percentile at the decision.
    pub score: f64,
    pub net_bps: f64,
}

/// Outcomes of decisions this gate judged itself, live, paper or shadow.
pub fn gate_intents<'a>(
    markouts: impl IntoIterator<Item = &'a TradeMarkout>,
    side: GateSide,
) -> Vec<ScoredOutcome> {
    markouts
        .into_iter()
        .filter(|markout| GateSide::of(&markout.action) == side)
        .filter_map(|markout| {
            Some(ScoredOutcome {
                at: markout.executed_at,
                score: markout.gate_percentile?,
                net_bps: markout.net_directional_return_bps?,
            })
        })
        .collect()
}

fn hour(at: f64) -> i64 {
    (at / CLUSTER_SECONDS).floor() as i64
}

/// Refit one side: calibrate, then review the threshold.
pub fn refit(
    current: &SideGate,
    resolved: &[RiskSample],
    intents: &[ScoredOutcome],
    side: GateSide,
    now: f64,
) -> SideGate {
    let mut samples = resolved
        .iter()
        .filter(|sample| sample.exit_price.is_some())
        .collect::<Vec<_>>();
    samples.sort_by(|left, right| left.at.total_cmp(&right.at));
    let (model, calibration, market_outcomes) = calibrate(&samples, side);
    let mut next = SideGate {
        threshold: current.threshold,
        model,
        fitted_at: Some(now),
        calibration,
        review: ThresholdReview::default(),
        changes: current.changes.clone(),
    };
    let min_edge_bps = samples.last().map_or(0.0, |sample| sample.min_edge_bps);
    next.review = if next.model.is_none() {
        // Percentiles of a rejected model mean nothing.
        ThresholdReview {
            at: now,
            from: current.threshold,
            to: BOOTSTRAP_GATE,
            reason: "no calibrated model; the bootstrap rule applies".into(),
            ..ThresholdReview::default()
        }
    } else {
        let own = review_threshold(
            current.threshold,
            intents,
            min_edge_bps,
            now,
            "gate_intents",
        );
        if own
            .required_per_group
            .is_some_and(|required| own.passed.min(own.blocked) >= required)
        {
            own
        } else {
            review_threshold(
                current.threshold,
                &market_outcomes,
                min_edge_bps,
                now,
                "all_markets",
            )
        }
    };
    next.threshold = next.review.to;
    if next.review.to != next.review.from {
        next.changes.push_back(next.review.clone());
        while next.changes.len() > CHANGES_KEPT {
            next.changes.pop_front();
        }
    }
    next
}

/// Walk-forward calibration. Returns the final model fitted on every sample,
/// its evidence, and the out-of-sample percentiles with their outcomes.
fn calibrate(
    samples: &[&RiskSample],
    side: GateSide,
) -> (Option<RiskModel>, CalibrationReport, Vec<ScoredOutcome>) {
    let labels = samples
        .iter()
        .map(|sample| sample.adverse(side))
        .collect::<Vec<_>>();
    let mut report = CalibrationReport {
        samples: samples.len(),
        ..CalibrationReport::default()
    };
    // Test chunks with, for each, the samples whose outcome was known when
    // the chunk began.
    let chunk = samples.len().div_ceil(FOLDS);
    let folds = (1..FOLDS)
        .map(|fold| (fold * chunk, ((fold + 1) * chunk).min(samples.len())))
        .filter(|(start, end)| start < end)
        .map(|(start, end)| {
            let begins = samples[start].at;
            let train = samples[..start]
                .iter()
                .filter(|sample| sample.due_at <= begins)
                .copied()
                .collect::<Vec<_>>();
            (start, end, train)
        })
        .filter(|(_, _, train)| {
            let adverse = train.iter().filter(|sample| sample.adverse(side)).count();
            adverse > 0 && adverse < train.len()
        })
        .collect::<Vec<_>>();
    let tested = folds
        .iter()
        .flat_map(|(start, end, _)| *start..*end)
        .collect::<Vec<_>>();
    report.out_of_sample = tested.len();
    if tested.is_empty() {
        return (None, report, Vec::new());
    }
    let tested_labels = tested
        .iter()
        .map(|index| labels[*index])
        .collect::<Vec<_>>();
    let clusters = clusters_by_key(tested.iter().map(|index| hour(samples[*index].at)));
    let squared_error = |probabilities: &[f64]| {
        probabilities
            .iter()
            .zip(&tested_labels)
            .map(|(p, label)| (p - f64::from(u8::from(*label))).powi(2))
            .collect::<Vec<_>>()
    };
    let base = folds
        .iter()
        .flat_map(|(start, end, train)| {
            let adverse = train.iter().filter(|sample| sample.adverse(side)).count();
            vec![adverse as f64 / train.len() as f64; end - start]
        })
        .collect::<Vec<_>>();
    report.adverse_rate = Some(
        tested_labels.iter().filter(|label| **label).count() as f64 / tested_labels.len() as f64,
    );
    report.base_rate_brier = brier(&base, &tested_labels);
    report.advisor_risk_auc = {
        let known = tested
            .iter()
            .filter_map(|index| Some((samples[*index].advisor_risk?, labels[*index])))
            .collect::<Vec<_>>();
        auc(
            &known.iter().map(|(risk, _)| *risk).collect::<Vec<_>>(),
            &known.iter().map(|(_, label)| *label).collect::<Vec<_>>(),
        )
    };

    let mut groups = Vec::new();
    let mut accepted = base;
    let mut percentiles = Vec::new();
    for group in FEATURE_GROUPS {
        let mut trial = groups.clone();
        trial.push(group);
        let models = folds
            .iter()
            .map(|(_, _, train)| RiskModel::fit(train, side, &trial))
            .collect::<Option<Vec<_>>>();
        let Some(models) = models else {
            continue;
        };
        let mut probabilities = Vec::with_capacity(tested.len());
        let mut scores = Vec::with_capacity(tested.len());
        for ((start, end, _), model) in folds.iter().zip(&models) {
            for sample in &samples[*start..*end] {
                let probability = model.probability(sample);
                probabilities.push(probability);
                scores.push(model.percentile(probability));
            }
        }
        let change = squared_error(&probabilities)
            .iter()
            .zip(squared_error(&accepted))
            .map(|(new, old)| new - old)
            .collect::<Vec<_>>();
        let mean = |indices: &[usize]| {
            (!indices.is_empty())
                .then(|| indices.iter().map(|i| change[*i]).sum::<f64>() / indices.len() as f64)
        };
        let all = (0..change.len()).collect::<Vec<_>>();
        let draws = cluster_bootstrap(&clusters, RESAMPLES, 17, |drawn| mean(drawn));
        let Some((brier_change, (low, high))) = mean(&all).zip(central_interval(&draws, 0.95))
        else {
            continue;
        };
        let better = high < -ROUNDING;
        report.steps.push(CalibrationStep {
            group,
            brier_change,
            interval_95: [low, high],
            accepted: better,
        });
        if better {
            groups = trial;
            accepted = probabilities;
            percentiles = scores;
        }
    }
    if groups.is_empty() {
        return (None, report, Vec::new());
    }
    report.model_brier = brier(&accepted, &tested_labels);
    report.model_auc = auc(&accepted, &tested_labels);
    let outcomes = tested
        .iter()
        .zip(&percentiles)
        .filter_map(|(index, score)| {
            Some(ScoredOutcome {
                at: samples[*index].at,
                score: *score,
                net_bps: samples[*index].net_bps(side)?,
            })
        })
        .collect();
    (RiskModel::fit(samples, side, &groups), report, outcomes)
}

/// Mean net return passed minus mean net return blocked at `threshold`.
fn lift(outcomes: &[ScoredOutcome], indices: &[usize], threshold: f64) -> Option<f64> {
    let mut sums = [0.0; 2];
    let mut counts = [0usize; 2];
    for index in indices {
        let outcome = outcomes[*index];
        let group = usize::from(outcome.score >= threshold);
        sums[group] += outcome.net_bps;
        counts[group] += 1;
    }
    (counts[0] > 0 && counts[1] > 0)
        .then(|| sums[0] / counts[0] as f64 - sums[1] / counts[1] as f64)
}

/// The grid threshold that separates `indices` best, weighing the lift by the
/// size of both groups (the usual two-sample statistic, up to a constant).
fn best_threshold(outcomes: &[ScoredOutcome], indices: &[usize]) -> Option<f64> {
    let steps = (1.0 / GRID_STEP).round() as usize;
    (1..steps)
        .map(|step| step as f64 * GRID_STEP)
        .filter_map(|threshold| {
            let passed = indices
                .iter()
                .filter(|index| outcomes[**index].score < threshold)
                .count() as f64;
            let blocked = indices.len() as f64 - passed;
            let lift = lift(outcomes, indices, threshold)?;
            Some((
                threshold,
                lift * (passed * blocked / (passed + blocked)).sqrt(),
            ))
        })
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map(|(threshold, _)| threshold)
}

fn review_threshold(
    current: f64,
    outcomes: &[ScoredOutcome],
    min_edge_bps: f64,
    now: f64,
    population: &str,
) -> ThresholdReview {
    let mut outcomes = outcomes.to_vec();
    outcomes.sort_by(|left, right| left.at.total_cmp(&right.at));
    let mut review = ThresholdReview {
        at: now,
        population: population.into(),
        outcomes: outcomes.len(),
        from: current,
        to: current,
        reason: "too few outcomes".into(),
        ..ThresholdReview::default()
    };
    // Whole hours stay on one side of the split.
    let Some(middle) = outcomes
        .get(outcomes.len() / 2)
        .map(|outcome| hour(outcome.at))
    else {
        return review;
    };
    let split = outcomes.partition_point(|outcome| hour(outcome.at) < middle);
    let earlier = (0..split).collect::<Vec<_>>();
    let later = (split..outcomes.len()).collect::<Vec<_>>();
    let clusters_of = |indices: &[usize]| {
        clusters_by_key(indices.iter().map(|index| hour(outcomes[*index].at)))
            .into_iter()
            .map(|cluster| cluster.into_iter().map(|i| indices[i]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let later_clusters = clusters_of(&later);
    let test = |threshold: f64| {
        let draws = cluster_bootstrap(&later_clusters, RESAMPLES, 19, |drawn| {
            lift(&outcomes, drawn, threshold)
        });
        lift(&outcomes, &later, threshold).zip(central_interval(&draws, 0.95))
    };
    let net = outcomes.iter().map(|o| o.net_bps).collect::<Vec<_>>();
    review.required_per_group = mean_and_sd(&net)
        .and_then(|(_, sd)| required_sample_size(sd, min_edge_bps, ALPHA, POWER))
        // The difference of two means has twice the variance of one.
        .map(|n| 2 * n);
    let counts = |threshold: f64| {
        let passed = later
            .iter()
            .filter(|index| outcomes[**index].score < threshold)
            .count();
        (passed, later.len() - passed)
    };
    // A moved threshold that later outcomes reject goes back to the start.
    if current != BOOTSTRAP_GATE
        && let Some((value, (low, high))) = test(current)
        && high < 0.0
    {
        (review.passed, review.blocked) = counts(current);
        review.lift_bps = Some(value);
        review.lift_interval_95 = Some([low, high]);
        review.to = BOOTSTRAP_GATE;
        review.reason = "later outcomes reject the fitted threshold; back to the bootstrap".into();
        return review;
    }
    let Some(candidate) = best_threshold(&outcomes, &earlier) else {
        return review;
    };
    let (passed, blocked) = counts(candidate);
    let has_power = review
        .required_per_group
        .is_some_and(|required| passed.min(blocked) >= required);
    review.candidate = Some(candidate);
    (review.passed, review.blocked) = (passed, blocked);
    let Some((value, (low, high))) = test(candidate) else {
        return review;
    };
    review.lift_bps = Some(value);
    review.lift_interval_95 = Some([low, high]);
    if !has_power {
        return review;
    }
    if low <= 0.0 {
        review.reason = "the candidate does not separate the later outcomes".into();
        return review;
    }
    // Move no further than the choice itself is uncertain.
    let choices = cluster_bootstrap(&clusters_of(&earlier), THRESHOLD_RESAMPLES, 23, |drawn| {
        best_threshold(&outcomes, drawn)
    });
    let step = central_interval(&choices, 0.68)
        .map_or(GRID_STEP, |(low, high)| ((high - low) / 2.0).max(GRID_STEP));
    let to = current + (candidate - current).clamp(-step, step);
    review.reason = if (to - current).abs() < GRID_STEP / 2.0 {
        "the candidate agrees with the threshold in use".into()
    } else {
        review.to = to;
        "the candidate also separates the later outcomes".into()
    };
    review
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::stats::Resampler;

    const COST: f64 = 50.0;
    const EDGE: f64 = 20.0;

    fn sample(hour: usize, coin: usize, volatility: f64, risk: f64, move_bps: f64) -> RiskSample {
        let at = 1_798_000_000.0 + hour as f64 * 3_600.0;
        let price = 1.0 + move_bps / 10_000.0;
        RiskSample {
            exchange: "binance".into(),
            symbol: format!("C{coin}/USDT"),
            at,
            due_at: at + 3_500.0,
            entry_price: 1.0,
            low_price: price.min(1.0),
            high_price: price.max(1.0),
            advisor_risk: Some(risk),
            volatility_day_pct: Some(volatility),
            cost_bps: COST,
            min_edge_bps: EDGE,
            exit_price: Some(price),
            ..RiskSample::default()
        }
    }

    /// Markets whose own volatility drives falls; the advisor score is noise.
    fn market(hours: usize, seed: u64, volatile_move_bps: f64) -> Vec<RiskSample> {
        let mut rng = Resampler::new(seed);
        let mut samples = Vec::new();
        for hour in 0..hours {
            for coin in 0..8 {
                let volatile = coin % 2 == 0;
                let noise = rng.index(200) as f64 - 100.0;
                let falls = volatile && rng.index(100) < 70;
                samples.push(sample(
                    hour,
                    coin,
                    if volatile { 2.0 } else { 0.4 },
                    rng.index(100) as f64 / 100.0,
                    if falls { volatile_move_bps } else { 0.0 } + noise,
                ));
            }
        }
        samples
    }

    #[test]
    fn without_outcomes_the_gate_is_the_bootstrap_rule() {
        let state = RiskGateState::default();
        let config = RiskGateConfig::default();
        let now = |risk: f64| sample(0, 0, 1.0, risk, 0.0);
        let open = state.verdict(GateSide::Buy, &now(0.71), &config);
        assert!(!open.blocked);
        assert_eq!(open.method, "bootstrap_advisor_risk");
        let blocked = state.verdict(GateSide::Buy, &now(0.72), &config);
        assert_eq!(
            blocked.reason().as_deref(),
            Some("Consensus risk too high (0.72 >= 0.72)")
        );
        let unknown = RiskSample {
            advisor_risk: None,
            ..now(0.0)
        };
        assert!(state.verdict(GateSide::Buy, &unknown, &config).blocked);
    }

    #[test]
    fn the_model_uses_what_predicts_and_ignores_the_advisor_score_when_it_does_not() {
        let samples = market(120, 3, -200.0);
        let gate = refit(&SideGate::default(), &samples, &[], GateSide::Buy, 1.0);
        let model = gate.model.as_ref().expect("volatility predicts falls");
        assert_eq!(model.groups, [FeatureGroup::MarketVolatility]);
        assert!(gate.calibration.model_brier < gate.calibration.base_rate_brier);
        assert!(gate.calibration.model_auc.unwrap() > 0.7);
        let refused = gate
            .calibration
            .steps
            .iter()
            .find(|step| step.group == FeatureGroup::AdvisorRisk)
            .unwrap();
        assert!(!refused.accepted, "{refused:?}");

        // The volatile coin is stopped with a calm advisor score, the quiet
        // coin passes with an alarmed one.
        let state = RiskGateState {
            buy: gate,
            ..RiskGateState::default()
        };
        let config = RiskGateConfig::default();
        let volatile = state.verdict(GateSide::Buy, &sample(0, 0, 3.0, 0.1, 0.0), &config);
        assert!(volatile.blocked, "{volatile:?}");
        assert!(volatile.reason().unwrap().starts_with("Calibrated risk"));
        let quiet = state.verdict(GateSide::Buy, &sample(0, 0, 0.3, 0.9, 0.0), &config);
        assert!(!quiet.blocked, "{quiet:?}");
        // Without the volatility the model needs, the bootstrap rule decides.
        let blind = RiskSample {
            volatility_day_pct: None,
            ..sample(0, 0, 1.0, 0.9, 0.0)
        };
        let verdict = state.verdict(GateSide::Buy, &blind, &config);
        assert_eq!(verdict.method, "bootstrap_advisor_risk");
        let off = RiskGateConfig {
            enabled: false,
            ..config
        };
        let verdict = state.verdict(GateSide::Buy, &sample(0, 0, 3.0, 0.1, 0.0), &off);
        assert_eq!(verdict.method, "bootstrap_advisor_risk");
    }

    #[test]
    fn noise_leaves_the_bootstrap_rule_in_place() {
        let samples = market(120, 5, 0.0);
        let moved = SideGate {
            threshold: 0.4,
            ..SideGate::default()
        };
        for side in [GateSide::Buy, GateSide::Sell] {
            let gate = refit(&moved, &samples, &[], side, 1.0);
            assert!(gate.model.is_none());
            assert_eq!(gate.threshold, BOOTSTRAP_GATE);
            assert_eq!(gate.changes.len(), 1, "the return is on record");
        }
    }

    fn scored(hours: usize, net_bps: impl Fn(usize, f64) -> f64) -> Vec<ScoredOutcome> {
        (0..hours)
            .flat_map(|hour| (0..20).map(move |i| (hour, i as f64 / 20.0 + 0.001)))
            .map(|(hour, score)| ScoredOutcome {
                at: 1_798_000_000.0 + hour as f64 * 3_600.0,
                score,
                net_bps: net_bps(hour, score) + if hour % 2 == 0 { 20.0 } else { -20.0 },
            })
            .collect()
    }

    #[test]
    fn the_threshold_moves_toward_a_split_that_holds_up_later_in_bounded_steps() {
        let outcomes = scored(200, |_, score| if score < 0.4 { 60.0 } else { -60.0 });
        let review = review_threshold(BOOTSTRAP_GATE, &outcomes, EDGE, 9.0, "all_markets");
        assert!((review.candidate.unwrap() - 0.4).abs() < 1e-9, "{review:?}");
        assert!(review.lift_interval_95.unwrap()[0] > 0.0);
        // A clear choice has a narrow interval, so it moves one grid step.
        assert!(
            (review.to - (BOOTSTRAP_GATE - GRID_STEP)).abs() < 1e-9,
            "{review:?}"
        );
    }

    #[test]
    fn the_threshold_stays_without_power_or_when_the_split_does_not_last() {
        let few = scored(4, |_, score| if score < 0.4 { 60.0 } else { -60.0 });
        let review = review_threshold(BOOTSTRAP_GATE, &few, EDGE, 9.0, "all_markets");
        assert_eq!(review.to, BOOTSTRAP_GATE);
        assert_eq!(review.reason, "too few outcomes");

        let reverses = scored(200, |hour, score| {
            if (score < 0.4) == (hour < 100) {
                60.0
            } else {
                -60.0
            }
        });
        let review = review_threshold(BOOTSTRAP_GATE, &reverses, EDGE, 9.0, "all_markets");
        assert_eq!(review.to, BOOTSTRAP_GATE, "{review:?}");
        // The same evidence sends a threshold already at 0.4 back.
        let review = review_threshold(0.4, &reverses, EDGE, 9.0, "all_markets");
        assert_eq!(review.to, BOOTSTRAP_GATE);
        assert!(review.reason.contains("back to the bootstrap"));
    }

    #[test]
    fn samples_follow_the_price_and_never_overlap() {
        let config = RiskGateConfig::default();
        let mut state = RiskGateState::default();
        let start = RiskSample {
            exit_price: None,
            ..sample(0, 1, 1.0, 0.5, 0.0)
        };
        let at = start.at;
        assert!(state.record(start.clone(), &config));
        assert!(!state.record(start.clone(), &config), "already pending");
        let price = |price: f64| {
            vec![MarketSnapshot {
                exchange: "Binance".into(),
                symbol: "c1/usdt".into(),
                price,
                ..MarketSnapshot::default()
            }]
        };
        assert_eq!(state.observe(&price(0.98), at + 60.0, 900.0, &config), 0);
        assert_eq!(state.observe(&price(1.02), at + 120.0, 900.0, &config), 0);
        assert_eq!(state.observe(&price(1.01), at + 3_500.0, 900.0, &config), 1);
        let done = &state.resolved[0];
        assert_eq!((done.low_price, done.high_price), (0.98, 1.02));
        assert!(done.adverse(GateSide::Buy) && done.adverse(GateSide::Sell));
        assert!((done.net_bps(GateSide::Buy).unwrap() - (100.0 - COST)).abs() < 1e-6);
        assert!((done.net_bps(GateSide::Sell).unwrap() + 100.0 + COST).abs() < 1e-6);

        // Not seen near its horizon: dropped, not resolved with a late price.
        let later = RiskSample {
            at: at + 4_000.0,
            due_at: at + 7_500.0,
            ..start
        };
        assert!(state.record(later, &config));
        assert_eq!(state.observe(&price(1.0), at + 20_000.0, 900.0, &config), 0);
        assert_eq!((state.expired, state.pending.len()), (1, 0));
    }

    #[tokio::test]
    async fn a_restart_in_the_middle_of_calibration_changes_nothing() {
        use crate::trading::state::SharedTradingState;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.json");
        let config = RiskGateConfig::default();
        let samples = market(240, 5, -300.0);
        let state = SharedTradingState::new(100, 50);
        {
            let mut current = state.0.lock().await;
            let now = samples.last().unwrap().due_at;
            let gate = &mut current.risk_gate;
            gate.resolved = samples.iter().cloned().collect();
            gate.buy = refit(&gate.buy, &samples, &[], GateSide::Buy, now);
            assert!(gate.buy.model.is_some(), "the gate is calibrated");
            let mut open = sample(241, 0, 2.0, 0.1, 0.0);
            open.exit_price = None;
            assert!(gate.record(open, &config));
            for (minute, price) in (0..80).map(|minute| (minute, 1.0 + f64::from(minute % 7))) {
                let at = 1_000.0 + f64::from(minute) * 60.0;
                let snapshot = MarketSnapshot {
                    exchange: "binance".into(),
                    symbol: "C0/USDT".into(),
                    price,
                    fetched_at: at,
                    ..MarketSnapshot::default()
                };
                current.observations.observe_payload(&snapshot, at);
            }
            current.reversal.expired = 4;
            current.reversal.open.push(Default::default());
        }
        state.persist_checked(&path).await.unwrap();
        let restarted = SharedTradingState::new(100, 50);
        restarted.restore(&path).await;

        let (before, after) = (state.0.lock().await, restarted.0.lock().await);
        assert_eq!(after.risk_gate.resolved, before.risk_gate.resolved);
        assert_eq!(after.risk_gate.pending, before.risk_gate.pending);
        assert_eq!(after.risk_gate.buy, before.risk_gate.buy);
        for volatility in [0.4, 2.0] {
            let probe = sample(242, 1, volatility, 0.1, 0.0);
            let verdict = after.risk_gate.verdict(GateSide::Buy, &probe, &config);
            assert_eq!(verdict.method, "calibrated_percentile");
            assert_eq!(
                verdict,
                before.risk_gate.verdict(GateSide::Buy, &probe, &config)
            );
        }
        let limit = after.observations.limit_for("binance", "C0/USDT");
        assert_eq!(limit, before.observations.limit_for("binance", "C0/USDT"));
        assert_eq!(limit.source, crate::trading::observation::LimitSource::Pair);
        assert_eq!(after.reversal.expired, 4);
        assert_eq!(after.reversal.open, before.reversal.open);
    }
}
