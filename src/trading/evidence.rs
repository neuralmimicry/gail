//! Evidence the trading bridge collects about itself, and the periodic refit
//! of the advisor risk gate.
//!
//! # Gated shadows
//!
//! A decision the advisor gate stops used to leave no trace, so nobody could
//! say whether the gate helped, and a build whose signals were all stopped
//! never qualified. Such a decision now runs every read-only execution check
//! as a *gated shadow*: it is recorded on paper with its gate reason and
//! marked at its horizon, and it never becomes an order. Shadow and paper
//! markouts have a ledger of their own, because the averages of
//! `TradingState::outcome_ledger` size live orders.
//!
//! # Execution monitor
//!
//! Gated shadows count towards paper qualification. That is sound only while
//! they travel the same path as the signals no gate stops. The monitor tests
//! that and recommends `trading.paper_qualification_require_ungated_intent`
//! when the data give a reason; it never changes the setting itself.

use std::{collections::VecDeque, path::PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::warn;

use super::{
    config::TradingConfig,
    decision::{TradeDecision, signal_to_action},
    names_coin, now_ts,
    outcomes::{OutcomeLedger, TradeMarkout},
    quant::QuantResolvedEvaluation,
    regime_tags::{RegimeTags, ToolOutcome, results_by_regime},
    reversal::ReversalState,
    risk_gate::{GateSide, GateVerdict, RiskGateState, SideGate, gate_intents, refit},
    state::{SharedTradingState, TradeAction},
    stats::{
        TwoSampleTest, central_interval, classifier_two_sample_test, cluster_bootstrap,
        clusters_by_key, mean_and_sd, required_sample_size, standard_normal_quantile,
    },
    trade_action_side,
};

/// Intent sources, as counted by paper qualification and stored on markouts.
pub const SOURCE_SIGNAL: &str = "signal";
pub const SOURCE_OVERLAY: &str = "regime_overlay";
pub const SOURCE_OVERRIDE: &str = "override";
pub const SOURCE_GATED_SHADOW: &str = "gated_shadow";

/// Conventional error rates (5 % over the monitor's tests, 80 % power).
const ALPHA: f64 = 0.05;
const POWER: f64 = 0.8;
/// Tests that can produce a recommendation: the path and the live failures.
const TESTS: f64 = 2.0;
/// The smallest p-value a permutation test can give is 1 / (this + 1), so it
/// must be well above `TESTS / ALPHA`.
const PERMUTATIONS: usize = 199;
const RESAMPLES: usize = 1_000;
/// Intents in the same four hours are one observation of the market.
const CLUSTER_SECONDS: f64 = 4.0 * 3_600.0;
const ATTEMPTS_KEPT: usize = 500;
const ADVISED_TRADES_KEPT: usize = 500;

/// What the advisor gate said about a decision on its way to execution.
#[derive(Clone, Debug, Default)]
pub struct GateRecord {
    /// Set when the gate stopped the decision, which is then a gated shadow:
    /// every read-only check and a paper record, never an order.
    pub blocked: Option<String>,
    /// The percentile a calibrated gate compared.
    pub percentile: Option<f64>,
}

impl GateRecord {
    pub fn new(verdict: &GateVerdict, blocked: Option<String>) -> Self {
        Self {
            blocked,
            percentile: verdict.probability.map(|_| verdict.score),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptResult {
    Placed,
    BelowVenueMinimum,
    PairInactive,
    /// Failed or refused, or its acknowledgement was lost.
    Uncertain,
}

/// A live order that passed every check paper mode makes, and how it ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveAttempt {
    pub at: f64,
    pub source: String,
    pub result: AttemptResult,
}

/// What one advisory round said about a trade.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoundRecord {
    pub at: f64,
    pub exchange: String,
    pub symbol: String,
    pub action: TradeAction,
    pub ai_signal: f64,
    pub ai_confidence: f64,
    /// The signal the decision was made on.
    pub signal: f64,
    pub net_edge_bps: f64,
    pub price: Option<f64>,
    /// Whose advice a trade rests on; empty for a hold.
    pub providers: Vec<String>,
}

impl RoundRecord {
    pub fn of(decision: &TradeDecision) -> Self {
        Self {
            at: decision.created_at,
            exchange: decision.exchange.clone(),
            symbol: decision.symbol.clone(),
            action: decision.action.clone(),
            ai_signal: decision.ai_signal,
            ai_confidence: decision.ai_confidence,
            signal: decision.blended_signal,
            net_edge_bps: decision.economics.expected_net_edge_bps,
            price: decision.reference_price,
            providers: decision.provider_keys.clone(),
        }
    }

    /// Whether `other` means the same coin and the same side.
    pub(super) fn wants_same_trade(&self, other: &Self) -> bool {
        let side = trade_action_side(&self.action);
        side.is_some()
            && side == trade_action_side(&other.action)
            && names_coin(&other.symbol, &self.symbol)
    }

    /// Whether the advisors said the same about the same coin in both rounds.
    /// Unlike the decision, their own signal does not depend on a cooldown or
    /// on open positions. Advice too weak for a side still leans to one, and
    /// that is not the same as no advice.
    pub(super) fn same_advice(&self, other: &Self) -> bool {
        let side = |round: &Self| trade_action_side(&signal_to_action(round.ai_signal));
        let leaning = |round: &Self| round.ai_signal.partial_cmp(&0.0);
        names_coin(&other.symbol, &self.symbol)
            && side(self) == side(other)
            && leaning(self) == leaning(other)
    }
}

/// A trade the advisors named, with what both of their rounds said. The first
/// one saw the news; the second one, before any order, did not.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdvisedTrade {
    /// Which first round named it: an evaluation or a review.
    pub origin: String,
    /// What the trend rule said about the coin: `on`, `off` or `unknown`.
    pub coin_trend: String,
    /// Why the advisor gate stopped the first round, if it did.
    pub gate_reason: Option<String>,
    pub first_round: RoundRecord,
    /// `None` if the advisors were not asked a second time, or not all of them
    /// answered.
    pub second_round: Option<RoundRecord>,
    /// How the second round ended (`second_round::End`), once it has.
    pub result: Option<String>,
    /// Why there was no order, or what came of it.
    pub outcome: Option<String>,
}

/// Persisted evidence (`TradingState::evidence`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvidenceState {
    /// The market regime as last measured.
    pub regime_tags: RegimeTags,
    /// Markouts of paper signals and gated shadows.
    pub shadow_outcomes: OutcomeLedger,
    pub live_attempts: VecDeque<LiveAttempt>,
    /// The latest trades the advisors named, oldest first.
    pub advised_trades: VecDeque<AdvisedTrade>,
    pub last_refresh_at: Option<f64>,
    /// Report of the last refresh.
    pub report: Value,
}

impl EvidenceState {
    pub fn record_attempt(&mut self, source: &str, result: AttemptResult, at: f64) {
        while self.live_attempts.len() >= ATTEMPTS_KEPT {
            self.live_attempts.pop_front();
        }
        self.live_attempts.push_back(LiveAttempt {
            at,
            source: source.to_string(),
            result,
        });
    }

    pub fn record_advised_trade(&mut self, trade: AdvisedTrade) {
        while self.advised_trades.len() >= ADVISED_TRADES_KEPT {
            self.advised_trades.pop_front();
        }
        self.advised_trades.push_back(trade);
    }

    /// Add what the second round said to the record of the first one.
    pub fn end_second_round(
        &mut self,
        first: &RoundRecord,
        second: Option<&RoundRecord>,
        result: &str,
        outcome: Option<&str>,
    ) {
        let open = self
            .advised_trades
            .iter_mut()
            .rev()
            .find(|trade| trade.result.is_none() && trade.first_round == *first);
        if let Some(trade) = open {
            trade.second_round = second.cloned();
            trade.result = Some(result.to_string());
            trade.outcome = outcome.map(str::to_string);
        }
    }

    /// What the execution did with a trade the second round supported.
    pub fn note_outcome(&mut self, first: &RoundRecord, outcome: &str) {
        let mut trades = self.advised_trades.iter_mut().rev();
        if let Some(trade) = trades.find(|trade| trade.first_round == *first) {
            trade.outcome = Some(outcome.to_string());
        }
    }

    /// How often the advisors say the same without the news.
    fn second_rounds_json(&self) -> Value {
        let rounds = self.advised_trades.iter().filter_map(|trade| {
            let second = trade.second_round.as_ref()?;
            Some(trade.first_round.same_advice(second))
        });
        let (same, other): (Vec<_>, Vec<_>) = rounds.partition(|same| *same);
        json!({
            "trades_named": self.advised_trades.len(),
            "same_advice_without_news": same.len(),
            "other_advice_without_news": other.len(),
            "note": "Only trades the advisors named are asked about twice. Prices and a model's own variation also differ between two rounds, so the other advice is an upper limit for the effect of the news, not the effect itself.",
        })
    }

    pub fn status_json(&self) -> Value {
        json!({
            "regime": self.regime_tags,
            "shadow_outcomes": self.shadow_outcomes.observations.len(),
            "second_rounds": self.second_rounds_json(),
            "refreshed_at": self.last_refresh_at,
            "report": self.report,
        })
    }
}

/// Everything a refresh reads, copied so it runs off the state lock.
struct RefreshInput {
    gate: RiskGateState,
    live: Vec<TradeMarkout>,
    shadow: Vec<TradeMarkout>,
    attempts: Vec<LiveAttempt>,
    quant: Vec<QuantResolvedEvaluation>,
    reversal: ReversalState,
    refit_gate: bool,
    min_edge_bps: f64,
    now: f64,
}

struct RefreshOutput {
    buy: SideGate,
    sell: SideGate,
    report: Value,
}

/// Refit the gate and rebuild the report when the refit interval has passed.
pub(super) async fn refresh_if_due(
    config: &TradingConfig,
    state: &SharedTradingState,
    data_path: &PathBuf,
) {
    let now = now_ts();
    let input = {
        let mut current = state.0.lock().await;
        let interval = config.risk_gate.refit_interval_seconds as f64;
        if current
            .evidence
            .last_refresh_at
            .is_some_and(|last| (0.0..interval).contains(&(now - last)))
        {
            return;
        }
        current.evidence.last_refresh_at = Some(now);
        RefreshInput {
            gate: current.risk_gate.clone(),
            live: current
                .outcome_ledger
                .observations
                .iter()
                .cloned()
                .collect(),
            shadow: current
                .evidence
                .shadow_outcomes
                .observations
                .iter()
                .cloned()
                .collect(),
            attempts: current.evidence.live_attempts.iter().cloned().collect(),
            quant: current.quant_migration.resolved.iter().cloned().collect(),
            reversal: current.reversal.clone(),
            refit_gate: config.risk_gate.enabled,
            min_edge_bps: config.minimum_net_edge_bps,
            now,
        }
    };
    let output = match tokio::task::spawn_blocking(move || refresh(input)).await {
        Ok(output) => output,
        Err(error) => {
            warn!(%error, "trading: evidence refresh failed; the gate is unchanged");
            return;
        }
    };
    {
        let mut current = state.0.lock().await;
        for (side, before, after) in [
            ("buy", &current.risk_gate.buy, &output.buy),
            ("sell", &current.risk_gate.sell, &output.sell),
        ]
        .map(|(side, before, after)| (side, before.threshold, after.clone()))
        {
            if after.review.from != after.review.to {
                current.log(
                    "warn",
                    "risk_gate",
                    format!(
                        "Advisor risk gate ({side}) moved from {before:.2} to {:.2}: {}",
                        after.threshold, after.review.reason
                    ),
                    json!({ "review": after.review, "calibration": after.calibration }),
                );
            }
        }
        current.risk_gate.buy = output.buy;
        current.risk_gate.sell = output.sell;
        current.evidence.report = output.report.clone();
        current.log(
            "info",
            "evidence",
            "TRADING_EVIDENCE_REFRESHED",
            json!({ "report": output.report }),
        );
    }
    state.persist(data_path).await;
}

fn refresh(input: RefreshInput) -> RefreshOutput {
    let samples = input.gate.resolved.iter().cloned().collect::<Vec<_>>();
    let gate = |current: &SideGate, side| {
        if !input.refit_gate {
            return current.clone();
        }
        let intents = gate_intents(input.live.iter().chain(&input.shadow), side);
        refit(current, &samples, &intents, side, input.now)
    };
    RefreshOutput {
        buy: gate(&input.gate.buy, GateSide::Buy),
        sell: gate(&input.gate.sell, GateSide::Sell),
        report: json!({
            "at": input.now,
            "baseline": "holding costs nothing, so every tool must beat 0 bps",
            "tools": results_by_regime(&tool_outcomes(&input)),
            "execution_monitor": execution_monitor(
                &input.live,
                &input.shadow,
                &input.attempts,
                input.min_edge_bps,
            ),
            "reversal": input.reversal.report(input.min_edge_bps),
        }),
    }
}

/// Resolved results of every tool, net of fees.
fn tool_outcomes(input: &RefreshInput) -> Vec<ToolOutcome> {
    let markouts = |markouts: &[TradeMarkout], prefix: &str| {
        markouts
            .iter()
            .filter_map(|markout| {
                let source = match markout.source.as_str() {
                    "" => SOURCE_SIGNAL,
                    source => source,
                };
                Some(ToolOutcome {
                    tool: format!("{prefix}{source}"),
                    at: markout.executed_at,
                    net_bps: markout.net_directional_return_bps?,
                    regime: markout.regime_tags.clone(),
                })
            })
            .collect::<Vec<_>>()
    };
    let mut outcomes = markouts(&input.live, "live_");
    outcomes.extend(markouts(&input.shadow, "paper_"));
    outcomes.extend(input.reversal.outcomes());
    for evaluation in &input.quant {
        let outcome = |tool: String, net_bps: f64| ToolOutcome {
            tool,
            at: evaluation.created_at,
            net_bps,
            regime: evaluation.regime_tags.clone(),
        };
        outcomes.extend(
            evaluation
                .candidate_outcomes
                .iter()
                .filter(|candidate| candidate.actionable)
                .map(|candidate| {
                    outcome(
                        format!("quant_{}", candidate.parameter_id),
                        candidate.net_return_bps,
                    )
                }),
        );
        if let Some(net_bps) = evaluation
            .llm_net_return_bps
            .filter(|_| evaluation.llm_actionable)
        {
            outcomes.push(outcome("advisor".into(), net_bps));
        }
    }
    outcomes
}

fn path_features(markout: &TradeMarkout) -> Option<Vec<f64>> {
    let path = markout.path?;
    Some(vec![
        path.decision_age_seconds,
        path.adverse_drift_bps,
        path.round_trip_cost_bps,
        markout.amount_usd.max(f64::MIN_POSITIVE).ln(),
    ])
}

fn regime_features(markout: &TradeMarkout) -> Vec<f64> {
    let tags = &markout.regime_tags;
    [tags.fear_greed, tags.market_volatility_pct, tags.trend_pct]
        .map(|value| value.unwrap_or(f64::NAN))
        .to_vec()
}

/// Lower end of the Wilson score interval, one-sided at `alpha`.
fn wilson_lower_bound(events: usize, trials: usize, alpha: f64) -> f64 {
    if trials == 0 {
        return 0.0;
    }
    let n = trials as f64;
    let rate = events as f64 / n;
    let z = standard_normal_quantile(1.0 - alpha);
    let spread = z * (rate * (1.0 - rate) / n + z * z / (4.0 * n * n)).sqrt();
    ((rate + z * z / (2.0 * n) - spread) / (1.0 + z * z / n)).max(0.0)
}

/// Do gated shadows stand in for the signals no gate stopped, and does a
/// clean paper record predict a clean live order?
///
/// Only those two questions can recommend the strict switch. The difference
/// in outcome and in regime is reported for context: a gate that works makes
/// both differ.
fn execution_monitor(
    live: &[TradeMarkout],
    shadow: &[TradeMarkout],
    attempts: &[LiveAttempt],
    min_edge_bps: f64,
) -> Value {
    let level = ALPHA / TESTS;
    let gated = shadow
        .iter()
        .filter(|markout| markout.source == SOURCE_GATED_SHADOW)
        .collect::<Vec<_>>();
    let ungated = shadow
        .iter()
        .chain(live)
        .filter(|markout| markout.source == SOURCE_SIGNAL)
        .collect::<Vec<_>>();
    let compare = |features: &dyn Fn(&TradeMarkout) -> Option<Vec<f64>>| {
        let rows = |markouts: &[&TradeMarkout]| {
            markouts
                .iter()
                .filter_map(|markout| features(markout))
                .collect::<Vec<_>>()
        };
        classifier_two_sample_test(&rows(&ungated), &rows(&gated), PERMUTATIONS, 41)
    };
    let path = compare(&path_features);
    let regime = compare(&|markout| Some(regime_features(markout)));
    let differs = |test: &Option<TwoSampleTest>| {
        test.as_ref()
            .is_some_and(|test| test.auc > 0.5 && test.p_value <= level)
    };

    let failures = attempts
        .iter()
        .filter(|attempt| attempt.result != AttemptResult::Placed)
        .count();
    let failure_floor = wilson_lower_bound(failures, attempts.len(), level);

    let mut reasons = Vec::new();
    if differs(&path) {
        reasons.push("gated shadows do not travel the path of ungated signals");
    }
    if failure_floor > ALPHA {
        reasons.push("live orders fail after every check paper mode makes");
    }
    json!({
        "gated_shadows": gated.len(),
        "ungated_signals": ungated.len(),
        "recommend_require_ungated_intent": !reasons.is_empty(),
        "reasons": reasons,
        "enough_data": path.is_some(),
        "path_difference": path,
        "live_attempts": {
            "attempts": attempts.len(),
            "failures": failures,
            "failure_rate_lower_bound": failure_floor,
            "acceptable_rate": ALPHA,
        },
        "context": {
            "regime_difference": regime,
            "outcome_difference": outcome_difference(&ungated, &gated, min_edge_bps),
        },
    })
}

/// Mean net return of ungated signals minus gated shadows.
fn outcome_difference(
    ungated: &[&TradeMarkout],
    gated: &[&TradeMarkout],
    min_edge_bps: f64,
) -> Value {
    let rows = ungated
        .iter()
        .map(|markout| (*markout, true))
        .chain(gated.iter().map(|markout| (*markout, false)))
        .filter_map(|(markout, passed)| {
            Some((
                markout.executed_at,
                passed,
                markout.net_directional_return_bps?,
            ))
        })
        .collect::<Vec<_>>();
    let difference = |indices: &[usize]| {
        let mean = |wanted: bool| {
            let values = indices
                .iter()
                .map(|index| rows[*index])
                .filter(|(_, passed, _)| *passed == wanted)
                .map(|(_, _, net)| net)
                .collect::<Vec<_>>();
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        };
        Some(mean(true)? - mean(false)?)
    };
    let clusters = clusters_by_key(
        rows.iter()
            .map(|(at, _, _)| (at / CLUSTER_SECONDS).floor() as i64),
    );
    let draws = cluster_bootstrap(&clusters, RESAMPLES, 43, |drawn| difference(drawn));
    let nets = rows.iter().map(|(_, _, net)| *net).collect::<Vec<_>>();
    let required = mean_and_sd(&nets)
        // A difference of two means has twice the variance of one.
        .and_then(|(_, sd)| {
            required_sample_size(sd * std::f64::consts::SQRT_2, min_edge_bps, ALPHA, POWER)
        });
    let passed = rows.iter().filter(|(_, passed, _)| *passed).count();
    json!({
        "resolved_ungated": passed,
        "resolved_gated": rows.len() - passed,
        "required_each": required,
        "mean_difference_bps": difference(&(0..rows.len()).collect::<Vec<_>>()),
        "interval_95": central_interval(&draws, 0.95).map(|(low, high)| [low, high]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::{outcomes::ExecutionPath, state::TradeAction};

    /// A cooldown turns the second decision into a hold. The advisors still
    /// said the same, and another coin is another answer.
    #[test]
    fn the_advice_of_both_rounds_is_kept_and_compared() {
        let round = |at: f64, symbol: &str, action: TradeAction, ai_signal: f64| {
            RoundRecord::of(&TradeDecision {
                action,
                symbol: symbol.to_string(),
                ai_signal,
                created_at: at,
                ..TradeDecision::hold("")
            })
        };
        let first = |at: f64| round(at, "BTC/USDT", TradeAction::Buy, 0.5);
        let mut evidence = EvidenceState::default();
        for at in [1.0, 2.0, 3.0, 4.0, 5.0] {
            evidence.record_advised_trade(AdvisedTrade {
                origin: "Evaluation".to_string(),
                coin_trend: "on".to_string(),
                gate_reason: None,
                first_round: first(at),
                second_round: None,
                result: None,
                outcome: None,
            });
        }
        let second = [
            (
                1.0,
                Some(round(1.5, "BTC/USDT", TradeAction::Hold, 0.5)),
                "other_answer",
            ),
            (
                2.0,
                Some(round(2.5, "ETH/USDT", TradeAction::Buy, 0.5)),
                "other_answer",
            ),
            (
                3.0,
                Some(round(3.5, "BTC/USDT", TradeAction::Hold, 0.0)),
                "other_answer",
            ),
            (4.0, None, "timed_out"),
        ];
        for (at, said, result) in &second {
            evidence.end_second_round(&first(*at), said.as_ref(), result, Some("why"));
            let kept = &evidence.advised_trades[*at as usize - 1];
            assert_eq!(kept.second_round, *said);
            assert_eq!(kept.result.as_deref(), Some(*result));
            assert_eq!(kept.outcome.as_deref(), Some("why"));
        }
        assert_eq!(evidence.advised_trades[4].result, None);
        // It is kept over a restart.
        let text = serde_json::to_string(&evidence).unwrap();
        let read: EvidenceState = serde_json::from_str(&text).unwrap();
        assert_eq!(read.advised_trades, evidence.advised_trades);
        let shown = &read.status_json()["second_rounds"];
        assert_eq!(shown["trades_named"], 5);
        assert_eq!(shown["same_advice_without_news"], 1);
        assert_eq!(shown["other_advice_without_news"], 2);
        let note = shown["note"].as_str().unwrap();
        assert!(note.contains("an upper limit for the effect of the news"));
        // What counts as the same advice about the coin.
        for (one, other, same) in [
            (1.0, 0.34, true),
            (1.0, 0.1, false),
            (-0.5, -0.3, true),
            (-0.5, 0.5, false),
            (0.1, 0.1, true),
            (0.1, 0.0, false),
            (0.1, -0.1, false),
        ] {
            let said = |signal: f64| round(1.0, "BTC/USDT", TradeAction::Hold, signal);
            assert_eq!(said(one).same_advice(&said(other)), same, "{one}, {other}");
            let elsewhere = round(1.0, "ETH/USDT", TradeAction::Hold, other);
            assert!(!said(one).same_advice(&elsewhere), "{one}, {other}");
        }
    }

    fn markout(source: &str, index: usize, age: f64) -> TradeMarkout {
        TradeMarkout {
            order_id: format!("{source}:{index}"),
            executed_at: index as f64 * CLUSTER_SECONDS,
            action: TradeAction::Buy,
            amount_usd: 20.0,
            entry_price: 1.0,
            net_directional_return_bps: Some(if index % 2 == 0 { 30.0 } else { -40.0 }),
            source: source.into(),
            path: Some(ExecutionPath {
                decision_age_seconds: age + (index % 7) as f64,
                adverse_drift_bps: (index % 5) as f64,
                round_trip_cost_bps: 50.0,
            }),
            ..TradeMarkout::default()
        }
    }

    fn many(source: &str, age: f64) -> Vec<TradeMarkout> {
        (0..60).map(|index| markout(source, index, age)).collect()
    }

    fn attempts(failures: usize, placed: usize) -> Vec<LiveAttempt> {
        (0..failures + placed)
            .map(|index| LiveAttempt {
                at: index as f64,
                source: SOURCE_SIGNAL.into(),
                result: if index < failures {
                    AttemptResult::Uncertain
                } else {
                    AttemptResult::Placed
                },
            })
            .collect()
    }

    #[test]
    fn the_monitor_recommends_only_with_a_reason() {
        let recommended = |shadow: Vec<TradeMarkout>, attempts: Vec<LiveAttempt>| {
            let report = execution_monitor(&[], &shadow, &attempts, 20.0);
            report["recommend_require_ungated_intent"]
                .as_bool()
                .unwrap()
        };
        let alike = [many(SOURCE_SIGNAL, 5.0), many(SOURCE_GATED_SHADOW, 5.0)].concat();
        let slower = [many(SOURCE_SIGNAL, 5.0), many(SOURCE_GATED_SHADOW, 60.0)].concat();
        assert!(!recommended(Vec::new(), Vec::new()), "no data, no advice");
        assert!(!recommended(alike.clone(), attempts(1, 60)));
        assert!(recommended(slower, Vec::new()));
        assert!(recommended(alike, attempts(12, 48)));
    }

    #[test]
    fn a_wilson_bound_needs_more_than_one_failure() {
        assert_eq!(wilson_lower_bound(0, 0, 0.025), 0.0);
        assert!(wilson_lower_bound(1, 2, 0.025) < 0.1);
        assert!((wilson_lower_bound(20, 100, 0.025) - 0.1334).abs() < 1e-3);
    }

    #[test]
    fn every_tool_is_reported_against_holding() {
        let input = RefreshInput {
            gate: RiskGateState::default(),
            live: vec![markout("", 0, 1.0)],
            shadow: vec![markout(SOURCE_GATED_SHADOW, 1, 1.0)],
            attempts: Vec::new(),
            quant: vec![QuantResolvedEvaluation {
                llm_actionable: true,
                llm_net_return_bps: Some(-30.0),
                candidate_outcomes: vec![
                    crate::trading::quant::QuantCandidateOutcome {
                        parameter_id: "balanced-v1".into(),
                        actionable: true,
                        net_return_bps: -50.0,
                        ..Default::default()
                    },
                    crate::trading::quant::QuantCandidateOutcome {
                        parameter_id: "cash-v1".into(),
                        ..Default::default()
                    },
                ],
                ..QuantResolvedEvaluation::default()
            }],
            reversal: ReversalState::default(),
            refit_gate: true,
            min_edge_bps: 20.0,
            now: 1.0,
        };
        let output = refresh(input);
        let tools = output.report["tools"].to_string();
        for tool in [
            "live_signal",
            "paper_gated_shadow",
            "quant_balanced-v1",
            "advisor",
        ] {
            assert!(tools.contains(&format!("\"{tool}\"")), "{tool}: {tools}");
        }
        assert!(!tools.contains("cash-v1"), "holding is the baseline");
        assert!(output.buy.model.is_none());
    }
}
