//! Does anything in the advisory prompt predict the outcome? A Rust port of
//! the trainer's predictability check (`predictability.py`, with the
//! robustness and verdict rules of `rule_ci_v4b.py` and `verdict.py`), run on
//! this dataset version's own split.
//!
//! Rules: momentum (buy above +T, sell below -T) and reversal (the opposite)
//! on the prompt's 24h change, short, mid and long momentum, for T in the
//! method's grid, scored symmetric and long-only. Each family's best rule by
//! train P&L per decision (also the best among rules with at least the
//! method's minimum train trades) is scored on the held-out split, with
//! validation standing in for the method's train-fraction sensitivity.
//!
//! A rule is a held-out edge only if every check passes: held-out and train
//! P&L per decision above 0 after cost; the 95 % bootstrap interval of
//! held-out P&L per decision above 0 when resampled by symbol and by 6 h
//! block; held-out P&L above 0 without its best symbol; it never sells (a
//! sell of an unheld coin cannot execute on a USDT spot book); and validation
//! P&L above 0. Each check is a sign or an interval bound.

use std::collections::BTreeMap;

use serde::Serialize;

use super::stats::{SplitMix64, bootstrap_mean_ci, sign_test_two_sided};

/// The method's threshold grid (percent), as in `predictability.py`.
pub const THRESHOLDS_PCT: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
/// The method's minimum train trades for its second selection.
pub const MIN_TRAIN_TRADES: usize = 100;
/// Bootstrap resamples and seed of `rule_ci_v4b.py`.
pub const BOOTSTRAP_RESAMPLES: usize = 10_000;
pub const BOOTSTRAP_SEED: u64 = 20_261_229;
const BLOCK_SECONDS: f64 = 21_600.0;

pub const FEATURES: [&str; 4] = ["24h_chg", "m_short", "m_mid", "m_long"];

/// One labelled decision as the check sees it.
#[derive(Clone, Debug)]
pub struct PredRow {
    pub ts: f64,
    pub key: String,
    pub ret_bps: f64,
    pub cost_bps: f64,
    /// 24h change, short, mid and long momentum from the prompt.
    pub features: [Option<f64>; 4],
}

/// Rows of one symbol that do not overlap within one horizon.
pub fn thin(rows: &[PredRow], horizon: f64) -> Vec<PredRow> {
    let mut last: BTreeMap<String, f64> = BTreeMap::new();
    let mut kept = Vec::new();
    for row in rows {
        match last.get(&row.key) {
            Some(previous) if row.ts < previous + horizon => {}
            _ => {
                last.insert(row.key.clone(), row.ts);
                kept.push(row.clone());
            }
        }
    }
    kept
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RuleAction {
    Buy,
    Hold,
    Sell,
}

fn act(value: Option<f64>, threshold: f64, sign: f64, long_only: bool) -> RuleAction {
    let action = match value {
        Some(value) if value.abs() > threshold => {
            if (value > 0.0) == (sign > 0.0) {
                RuleAction::Buy
            } else {
                RuleAction::Sell
            }
        }
        _ => RuleAction::Hold,
    };
    if long_only && action == RuleAction::Sell {
        RuleAction::Hold
    } else {
        action
    }
}

fn pnl(action: RuleAction, row: &PredRow) -> f64 {
    match action {
        RuleAction::Buy => row.ret_bps - row.cost_bps,
        RuleAction::Sell => -row.ret_bps - row.cost_bps,
        RuleAction::Hold => 0.0,
    }
}

#[derive(Clone, Copy, Debug)]
struct Rule {
    feature: usize,
    threshold: f64,
    sign: f64,
    long_only: bool,
}

impl Rule {
    fn actions(&self, rows: &[PredRow]) -> Vec<RuleAction> {
        rows.iter()
            .map(|row| {
                act(
                    row.features[self.feature],
                    self.threshold,
                    self.sign,
                    self.long_only,
                )
            })
            .collect()
    }

    fn per_decision(&self, rows: &[PredRow]) -> (f64, usize) {
        if rows.is_empty() {
            return (0.0, 0);
        }
        let actions = self.actions(rows);
        let total = actions
            .iter()
            .zip(rows)
            .map(|(action, row)| pnl(*action, row))
            .sum::<f64>();
        let trades = actions
            .iter()
            .filter(|action| **action != RuleAction::Hold)
            .count();
        (total / rows.len() as f64, trades)
    }

    fn describe(&self) -> String {
        let (high, low) = if self.sign > 0.0 {
            ("buy", "sell")
        } else {
            ("sell", "buy")
        };
        format!(
            "{high} if {feature} > +{t} %, {low} if < -{t} %{suffix}",
            feature = FEATURES[self.feature],
            t = self.threshold,
            suffix = if self.long_only {
                " (sells -> hold)"
            } else {
                ""
            }
        )
    }
}

/// One selected rule scored on held-out.
#[derive(Clone, Debug, Serialize)]
pub struct RuleResult {
    pub rule: String,
    pub train_per_decision_bps: f64,
    pub train_trades: usize,
    pub validation_per_decision_bps: Option<f64>,
    pub heldout_per_decision_bps: f64,
    pub heldout_trades: usize,
    pub heldout_buys: usize,
    pub heldout_sells: usize,
    pub heldout_wins: usize,
    pub heldout_losses: usize,
    pub sign_test_p_two_sided: Option<f64>,
    pub ci95_by_symbol: Option<(f64, f64)>,
    pub ci95_by_6h_block: Option<(f64, f64)>,
    pub top_symbol: Option<String>,
    pub per_decision_without_top_symbol: Option<f64>,
    pub edge: bool,
    pub fails: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Baseline {
    pub per_decision_bps: f64,
    pub ci95_by_symbol: Option<(f64, f64)>,
}

/// The check at one horizon.
#[derive(Clone, Debug, Serialize)]
pub struct HorizonReport {
    pub horizon_seconds: f64,
    pub train_rows: usize,
    pub validation_rows: usize,
    pub heldout_rows: usize,
    pub heldout_symbols: usize,
    pub always_hold_per_decision_bps: f64,
    pub always_buy: Option<Baseline>,
    pub rules: BTreeMap<String, RuleResult>,
    pub edge: bool,
    /// Held-out P&L per decision of the best passing rule: the edge a
    /// challenge set must be powered to detect.
    pub edge_per_decision_bps: Option<f64>,
    pub note: Option<String>,
}

fn select(
    train: &[PredRow],
    sign: f64,
    long_only: bool,
    min_trades: usize,
) -> Option<(Rule, f64, usize)> {
    let mut best: Option<(f64, usize, u64, Rule, usize)> = None;
    for feature in 0..FEATURES.len() {
        for threshold in THRESHOLDS_PCT {
            let rule = Rule {
                feature,
                threshold,
                sign,
                long_only,
            };
            let (score, trades) = rule.per_decision(train);
            if trades == 0 || trades < min_trades {
                continue;
            }
            // Python's max() over (pnl, feature, threshold, trades) tuples:
            // ties fall to the larger feature name, then threshold.
            let key = (score, FEATURES[feature], threshold.to_bits(), trades);
            let better = match &best {
                None => true,
                Some((best_score, best_feature, best_threshold, _, best_trades)) => {
                    (key.0, key.1, key.2, key.3)
                        > (
                            *best_score,
                            FEATURES[*best_feature],
                            *best_threshold,
                            *best_trades,
                        )
                }
            };
            if better {
                best = Some((score, feature, threshold.to_bits(), rule, trades));
            }
        }
    }
    best.map(|(score, _, _, rule, trades)| (rule, score, trades))
}

fn evaluate(
    rule: &Rule,
    train_score: f64,
    train_trades: usize,
    validation: &[PredRow],
    heldout: &[PredRow],
    rng: &mut SplitMix64,
) -> RuleResult {
    let actions = rule.actions(heldout);
    let pnls = actions
        .iter()
        .zip(heldout)
        .map(|(action, row)| pnl(*action, row))
        .collect::<Vec<_>>();
    let n = heldout.len().max(1) as f64;
    let total = pnls.iter().sum::<f64>();
    let traded = actions
        .iter()
        .zip(&pnls)
        .filter(|(action, _)| **action != RuleAction::Hold)
        .collect::<Vec<_>>();
    let wins = traded.iter().filter(|(_, pnl)| **pnl > 0.0).count();
    let losses = traded.iter().filter(|(_, pnl)| **pnl < 0.0).count();
    let mut by_symbol: BTreeMap<&str, f64> = BTreeMap::new();
    for ((action, value), row) in actions.iter().zip(&pnls).zip(heldout) {
        if *action != RuleAction::Hold {
            *by_symbol.entry(row.key.as_str()).or_default() += value;
        }
    }
    let top = by_symbol
        .iter()
        .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(left.0)))
        .map(|(symbol, _)| symbol.to_string());
    let without_top = top.as_ref().map(|top| {
        let rest = pnls
            .iter()
            .zip(heldout)
            .filter(|(_, row)| &row.key != top)
            .map(|(value, _)| *value)
            .collect::<Vec<_>>();
        if rest.is_empty() {
            0.0
        } else {
            rest.iter().sum::<f64>() / rest.len() as f64
        }
    });
    let symbols = heldout
        .iter()
        .map(|row| row.key.clone())
        .collect::<Vec<_>>();
    let blocks = heldout
        .iter()
        .map(|row| (row.ts / BLOCK_SECONDS).floor() as i64)
        .collect::<Vec<_>>();
    let ci_symbol = bootstrap_mean_ci(&pnls, Some(&symbols), BOOTSTRAP_RESAMPLES, rng);
    let ci_block = bootstrap_mean_ci(&pnls, Some(&blocks), BOOTSTRAP_RESAMPLES, rng);
    let validation_score = (!validation.is_empty()).then(|| rule.per_decision(validation).0);
    let heldout_score = total / n;
    let sells = actions
        .iter()
        .filter(|action| **action == RuleAction::Sell)
        .count();
    let mut fails = Vec::new();
    if heldout_score <= 0.0 {
        fails.push("heldout<=0".to_string());
    }
    if train_score <= 0.0 {
        fails.push("train<=0".to_string());
    }
    if ci_symbol.is_none_or(|(low, _)| low <= 0.0) {
        fails.push("ci95_by_symbol.lower<=0".to_string());
    }
    if ci_block.is_none_or(|(low, _)| low <= 0.0) {
        fails.push("ci95_by_6h_block.lower<=0".to_string());
    }
    if without_top.is_none_or(|value| value <= 0.0) {
        fails.push("needs_top_symbol".to_string());
    }
    if sells > 0 {
        fails.push("sells_not_spot_executable".to_string());
    }
    if validation_score.is_none_or(|value| value <= 0.0) {
        fails.push("validation<=0".to_string());
    }
    RuleResult {
        rule: rule.describe(),
        train_per_decision_bps: train_score,
        train_trades,
        validation_per_decision_bps: validation_score,
        heldout_per_decision_bps: heldout_score,
        heldout_trades: traded.len(),
        heldout_buys: actions
            .iter()
            .filter(|action| **action == RuleAction::Buy)
            .count(),
        heldout_sells: sells,
        heldout_wins: wins,
        heldout_losses: losses,
        sign_test_p_two_sided: sign_test_two_sided(wins, losses),
        ci95_by_symbol: ci_symbol,
        ci95_by_6h_block: ci_block,
        top_symbol: top,
        per_decision_without_top_symbol: without_top,
        edge: fails.is_empty(),
        fails,
    }
}

/// The best train rule over the whole grid (momentum and reversal,
/// symmetric and long-only), for tagging challenge rows.
#[derive(Clone, Debug)]
pub struct TrainRule {
    rule: Rule,
    pub description: String,
    pub train_per_decision_bps: f64,
}

impl TrainRule {
    /// +1 buy, -1 sell, 0 hold.
    pub fn direction(&self, row: &PredRow) -> i8 {
        match act(
            row.features[self.rule.feature],
            self.rule.threshold,
            self.rule.sign,
            self.rule.long_only,
        ) {
            RuleAction::Buy => 1,
            RuleAction::Sell => -1,
            RuleAction::Hold => 0,
        }
    }
}

pub fn best_train_rule(train: &[PredRow]) -> Option<TrainRule> {
    let mut best: Option<(Rule, f64)> = None;
    for long_only in [false, true] {
        for sign in [1.0, -1.0] {
            if let Some((rule, score, _)) = select(train, sign, long_only, 0)
                && best
                    .as_ref()
                    .is_none_or(|(_, best_score)| score > *best_score)
            {
                best = Some((rule, score));
            }
        }
    }
    best.map(|(rule, score)| TrainRule {
        description: rule.describe(),
        rule,
        train_per_decision_bps: score,
    })
}

/// Run the check on one horizon's train, validation and held-out rows (each
/// thinned to non-overlapping horizons per symbol by the caller).
pub fn check(
    horizon_seconds: f64,
    train: &[PredRow],
    validation: &[PredRow],
    heldout: &[PredRow],
) -> HorizonReport {
    let mut rng = SplitMix64::new(BOOTSTRAP_SEED);
    let heldout_symbols = heldout
        .iter()
        .map(|row| row.key.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let mut report = HorizonReport {
        horizon_seconds,
        train_rows: train.len(),
        validation_rows: validation.len(),
        heldout_rows: heldout.len(),
        heldout_symbols,
        always_hold_per_decision_bps: 0.0,
        always_buy: None,
        rules: BTreeMap::new(),
        edge: false,
        edge_per_decision_bps: None,
        note: None,
    };
    if train.is_empty() || heldout.is_empty() {
        report.note = Some("too few rows for the check".into());
        return report;
    }
    let buy = heldout
        .iter()
        .map(|row| row.ret_bps - row.cost_bps)
        .collect::<Vec<_>>();
    let symbols = heldout
        .iter()
        .map(|row| row.key.clone())
        .collect::<Vec<_>>();
    report.always_buy = Some(Baseline {
        per_decision_bps: buy.iter().sum::<f64>() / buy.len() as f64,
        ci95_by_symbol: bootstrap_mean_ci(&buy, Some(&symbols), BOOTSTRAP_RESAMPLES, &mut rng),
    });
    for long_only in [false, true] {
        for (kind, sign) in [("momentum", 1.0), ("reversal", -1.0)] {
            for (tag, min_trades) in [
                (String::new(), 0usize),
                (format!("_min{MIN_TRAIN_TRADES}tr"), MIN_TRAIN_TRADES),
            ] {
                let Some((rule, score, trades)) = select(train, sign, long_only, min_trades) else {
                    continue;
                };
                let name = format!("{kind}{}{tag}", if long_only { "_long_only" } else { "" });
                let result = evaluate(&rule, score, trades, validation, heldout, &mut rng);
                report.rules.insert(name, result);
            }
        }
    }
    let best_edge = report
        .rules
        .values()
        .filter(|rule| rule.edge)
        .map(|rule| rule.heldout_per_decision_bps)
        .max_by(f64::total_cmp);
    report.edge = best_edge.is_some();
    report.edge_per_decision_bps = best_edge;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(ts: f64, key: &str, ret: f64, chg: f64) -> PredRow {
        PredRow {
            ts,
            key: key.into(),
            ret_bps: ret,
            cost_bps: 50.0,
            features: [Some(chg), Some(0.0), Some(0.0), Some(0.0)],
        }
    }

    #[test]
    fn thinning_keeps_non_overlapping_rows_per_symbol() {
        let rows = vec![
            row(0.0, "a", 0.0, 0.0),
            row(10.0, "a", 0.0, 0.0),
            row(10.0, "b", 0.0, 0.0),
            row(3_600.0, "a", 0.0, 0.0),
        ];
        let kept = thin(&rows, 3_600.0);
        assert_eq!(kept.len(), 3);
    }

    #[test]
    fn no_signal_gives_no_edge() {
        // Returns independent of the feature: no rule survives every check.
        let mut train = Vec::new();
        let mut heldout = Vec::new();
        for index in 0..400 {
            let ret = if index % 2 == 0 { 60.0 } else { -60.0 };
            let chg = if index % 3 == 0 { 4.0 } else { -4.0 };
            let target = if index < 300 {
                &mut train
            } else {
                &mut heldout
            };
            target.push(row(
                index as f64 * 3_600.0,
                &format!("s{}", index % 20),
                ret,
                chg,
            ));
        }
        let report = check(3_600.0, &train, &train[..50], &heldout);
        assert!(!report.edge);
        assert!(report.always_buy.is_some());
    }

    #[test]
    fn a_real_buy_signal_is_found_and_passes() {
        // Buy when 24h change > 2 %: those rows rise 200 bps, the rest fall.
        let mut rows = Vec::new();
        for index in 0..900 {
            let up = index % 4 == 0;
            let chg = if up { 3.0 } else { -0.2 };
            let ret = if up {
                200.0 + (index % 7) as f64
            } else {
                -30.0
            };
            rows.push(row(
                index as f64 * 3_600.0,
                &format!("s{}", index % 30),
                ret,
                chg,
            ));
        }
        let report = check(3_600.0, &rows[..500], &rows[500..650], &rows[650..]);
        let long = &report.rules["momentum_long_only"];
        assert!(long.edge, "{:?}", long.fails);
        assert!(report.edge);
        assert!(report.edge_per_decision_bps.unwrap() > 0.0);
    }
}
