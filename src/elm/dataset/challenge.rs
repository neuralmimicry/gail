//! E2 challenge set: held-out decisions a candidate must get right, each with
//! a matched control (same pair, same UTC hour of day, nearest in time), and
//! the number of cases a comparison needs for power.
//!
//! Tags (a row may carry several):
//! - `nonhold_clears_cost`: a buy, or a sell of a held coin, cleared the
//!   round-trip cost.
//! - `sell_clears_cost_unheld`: a sell would have cleared cost but the coin
//!   was not held, so the right spot answer was hold.
//! - `hold_right`: the best train rule wanted to trade and holding was best.
//! - `incumbent_wrong`: the served model's recorded call did worse than the
//!   realised-best action.
//! - `adverse`: the price moved against the best train rule's trade before
//!   cost.
//! - `regime_shifted`: the row looks more like the live set than the train
//!   set beyond the permutation null (fallback until a regime model exists).
//! - `high_vol`: the row looks like the train set's high-volatility half
//!   beyond the permutation null (same fallback).
//! - `personal_trading_only`: the row is under the policy on venue data
//!   (every row is); not an outcome tag, so it does not need a control.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::{rows::Action, stats::power_rows};

pub const OUTCOME_TAGS: [&str; 7] = [
    "nonhold_clears_cost",
    "sell_clears_cost_unheld",
    "hold_right",
    "incumbent_wrong",
    "adverse",
    "regime_shifted",
    "high_vol",
];
pub const LICENCE_TAG: &str = crate::personal_data::PERSONAL_TRADING_ONLY;

/// What the tagger needs to know about one held-out row.
#[derive(Clone, Debug)]
pub struct ChallengeInput {
    pub id: String,
    pub ts: f64,
    pub key: String,
    pub ret_bps: f64,
    pub cost_bps: f64,
    pub label: Action,
    pub incumbent: Option<Action>,
    pub incumbent_pnl: Option<f64>,
    pub label_pnl: f64,
    pub sell_executable: bool,
    /// Best train rule: +1 buy, -1 sell, 0 hold.
    pub rule_direction: i8,
    pub regime_shifted: bool,
    pub high_vol: bool,
}

pub fn tags(row: &ChallengeInput) -> Vec<&'static str> {
    let mut tags = Vec::new();
    if row.label != Action::Hold {
        tags.push("nonhold_clears_cost");
    }
    if !row.sell_executable && -row.ret_bps - row.cost_bps > 0.0 {
        tags.push("sell_clears_cost_unheld");
    }
    if row.label == Action::Hold && row.rule_direction != 0 {
        tags.push("hold_right");
    }
    if row.incumbent_pnl.is_some_and(|pnl| pnl < row.label_pnl) {
        tags.push("incumbent_wrong");
    }
    if row.rule_direction != 0 && f64::from(row.rule_direction) * row.ret_bps < 0.0 {
        tags.push("adverse");
    }
    if row.regime_shifted {
        tags.push("regime_shifted");
    }
    if row.high_vol {
        tags.push("high_vol");
    }
    tags.push(LICENCE_TAG);
    tags
}

#[derive(Clone, Debug, Serialize)]
pub struct ChallengeEntry {
    pub id: String,
    /// `case` or `control`.
    pub role: &'static str,
    pub tags: Vec<&'static str>,
    pub control_for: Vec<String>,
    /// `pair_and_hour`, `pair` or `none` (for cases).
    pub r#match: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct TagSummary {
    pub cases: usize,
    pub controls: usize,
    pub sufficient: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChallengeReport {
    pub pool_rows: usize,
    pub sigma_bps: Option<f64>,
    pub delta_bps: Option<f64>,
    pub delta_source: String,
    /// Cases a paired comparison needs per tag (one-sided alpha 0.05, power
    /// 0.8, conventions) at `delta_bps`.
    pub n_required: Option<usize>,
    pub tags: BTreeMap<String, TagSummary>,
    pub unmatched_cases: usize,
    pub regime_method: String,
    #[serde(skip)]
    pub entries: Vec<ChallengeEntry>,
}

fn hour(ts: f64) -> i64 {
    (ts / 3_600.0).floor() as i64 % 24
}

/// Tag the pool and match a control to every outcome-tagged case.
pub fn build(
    pool: &[ChallengeInput],
    sigma_bps: Option<f64>,
    delta_bps: Option<f64>,
    delta_source: &str,
    regime_method: &str,
) -> ChallengeReport {
    let tagged = pool.iter().map(tags).collect::<Vec<_>>();
    let is_case = |row_tags: &[&str]| row_tags.iter().any(|tag| *tag != LICENCE_TAG);
    let mut used = BTreeSet::new();
    let mut entries = Vec::new();
    let mut controls_for: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut match_level: BTreeMap<usize, &'static str> = BTreeMap::new();
    let mut unmatched = 0;
    let mut control_tags: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (index, row) in pool.iter().enumerate() {
        if !is_case(&tagged[index]) {
            continue;
        }
        let candidates = |same_hour: bool| {
            pool.iter()
                .enumerate()
                .filter(|(other, candidate)| {
                    !is_case(&tagged[*other])
                        && !used.contains(other)
                        && candidate.key == row.key
                        && (!same_hour || hour(candidate.ts) == hour(row.ts))
                })
                .min_by(|left, right| {
                    (left.1.ts - row.ts)
                        .abs()
                        .total_cmp(&(right.1.ts - row.ts).abs())
                        .then(left.0.cmp(&right.0))
                })
                .map(|(other, _)| other)
        };
        let found = candidates(true)
            .map(|other| (other, "pair_and_hour"))
            .or_else(|| candidates(false).map(|other| (other, "pair")));
        match found {
            Some((other, level)) => {
                used.insert(other);
                controls_for.entry(other).or_default().push(row.id.clone());
                match_level.insert(other, level);
                for tag in &tagged[index] {
                    if *tag != LICENCE_TAG {
                        *control_tags.entry(*tag).or_default() += 1;
                    }
                }
            }
            None => unmatched += 1,
        }
        entries.push(ChallengeEntry {
            id: row.id.clone(),
            role: "case",
            tags: tagged[index].clone(),
            control_for: Vec::new(),
            r#match: "none",
        });
    }
    for (index, ids) in controls_for {
        entries.push(ChallengeEntry {
            id: pool[index].id.clone(),
            role: "control",
            tags: tagged[index].clone(),
            control_for: ids,
            r#match: match_level[&index],
        });
    }
    let n_required = match (sigma_bps, delta_bps) {
        (Some(sigma), Some(delta)) => power_rows(sigma, delta),
        _ => None,
    };
    let mut summary = BTreeMap::new();
    for tag in OUTCOME_TAGS.iter().chain([&LICENCE_TAG]) {
        let cases = tagged.iter().filter(|row| row.contains(tag)).count();
        summary.insert(
            tag.to_string(),
            TagSummary {
                cases,
                controls: control_tags.get(tag).copied().unwrap_or(0),
                sufficient: (*tag != LICENCE_TAG)
                    .then_some(n_required.map(|needed| cases >= needed))
                    .flatten(),
            },
        );
    }
    ChallengeReport {
        pool_rows: pool.len(),
        sigma_bps,
        delta_bps,
        delta_source: delta_source.into(),
        n_required,
        tags: summary,
        unmatched_cases: unmatched,
        regime_method: regime_method.into(),
        entries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, ts: f64, ret: f64, label: Action, rule: i8) -> ChallengeInput {
        ChallengeInput {
            id: id.into(),
            ts,
            key: "bitget|BTC/USDT".into(),
            ret_bps: ret,
            cost_bps: 50.0,
            label,
            incumbent: Some(Action::Hold),
            incumbent_pnl: Some(0.0),
            label_pnl: (ret - 50.0).max(0.0),
            sell_executable: false,
            rule_direction: rule,
            regime_shifted: false,
            high_vol: false,
        }
    }

    #[test]
    fn cases_get_a_same_hour_control_from_untagged_rows() {
        let pool = vec![
            row("a", 3_600.0, 120.0, Action::Buy, 0),
            row("b", 86_400.0 + 3_700.0, 10.0, Action::Hold, 0),
            row("c", 7_200.0, 5.0, Action::Hold, 0),
        ];
        let report = build(&pool, Some(80.0), Some(10.0), "test", "test");
        let case = report.entries.iter().find(|entry| entry.id == "a").unwrap();
        assert!(case.tags.contains(&"nonhold_clears_cost"));
        assert!(case.tags.contains(&"incumbent_wrong"));
        // Controls carry the use restriction too, and it makes no row a case.
        assert!(
            report
                .entries
                .iter()
                .all(|entry| entry.tags.contains(&LICENCE_TAG))
        );
        assert_eq!(report.tags[LICENCE_TAG].sufficient, None);
        let control = report
            .entries
            .iter()
            .find(|entry| entry.role == "control")
            .unwrap();
        assert_eq!(control.id, "b");
        assert_eq!(control.r#match, "pair_and_hour");
        assert_eq!(report.n_required, Some(396));
    }

    #[test]
    fn an_unheld_fall_is_a_sell_that_could_not_execute() {
        let falling = row("d", 0.0, -200.0, Action::Hold, -1);
        let tags = tags(&falling);
        assert!(tags.contains(&"sell_clears_cost_unheld"));
        assert!(tags.contains(&"hold_right"));
        assert!(!tags.contains(&"adverse"));
    }
}
