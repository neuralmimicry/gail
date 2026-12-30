//! E1 adversarial validation: can the ELM tell two sets of rows apart?
//!
//! A classifier (Gail's own ELM) is cross-fitted to separate set A from set B
//! (train from validation and held-out; train from live). Its out-of-fold
//! AUC is compared with the AUCs of the same procedure on label permutations
//! (the permutation null). An AUC inside the null band means the sets are
//! exchangeable on these features; above it, they differ (drift).
//!
//! The leakage probe asks a different question: does any single feature
//! predict the realised label better than chance allows across all features
//! at once (a max-statistic permutation null, so testing 33 features does not
//! inflate false alarms)? A point-in-time feature that does so is not proof
//! of leakage, but it is the signature leakage leaves, so it is flagged for
//! review.
//!
//! `PERMUTATIONS` (99, giving p-values in steps of 0.01) and the 95 %
//! quantile are stated conventions.

use serde::Serialize;

use super::stats::{SplitMix64, auc, permutation_p, quantile};
use crate::elm::{
    ElmArtifact, FeatureSchema,
    model::{AlgorithmFamily, FitOptions},
};

pub const PERMUTATIONS: usize = 99;

fn schema(dimensions: usize) -> FeatureSchema {
    FeatureSchema {
        id: "gail-elm-dataset-adversarial".into(),
        version: 1,
        names: (0..dimensions).map(|index| format!("f{index}")).collect(),
        units: vec!["unitless".into(); dimensions],
    }
}

fn options(seed: u64) -> FitOptions {
    FitOptions {
        task_id: "dataset_adversarial_validation".into(),
        family: AlgorithmFamily::Elm,
        seed,
        class_mapping: vec!["a".into(), "b".into()],
        target_names: vec!["set".into()],
        target_units: vec!["class".into()],
        fixture_only: false,
        ..FitOptions::default()
    }
}

/// Class-balanced weights so the minority set is not ignored.
fn weights(labels: &[usize]) -> Vec<f64> {
    let positives = labels.iter().filter(|label| **label == 1).count().max(1) as f64;
    let negatives = labels.iter().filter(|label| **label == 0).count().max(1) as f64;
    let n = labels.len() as f64;
    labels
        .iter()
        .map(|label| {
            if *label == 1 {
                n / (2.0 * positives)
            } else {
                n / (2.0 * negatives)
            }
        })
        .collect()
}

/// Fit on `train` rows and return scores (`P(b)` ordering) for `score` rows.
pub fn fit_and_score(
    train_x: &[Vec<f64>],
    train_y: &[bool],
    score_x: &[Vec<f64>],
    seed: u64,
) -> Option<Vec<f64>> {
    if train_x.is_empty() || score_x.is_empty() {
        return None;
    }
    let labels = train_y
        .iter()
        .map(|value| usize::from(*value))
        .collect::<Vec<_>>();
    if !labels.contains(&0) || !labels.contains(&1) {
        return None;
    }
    let dimensions = train_x[0].len();
    let artifact = ElmArtifact::fit_classifier(
        schema(dimensions),
        train_x,
        &labels,
        Some(&weights(&labels)),
        options(seed),
    )
    .ok()?;
    let raw = artifact.raw_predict(score_x).ok()?;
    Some(raw.iter().map(|scores| scores[1] - scores[0]).collect())
}

/// Out-of-fold AUC from two seeded folds.
pub fn cross_fitted_auc(x: &[Vec<f64>], y: &[bool], seed: u64) -> Option<f64> {
    if x.len() < 4 {
        return None;
    }
    let mut rng = SplitMix64::new(seed);
    let mut folds = (0..x.len()).map(|index| index % 2).collect::<Vec<_>>();
    rng.shuffle(&mut folds);
    let mut scores = vec![0.0; x.len()];
    for fold in 0..2 {
        let train = (0..x.len())
            .filter(|index| folds[*index] != fold)
            .collect::<Vec<_>>();
        let test = (0..x.len())
            .filter(|index| folds[*index] == fold)
            .collect::<Vec<_>>();
        let train_x = train
            .iter()
            .map(|index| x[*index].clone())
            .collect::<Vec<_>>();
        let train_y = train.iter().map(|index| y[*index]).collect::<Vec<_>>();
        let test_x = test
            .iter()
            .map(|index| x[*index].clone())
            .collect::<Vec<_>>();
        let fold_scores =
            fit_and_score(&train_x, &train_y, &test_x, seed.wrapping_add(fold as u64))?;
        // Each fold has its own scale; rank within fold keeps AUC pooled.
        let ranks = within_fold_ranks(&fold_scores);
        for (index, rank) in test.iter().zip(ranks) {
            scores[*index] = rank;
        }
    }
    auc(&scores, y)
}

fn within_fold_ranks(scores: &[f64]) -> Vec<f64> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| scores[*left].total_cmp(&scores[*right]));
    let mut ranks = vec![0.0; scores.len()];
    let n = scores.len().max(1) as f64;
    for (rank, index) in order.into_iter().enumerate() {
        ranks[index] = rank as f64 / n;
    }
    ranks
}

/// An AUC and its permutation null.
#[derive(Clone, Debug, Serialize)]
pub struct AucTest {
    pub auc: f64,
    pub null_q50: f64,
    pub null_q95: f64,
    pub null_max: f64,
    pub p_value: f64,
    pub permutations: usize,
    pub rows_a: usize,
    pub rows_b: usize,
    /// AUC above the null's 95 % quantile: the sets differ.
    pub differs: bool,
}

/// Can the ELM tell `a` rows from `b` rows?
pub fn two_sample_test(a: &[Vec<f64>], b: &[Vec<f64>], seed: u64) -> Option<AucTest> {
    if a.len() < 2 || b.len() < 2 {
        return None;
    }
    let x = a.iter().chain(b).cloned().collect::<Vec<_>>();
    let y = std::iter::repeat_n(false, a.len())
        .chain(std::iter::repeat_n(true, b.len()))
        .collect::<Vec<_>>();
    let observed = cross_fitted_auc(&x, &y, seed)?;
    let mut rng = SplitMix64::new(seed ^ 0x5eed);
    let mut null = Vec::with_capacity(PERMUTATIONS);
    let mut permuted = y.clone();
    for round in 0..PERMUTATIONS {
        rng.shuffle(&mut permuted);
        if let Some(value) =
            cross_fitted_auc(&x, &permuted, seed.wrapping_add(1_000 + round as u64))
        {
            null.push(value);
        }
    }
    let q95 = quantile(&null, 0.95)?;
    Some(AucTest {
        auc: observed,
        null_q50: quantile(&null, 0.5)?,
        null_q95: q95,
        null_max: null.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        p_value: permutation_p(observed, &null),
        permutations: null.len(),
        rows_a: a.len(),
        rows_b: b.len(),
        differs: observed > q95,
    })
}

/// Per-row propensity of belonging to `b` (fitted on all of `a` and `b`) for
/// `rows`, and the permutation-null 95 % quantile of that propensity: a row
/// above it looks like `b` more than chance allows.
pub fn propensity(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    rows: &[Vec<f64>],
    seed: u64,
) -> Option<(Vec<f64>, f64)> {
    if a.len() < 2 || b.len() < 2 || rows.is_empty() {
        return None;
    }
    let x = a.iter().chain(b).cloned().collect::<Vec<_>>();
    let y = std::iter::repeat_n(false, a.len())
        .chain(std::iter::repeat_n(true, b.len()))
        .collect::<Vec<_>>();
    // Calibrate the score scale: share of training `a` rows scoring below.
    let to_propensity = |scores_train: &[f64], scores_rows: &[f64]| {
        let mut reference = scores_train.to_vec();
        reference.sort_by(f64::total_cmp);
        scores_rows
            .iter()
            .map(|score| {
                reference.partition_point(|value| value < score) as f64
                    / reference.len().max(1) as f64
            })
            .collect::<Vec<_>>()
    };
    let all_rows = x.iter().chain(rows).cloned().collect::<Vec<_>>();
    let scores = fit_and_score(&x, &y, &all_rows, seed)?;
    let (train_scores, row_scores) = scores.split_at(x.len());
    let a_scores = train_scores[..a.len()].to_vec();
    let observed = to_propensity(&a_scores, row_scores);
    let mut rng = SplitMix64::new(seed ^ 0xbeef);
    let mut permuted = y.clone();
    let mut null = Vec::new();
    for round in 0..PERMUTATIONS {
        rng.shuffle(&mut permuted);
        let Some(scores) = fit_and_score(
            &x,
            &permuted,
            &all_rows,
            seed.wrapping_add(2_000 + round as u64),
        ) else {
            continue;
        };
        let (train_scores, row_scores) = scores.split_at(x.len());
        let reference = train_scores
            .iter()
            .zip(&permuted)
            .filter(|(_, label)| !**label)
            .map(|(score, _)| *score)
            .collect::<Vec<_>>();
        null.extend(to_propensity(&reference, row_scores));
    }
    Some((observed, quantile(&null, 0.95)?))
}

/// One feature's association with the realised label.
#[derive(Clone, Debug, Serialize)]
pub struct FeatureProbe {
    pub feature: String,
    pub auc: f64,
    pub flagged: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct LeakageProbe {
    pub label: String,
    pub rows: usize,
    pub positives: usize,
    /// 95 % quantile of the largest |AUC - 0.5| across features under label
    /// permutation (family-wise null).
    pub family_null_q95_abs_dev: f64,
    pub features: Vec<FeatureProbe>,
    pub flagged: Vec<String>,
}

/// Single-feature AUCs against the label, with a max-statistic null.
pub fn leakage_probe(
    x: &[Vec<f64>],
    label: &[bool],
    names: &[String],
    label_name: &str,
    seed: u64,
) -> Option<LeakageProbe> {
    if x.is_empty() || x.len() != label.len() {
        return None;
    }
    let dimensions = x[0].len();
    let columns = (0..dimensions)
        .map(|column| x.iter().map(|row| row[column]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let observed = columns
        .iter()
        .map(|column| auc(column, label))
        .collect::<Option<Vec<_>>>()?;
    let mut rng = SplitMix64::new(seed);
    let mut permuted = label.to_vec();
    let mut null_max = Vec::with_capacity(PERMUTATIONS);
    for _ in 0..PERMUTATIONS {
        rng.shuffle(&mut permuted);
        let largest = columns
            .iter()
            .filter_map(|column| auc(column, &permuted))
            .map(|value| (value - 0.5).abs())
            .fold(0.0, f64::max);
        null_max.push(largest);
    }
    let threshold = quantile(&null_max, 0.95)?;
    let features = observed
        .iter()
        .enumerate()
        .map(|(index, value)| FeatureProbe {
            feature: names
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("f{index}")),
            auc: *value,
            flagged: (value - 0.5).abs() > threshold,
        })
        .collect::<Vec<_>>();
    let flagged = features
        .iter()
        .filter(|feature| feature.flagged)
        .map(|feature| feature.feature.clone())
        .collect();
    Some(LeakageProbe {
        label: label_name.into(),
        rows: x.len(),
        positives: label.iter().filter(|value| **value).count(),
        family_null_q95_abs_dev: threshold,
        features,
        flagged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(count: usize, shift: f64, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = SplitMix64::new(seed);
        (0..count)
            .map(|_| {
                (0..3)
                    .map(|_| (rng.next_u64() % 10_000) as f64 / 10_000.0 + shift)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn identical_distributions_are_exchangeable_and_shifted_ones_differ() {
        let a = rows(120, 0.0, 1);
        let b = rows(120, 0.0, 2);
        let same = two_sample_test(&a, &b, 7).unwrap();
        assert!(!same.differs, "{same:?}");
        let c = rows(120, 0.6, 3);
        let shifted = two_sample_test(&a, &c, 7).unwrap();
        assert!(shifted.differs, "{shifted:?}");
        assert!(shifted.auc > 0.9);
    }

    #[test]
    fn a_leaking_feature_is_flagged() {
        let x = rows(200, 0.0, 4);
        let label = x.iter().map(|row| row[1] > 0.5).collect::<Vec<_>>();
        let names = vec!["a".to_string(), "leak".to_string(), "c".to_string()];
        let probe = leakage_probe(&x, &label, &names, "buy_clears_cost", 9).unwrap();
        assert_eq!(probe.flagged, vec!["leak".to_string()]);
    }
}
