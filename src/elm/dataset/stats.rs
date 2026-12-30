//! Small, deterministic statistics for the dataset builder.
//!
//! Every quantile level below is a stated statistical convention (95 %
//! intervals, one-sided α 0.05, power 0.8); none is tuned to the data.

use std::collections::BTreeMap;

/// One-sided α 0.05 normal quantile.
pub const Z_ALPHA_ONE_SIDED_05: f64 = 1.644_853_626_951_472_2;
/// Power 0.8 normal quantile.
pub const Z_POWER_08: f64 = 0.841_621_233_572_914_3;

/// SplitMix64: a fixed, documented PRNG so every resample and permutation
/// is reproducible from the seed alone.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let other = self.below(index + 1);
            values.swap(index, other);
        }
    }
}

pub fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// Sample standard deviation (n - 1).
pub fn sd(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = mean(values)?;
    let ss = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    Some((ss / (values.len() - 1) as f64).sqrt())
}

/// Linear-interpolated quantile of unsorted values.
pub fn quantile(values: &[f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    let weight = position - low as f64;
    Some(sorted[low] * (1.0 - weight) + sorted[high] * weight)
}

/// Area under the ROC curve (Mann-Whitney U with average ranks for ties).
/// `None` when either class is empty.
pub fn auc(scores: &[f64], positive: &[bool]) -> Option<f64> {
    let positives = positive.iter().filter(|value| **value).count();
    let negatives = positive.len() - positives;
    if positives == 0 || negatives == 0 || scores.len() != positive.len() {
        return None;
    }
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| scores[*left].total_cmp(&scores[*right]));
    let mut ranks = vec![0.0; scores.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && scores[order[end]] == scores[order[start]] {
            end += 1;
        }
        let rank = (start + end + 1) as f64 / 2.0;
        for index in &order[start..end] {
            ranks[*index] = rank;
        }
        start = end;
    }
    let rank_sum = ranks
        .iter()
        .zip(positive)
        .filter(|(_, positive)| **positive)
        .map(|(rank, _)| *rank)
        .sum::<f64>();
    let u = rank_sum - positives as f64 * (positives as f64 + 1.0) / 2.0;
    Some(u / (positives as f64 * negatives as f64))
}

/// Percentile 95 % bootstrap interval of the mean. With `groups`, whole
/// clusters are resampled (by symbol, by time block). `None` with fewer than
/// two clusters.
pub fn bootstrap_mean_ci<G: Ord + Clone>(
    values: &[f64],
    groups: Option<&[G]>,
    resamples: usize,
    rng: &mut SplitMix64,
) -> Option<(f64, f64)> {
    if values.is_empty() || resamples == 0 {
        return None;
    }
    let clusters: Vec<Vec<f64>> = match groups {
        None => values.iter().map(|value| vec![*value]).collect(),
        Some(groups) => {
            let mut by: BTreeMap<G, Vec<f64>> = BTreeMap::new();
            for (value, group) in values.iter().zip(groups) {
                by.entry(group.clone()).or_default().push(*value);
            }
            by.into_values().collect()
        }
    };
    if clusters.len() < 2 {
        return None;
    }
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let (mut sum, mut count) = (0.0, 0usize);
        for _ in 0..clusters.len() {
            let cluster = &clusters[rng.below(clusters.len())];
            sum += cluster.iter().sum::<f64>();
            count += cluster.len();
        }
        means.push(sum / count.max(1) as f64);
    }
    means.sort_by(f64::total_cmp);
    let low = means[(0.025 * resamples as f64) as usize];
    let high = means[((0.975 * resamples as f64) as usize)
        .saturating_sub(1)
        .min(resamples - 1)];
    Some((low, high))
}

/// Exact two-sided sign test p-value for `wins` against `losses`.
pub fn sign_test_two_sided(wins: usize, losses: usize) -> Option<f64> {
    let n = wins + losses;
    if n == 0 {
        return None;
    }
    let k = wins.min(losses);
    // log C(n, i) - n ln 2, summed in a numerically safe way.
    let ln2 = std::f64::consts::LN_2;
    let mut log_c = 0.0f64; // ln C(n, 0)
    let mut tail = 0.0f64;
    for i in 0..=k {
        if i > 0 {
            log_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        tail += (log_c - n as f64 * ln2).exp();
    }
    Some((2.0 * tail).min(1.0))
}

/// Rows needed for a one-sided paired test at α 0.05 and power 0.8 to detect
/// a per-row mean `delta` given per-row standard deviation `sigma`.
pub fn power_rows(sigma: f64, delta: f64) -> Option<usize> {
    if !(sigma.is_finite() && delta.is_finite()) || delta <= 0.0 || sigma <= 0.0 {
        return None;
    }
    let z = Z_ALPHA_ONE_SIDED_05 + Z_POWER_08;
    Some((z * z * sigma * sigma / (delta * delta)).ceil() as usize)
}

/// Empirical permutation p-value: (1 + #null ≥ observed) / (1 + #null).
pub fn permutation_p(observed: f64, null: &[f64]) -> f64 {
    let exceed = null.iter().filter(|value| **value >= observed).count();
    (1 + exceed) as f64 / (1 + null.len()) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_handles_ties_and_perfect_order() {
        assert_eq!(
            auc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]),
            Some(1.0)
        );
        assert_eq!(
            auc(&[0.5, 0.5, 0.5, 0.5], &[false, true, false, true]),
            Some(0.5)
        );
        assert_eq!(
            auc(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true]),
            Some(0.0)
        );
        assert_eq!(auc(&[0.1], &[true]), None);
    }

    #[test]
    fn sign_test_matches_known_values() {
        // 10 wins, 0 losses: 2 / 1024.
        assert!((sign_test_two_sided(10, 0).unwrap() - 2.0 / 1024.0).abs() < 1e-12);
        assert_eq!(sign_test_two_sided(5, 5), Some(1.0));
    }

    #[test]
    fn power_rows_matches_the_trainer_example() {
        // sigma 80.6 bps, delta 10 bps -> 402 rows (trainer's 30 Dec figure).
        assert_eq!(power_rows(80.6, 10.0), Some(402));
        assert_eq!(power_rows(80.6, 0.0), None);
    }

    #[test]
    fn bootstrap_is_reproducible() {
        let values = (0..50).map(|value| value as f64).collect::<Vec<_>>();
        let a = bootstrap_mean_ci::<u8>(&values, None, 500, &mut SplitMix64::new(7)).unwrap();
        let b = bootstrap_mean_ci::<u8>(&values, None, 500, &mut SplitMix64::new(7)).unwrap();
        assert_eq!(a, b);
        assert!(a.0 < 24.5 && a.1 > 24.5);
    }
}
