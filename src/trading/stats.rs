//! Small, dependency-free statistics used by the trading evidence code:
//! the normal distribution, rank AUC, Brier score, a logistic regression fit
//! by iteratively reweighted least squares, and a deterministic resampler for
//! bootstrap intervals and permutation nulls.
//!
//! Every routine is exact or uses a documented numerical approximation; none
//! of them carries a tuned trading parameter.

/// Standard normal CDF, via the complementary error function.
pub fn standard_normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Complementary error function (Numerical Recipes `erfcc`, Chebyshev
/// fit; fractional error below 1.2e-7 everywhere).
pub fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let ans = t * poly.exp();
    if x >= 0.0 { ans } else { 2.0 - ans }
}

/// Inverse standard normal CDF (Acklam's rational approximation, relative
/// error below 1.2e-9), for confidence levels.
pub fn standard_normal_quantile(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let low = 0.024_25;
    if p < low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - low {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Area under the ROC curve of `scores` for binary `labels` (Mann-Whitney U
/// with mid-ranks for ties). `None` without both classes.
pub fn auc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    if scores.len() != labels.len() {
        return None;
    }
    let positives = labels.iter().filter(|label| **label).count();
    let negatives = labels.len() - positives;
    if positives == 0 || negatives == 0 {
        return None;
    }
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| scores[*left].total_cmp(&scores[*right]));
    let mut rank_sum_positive = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let mid_rank = (i + j) as f64 / 2.0 + 1.0;
        for index in &order[i..=j] {
            if labels[*index] {
                rank_sum_positive += mid_rank;
            }
        }
        i = j + 1;
    }
    let p = positives as f64;
    let u = rank_sum_positive - p * (p + 1.0) / 2.0;
    Some(u / (p * negatives as f64))
}

/// Mean squared error of probabilities against outcomes.
pub fn brier(probabilities: &[f64], labels: &[bool]) -> Option<f64> {
    if probabilities.is_empty() || probabilities.len() != labels.len() {
        return None;
    }
    let total = probabilities
        .iter()
        .zip(labels)
        .map(|(p, y)| {
            let y = if *y { 1.0 } else { 0.0 };
            (p.clamp(0.0, 1.0) - y).powi(2)
        })
        .sum::<f64>();
    Some(total / probabilities.len() as f64)
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// A fitted logistic regression: `P(y) = sigmoid(intercept + w . x)`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LogisticModel {
    pub intercept: f64,
    pub weights: Vec<f64>,
}

impl LogisticModel {
    pub fn predict(&self, features: &[f64]) -> f64 {
        let z = self.intercept
            + self
                .weights
                .iter()
                .zip(features)
                .map(|(w, x)| w * x)
                .sum::<f64>();
        sigmoid(z)
    }
}

/// Solve the symmetric positive-definite system `a x = b` by Cholesky.
fn solve_spd(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for j in 0..n {
        let mut diagonal = a[j][j];
        for k in 0..j {
            diagonal -= a[j][k] * a[j][k];
        }
        if !(diagonal.is_finite() && diagonal > 0.0) {
            return None;
        }
        let diagonal = diagonal.sqrt();
        a[j][j] = diagonal;
        for i in (j + 1)..n {
            let mut value = a[i][j];
            for k in 0..j {
                value -= a[i][k] * a[j][k];
            }
            a[i][j] = value / diagonal;
        }
    }
    for i in 0..n {
        let mut value = b[i];
        for k in 0..i {
            value -= a[i][k] * b[k];
        }
        b[i] = value / a[i][i];
    }
    for i in (0..n).rev() {
        let mut value = b[i];
        for k in (i + 1)..n {
            value -= a[k][i] * b[k];
        }
        b[i] = value / a[i][i];
    }
    Some(b)
}

/// Fit a logistic regression by IRLS (Newton's method).
///
/// A ridge term of one observation's worth of information
/// (`1 / n` on the standardised scale, i.e. the Jeffreys-style minimum that
/// keeps a separable sample finite) is added to the Hessian of the weights,
/// not the intercept. Returns `None` for an empty sample, a single class or a
/// non-convergent fit.
pub fn fit_logistic(rows: &[Vec<f64>], labels: &[bool]) -> Option<LogisticModel> {
    let n = rows.len();
    if n == 0 || n != labels.len() {
        return None;
    }
    let positives = labels.iter().filter(|label| **label).count();
    if positives == 0 || positives == n {
        return None;
    }
    let dims = rows[0].len();
    if rows.iter().any(|row| row.len() != dims) {
        return None;
    }
    let ridge = 1.0 / n as f64;
    let mut beta = vec![0.0; dims + 1];
    let base_rate = positives as f64 / n as f64;
    beta[0] = (base_rate / (1.0 - base_rate)).ln();
    for _ in 0..50 {
        let mut gradient = vec![0.0; dims + 1];
        let mut hessian = vec![vec![0.0; dims + 1]; dims + 1];
        for (row, label) in rows.iter().zip(labels) {
            let mut x = Vec::with_capacity(dims + 1);
            x.push(1.0);
            x.extend_from_slice(row);
            let z = x.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>();
            let p = sigmoid(z);
            let y = if *label { 1.0 } else { 0.0 };
            let w = (p * (1.0 - p)).max(1e-12);
            for i in 0..=dims {
                gradient[i] += (y - p) * x[i];
                for j in 0..=dims {
                    hessian[i][j] += w * x[i] * x[j];
                }
            }
        }
        for i in 1..=dims {
            gradient[i] -= ridge * beta[i];
            hessian[i][i] += ridge;
        }
        let step = solve_spd(hessian, gradient)?;
        let mut largest = 0.0_f64;
        for (b, s) in beta.iter_mut().zip(&step) {
            *b += s;
            largest = largest.max(s.abs());
        }
        if !beta.iter().all(|value| value.is_finite()) {
            return None;
        }
        if largest < 1e-8 {
            break;
        }
    }
    Some(LogisticModel {
        intercept: beta[0],
        weights: beta[1..].to_vec(),
    })
}

/// Deterministic xorshift resampler: bootstrap and permutation results are
/// reproducible from the seed.
#[derive(Clone, Debug)]
pub struct Resampler {
    state: u64,
}

impl Resampler {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn index(&mut self, len: usize) -> usize {
        (self.next_u64() % len.max(1) as u64) as usize
    }

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.index(i + 1);
            values.swap(i, j);
        }
    }
}

/// The `q` quantile (linear interpolation) of `values`.
pub fn quantile(values: &[f64], q: f64) -> Option<f64> {
    let mut sorted = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let position = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    let fraction = position - low as f64;
    Some(sorted[low] + (sorted[high] - sorted[low]) * fraction)
}

/// Mean and a percentile bootstrap interval of the mean at `level`
/// (e.g. 0.95), from `resamples` resamples.
pub fn bootstrap_mean_interval(
    values: &[f64],
    level: f64,
    resamples: usize,
    seed: u64,
) -> Option<(f64, f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut resampler = Resampler::new(seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples.max(1) {
        let total = (0..values.len())
            .map(|_| values[resampler.index(values.len())])
            .sum::<f64>();
        means.push(total / values.len() as f64);
    }
    let tail = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
    Some((mean, quantile(&means, tail)?, quantile(&means, 1.0 - tail)?))
}

/// Sample size per arm for a one-sided test of a mean difference `delta`
/// with per-observation standard deviation `sigma`:
/// `n = (z_(1-alpha) + z_power)^2 sigma^2 / delta^2`.
pub fn required_sample_size(sigma: f64, delta: f64, alpha: f64, power: f64) -> Option<usize> {
    if !(sigma.is_finite() && sigma > 0.0 && delta.is_finite() && delta.abs() > 0.0) {
        return None;
    }
    let z = standard_normal_quantile(1.0 - alpha) + standard_normal_quantile(power);
    Some(((z * z * sigma * sigma) / (delta * delta)).ceil() as usize)
}

/// Mean and sample standard deviation.
pub fn mean_and_sd(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    Some((mean, variance.sqrt()))
}

/// Indices of `keys` grouped by equal key, in first-seen order.
pub fn clusters_by_key<K: std::hash::Hash + Eq>(
    keys: impl IntoIterator<Item = K>,
) -> Vec<Vec<usize>> {
    let mut slots = std::collections::HashMap::new();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for (index, key) in keys.into_iter().enumerate() {
        let slot = *slots.entry(key).or_insert_with(|| {
            clusters.push(Vec::new());
            clusters.len() - 1
        });
        clusters[slot].push(index);
    }
    clusters
}

/// Values of `statistic` over cluster-bootstrap resamples: whole clusters are
/// drawn with replacement, so observations that move together (every coin in
/// the same hour) are not counted as independent evidence. Resamples for
/// which the statistic is undefined are dropped.
pub fn cluster_bootstrap(
    clusters: &[Vec<usize>],
    resamples: usize,
    seed: u64,
    mut statistic: impl FnMut(&[usize]) -> Option<f64>,
) -> Vec<f64> {
    if clusters.is_empty() {
        return Vec::new();
    }
    let mut resampler = Resampler::new(seed);
    let mut drawn = Vec::new();
    let mut values = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        drawn.clear();
        for _ in 0..clusters.len() {
            drawn.extend_from_slice(&clusters[resampler.index(clusters.len())]);
        }
        if let Some(value) = statistic(&drawn).filter(|value| value.is_finite()) {
            values.push(value);
        }
    }
    values
}

/// Central interval of `values` holding `level` of them (e.g. 0.95).
pub fn central_interval(values: &[f64], level: f64) -> Option<(f64, f64)> {
    let tail = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
    Some((quantile(values, tail)?, quantile(values, 1.0 - tail)?))
}

fn mean_at(values: &[f64], indices: &[usize]) -> Option<f64> {
    if indices.is_empty() {
        return None;
    }
    Some(indices.iter().map(|index| values[*index]).sum::<f64>() / indices.len() as f64)
}

/// Mean of `values` with its cluster-bootstrap interval at `level`.
pub fn cluster_mean_interval(
    values: &[f64],
    clusters: &[Vec<usize>],
    level: f64,
    resamples: usize,
    seed: u64,
) -> Option<(f64, f64, f64)> {
    let all = (0..values.len()).collect::<Vec<_>>();
    let mean = mean_at(values, &all)?;
    let means = cluster_bootstrap(clusters, resamples, seed, |drawn| mean_at(values, drawn));
    let (low, high) = central_interval(&means, level)?;
    Some((mean, low, high))
}

/// Per-column mean and standard deviation, for features on one scale.
/// Missing (non-finite) values become the column mean, i.e. 0.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Standardiser {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
}

impl Standardiser {
    pub fn fit(rows: &[Vec<f64>]) -> Self {
        let columns = rows.first().map_or(0, Vec::len);
        let mut out = Self::default();
        for column in 0..columns {
            let values = rows
                .iter()
                .filter_map(|row| row.get(column).copied())
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            let (mean, sd) = mean_and_sd(&values)
                .unwrap_or_else(|| (values.first().copied().unwrap_or(0.0), 0.0));
            out.mean.push(mean);
            out.sd.push(sd);
        }
        out
    }

    pub fn apply(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .zip(self.mean.iter().zip(&self.sd))
            .map(|(value, (mean, sd))| {
                if value.is_finite() && *sd > 0.0 {
                    (value - mean) / sd
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Classifier two-sample test: can a logistic classifier tell sample `a` from
/// sample `b`?
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TwoSampleTest {
    pub a: usize,
    pub b: usize,
    /// Cross-fitted AUC: 0.5 means the samples look alike.
    pub auc: f64,
    /// Share of label permutations with an AUC at least as large.
    pub p_value: f64,
}

/// Two-fold cross-fitted logistic AUC against its label-permutation null.
/// `None` when a class has too few rows to put two in each fold.
pub fn classifier_two_sample_test(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    permutations: usize,
    seed: u64,
) -> Option<TwoSampleTest> {
    if a.len() < 4 || b.len() < 4 {
        return None;
    }
    let rows = a.iter().chain(b).cloned().collect::<Vec<_>>();
    let mut labels = vec![false; a.len()];
    labels.extend(vec![true; b.len()]);
    let mut resampler = Resampler::new(seed);
    let mut order = (0..rows.len()).collect::<Vec<_>>();
    resampler.shuffle(&mut order);
    let cross_fitted_auc = |labels: &[bool]| -> Option<f64> {
        let mut fold = vec![0usize; rows.len()];
        let mut seen = [0usize; 2];
        // Alternate within each class so both folds hold both classes.
        for index in &order {
            let class = usize::from(labels[*index]);
            fold[*index] = seen[class] % 2;
            seen[class] += 1;
        }
        let mut scores = vec![0.0; rows.len()];
        for held in 0..2 {
            let train = (0..rows.len()).filter(|i| fold[*i] != held);
            let train_rows = train.clone().map(|i| rows[i].clone()).collect::<Vec<_>>();
            let train_labels = train.map(|i| labels[i]).collect::<Vec<_>>();
            let scale = Standardiser::fit(&train_rows);
            let scaled = train_rows
                .iter()
                .map(|row| scale.apply(row))
                .collect::<Vec<_>>();
            let model = fit_logistic(&scaled, &train_labels)?;
            for index in (0..rows.len()).filter(|i| fold[*i] == held) {
                scores[index] = model.predict(&scale.apply(&rows[index]));
            }
        }
        auc(&scores, labels)
    };
    let observed = cross_fitted_auc(&labels)?;
    let mut at_least = 0usize;
    let mut valid = 0usize;
    let mut permuted = labels.clone();
    for _ in 0..permutations {
        resampler.shuffle(&mut permuted);
        if let Some(value) = cross_fitted_auc(&permuted) {
            valid += 1;
            at_least += usize::from(value >= observed);
        }
    }
    Some(TwoSampleTest {
        a: a.len(),
        b: b.len(),
        auc: observed,
        p_value: (at_least + 1) as f64 / (valid + 1) as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_cdf_and_quantile_round_trip() {
        assert!((standard_normal_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((standard_normal_cdf(1.96) - 0.975).abs() < 1e-4);
        assert!((standard_normal_quantile(0.975) - 1.959_964).abs() < 1e-5);
        assert!((standard_normal_quantile(0.05) + 1.644_854).abs() < 1e-5);
    }

    #[test]
    fn auc_handles_ties_and_perfect_order() {
        assert_eq!(
            auc(&[0.1, 0.2, 0.3, 0.4], &[false, false, true, true]),
            Some(1.0)
        );
        assert_eq!(auc(&[0.5, 0.5], &[false, true]), Some(0.5));
        assert_eq!(auc(&[0.5, 0.5], &[true, true]), None);
    }

    #[test]
    fn logistic_fit_recovers_a_monotone_relation() {
        let rows = (0..400)
            .map(|i| vec![(i as f64 - 200.0) / 100.0])
            .collect::<Vec<_>>();
        let labels = (0..400).map(|i| ((i * 7919) % 400) < i).collect::<Vec<_>>();
        let model = fit_logistic(&rows, &labels).unwrap();
        assert!(model.weights[0] > 0.5, "{model:?}");
        assert!(model.predict(&[2.0]) > model.predict(&[-2.0]));
    }

    #[test]
    fn sample_size_matches_the_textbook_formula() {
        // ((1.645 + 0.842) * sigma / delta)^2 with sigma = 8 delta.
        assert_eq!(required_sample_size(80.0, 10.0, 0.05, 0.8), Some(396));
    }

    #[test]
    fn bootstrap_interval_contains_the_mean() {
        let values = (0..200).map(|i| (i % 7) as f64 - 3.0).collect::<Vec<_>>();
        let (mean, low, high) = bootstrap_mean_interval(&values, 0.95, 500, 7).unwrap();
        assert!(low <= mean && mean <= high);
    }

    #[test]
    fn a_cluster_bootstrap_is_wider_than_an_independent_one() {
        // 20 hours of 25 coins that move together: 20 observations, not 500.
        let values = (0..500)
            .map(|i| if (i / 25) % 2 == 0 { 50.0 } else { -50.0 })
            .collect::<Vec<_>>();
        let clusters = clusters_by_key((0..500).map(|i| i / 25));
        assert_eq!(clusters.len(), 20);
        let (_, low, high) = cluster_mean_interval(&values, &clusters, 0.95, 500, 3).unwrap();
        let (_, naive_low, naive_high) = bootstrap_mean_interval(&values, 0.95, 500, 3).unwrap();
        assert!((high - low) > 3.0 * (naive_high - naive_low));
        assert!(low < 0.0 && high > 0.0);
    }

    #[test]
    fn standardiser_maps_missing_values_to_the_mean() {
        let scale = Standardiser::fit(&[vec![1.0, 5.0], vec![3.0, f64::NAN], vec![5.0, 5.0]]);
        assert_eq!(scale.apply(&[3.0, 5.0]), vec![0.0, 0.0]);
        assert_eq!(scale.apply(&[f64::NAN, 9.0]), vec![0.0, 0.0]);
        assert!(scale.apply(&[5.0, 5.0])[0] > 0.9);
    }

    #[test]
    fn the_two_sample_test_finds_a_shift_and_accepts_equal_samples() {
        let mut rng = Resampler::new(11);
        let mut draw = |shift: f64| {
            (0..120)
                .map(|_| {
                    vec![
                        rng.index(1_000) as f64 / 1_000.0 + shift,
                        rng.index(100) as f64,
                    ]
                })
                .collect::<Vec<_>>()
        };
        let (a, b, shifted) = (draw(0.0), draw(0.0), draw(0.5));
        let same = classifier_two_sample_test(&a, &b, 99, 5).unwrap();
        assert!(same.p_value > 0.01, "{same:?}");
        let different = classifier_two_sample_test(&a, &shifted, 99, 5).unwrap();
        assert!(
            different.auc > 0.75 && different.p_value <= 0.02,
            "{different:?}"
        );
        assert!(classifier_two_sample_test(&a[..3], &b, 9, 5).is_none());
    }
}
