//! Slippage per side fitted from Gail's realised fills.
//!
//! The pre-trade economics gate assumes `estimated_slippage_bps` per side.
//! That figure is a configuration value, not a measurement. This module
//! measures it: for every fill whose venue price is known just before the
//! fill, the cost per side is how much worse the fill price was than that
//! reference price (a buy paying more, a sell receiving less), in basis
//! points.
//!
//! Estimates pool partially across pairs on the same venue. A pair's own mean
//! is shrunk towards its venue mean in proportion to how much pair means
//! really differ on that venue (the method-of-moments between-pair variance)
//! against the noise in the pair's own fills. With no measurable difference
//! between pairs the venue mean is used; with no fills on a venue the
//! configured value is returned, labelled `bootstrap`, so a caller can always
//! tell a measurement from an assumption.
//!
//! Uncertainty is a normal-approximation 95 % interval of the estimate
//! (`Z_95` is the stated convention, not a tuned value).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::state::{ExecutedTrade, TradeAction};

/// Two-sided 95 % normal quantile: a statistical convention.
const Z_95: f64 = 1.959_963_984_540_054;

/// Which side of the book a fill took.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillSide {
    Buy,
    Sell,
}

impl FillSide {
    fn cost_sign(self) -> f64 {
        match self {
            Self::Buy => 1.0,
            Self::Sell => -1.0,
        }
    }
}

/// One realised fill with the venue price observed just before it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FillObservation {
    pub ts: f64,
    pub exchange: String,
    pub symbol: String,
    pub side: FillSide,
    pub fill_price: f64,
    pub reference_price: f64,
    /// Seconds between the reference observation and the fill.
    pub reference_age_seconds: f64,
}

impl FillObservation {
    /// Cost per side in basis points: positive when the fill was worse than
    /// the reference price.
    pub fn slippage_bps(&self) -> Option<f64> {
        if !(self.fill_price.is_finite()
            && self.reference_price.is_finite()
            && self.fill_price > 0.0
            && self.reference_price > 0.0)
        {
            return None;
        }
        let value = self.side.cost_sign() * (self.fill_price / self.reference_price - 1.0) * 1e4;
        value.is_finite().then_some(value)
    }
}

/// Where an estimate came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlippageSource {
    /// Measured from fills.
    Fitted,
    /// No fills: the configured value, used until fills exist.
    Bootstrap,
}

/// The pooling level an estimate rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlippageLevel {
    /// The pair's own fills, partially pooled with its venue.
    Pair,
    /// The venue's fills (the pair has none, or pairs do not differ).
    Venue,
    /// No fills on the venue.
    Config,
}

/// Slippage per side for one venue and pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlippageEstimate {
    pub bps_per_side: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    /// Fills the estimate rests on (pair fills at `pair`, venue fills at
    /// `venue`, 0 for `bootstrap`).
    pub n: usize,
    pub source: SlippageSource,
    pub level: SlippageLevel,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Moments {
    n: usize,
    mean: f64,
    /// Sum of squared deviations from the mean.
    m2: f64,
}

impl Moments {
    fn push(&mut self, value: f64) {
        self.n += 1;
        let delta = value - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn sample_variance(&self) -> Option<f64> {
        (self.n >= 2).then(|| self.m2 / (self.n - 1) as f64)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct VenueFit {
    all: Moments,
    pairs: BTreeMap<String, Moments>,
    /// Pooled within-pair variance of one fill.
    within_variance: Option<f64>,
    /// Method-of-moments variance of the true pair means about the venue
    /// mean; 0 when pair means differ no more than their noise explains.
    between_variance: f64,
}

/// Fitted slippage for every venue and pair with fills.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SlippageModel {
    bootstrap_bps_per_side: f64,
    venues: BTreeMap<String, VenueFit>,
    observations: usize,
}

fn venue_key(exchange: &str) -> String {
    exchange.trim().to_ascii_lowercase()
}

fn pair_key(symbol: &str) -> String {
    symbol.trim().to_ascii_uppercase().replace(['-', '_'], "/")
}

impl SlippageModel {
    /// Fit from fills. `bootstrap_bps_per_side` (the configured slippage) is
    /// returned, labelled as such, for venues without fills.
    pub fn fit(observations: &[FillObservation], bootstrap_bps_per_side: f64) -> Self {
        let mut venues: BTreeMap<String, VenueFit> = BTreeMap::new();
        let mut used = 0;
        for observation in observations {
            let Some(value) = observation.slippage_bps() else {
                continue;
            };
            used += 1;
            let venue = venues.entry(venue_key(&observation.exchange)).or_default();
            venue.all.push(value);
            venue
                .pairs
                .entry(pair_key(&observation.symbol))
                .or_default()
                .push(value);
        }
        for venue in venues.values_mut() {
            // Pooled within-pair variance from pairs with at least two fills.
            let (ss, dof) = venue
                .pairs
                .values()
                .filter(|pair| pair.n >= 2)
                .fold((0.0, 0usize), |(ss, dof), pair| {
                    (ss + pair.m2, dof + pair.n - 1)
                });
            venue.within_variance = (dof > 0)
                .then(|| ss / dof as f64)
                .or_else(|| venue.all.sample_variance());
            // Between-pair variance (method of moments): the spread of pair
            // means beyond what each pair's own noise explains.
            venue.between_variance = match venue.within_variance {
                Some(within) if venue.pairs.len() >= 2 => {
                    let k = venue.pairs.len() as f64;
                    let grand = venue.all.mean;
                    let spread = venue
                        .pairs
                        .values()
                        .map(|pair| (pair.mean - grand).powi(2))
                        .sum::<f64>()
                        / (k - 1.0);
                    let noise = venue
                        .pairs
                        .values()
                        .map(|pair| within / pair.n as f64)
                        .sum::<f64>()
                        / k;
                    (spread - noise).max(0.0)
                }
                _ => 0.0,
            };
        }
        Self {
            bootstrap_bps_per_side: bootstrap_bps_per_side.max(0.0),
            venues,
            observations: used,
        }
    }

    /// Fills the model was fitted on.
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// The configured value returned for venues without fills.
    pub fn bootstrap_bps_per_side(&self) -> f64 {
        self.bootstrap_bps_per_side
    }

    /// Slippage per side for `venue` and `pair`.
    pub fn estimate(&self, venue: &str, pair: &str) -> SlippageEstimate {
        // One fill gives no spread to judge it by: below two fills a venue
        // is still on the configured value.
        let Some(fit) = self
            .venues
            .get(&venue_key(venue))
            .filter(|fit| fit.all.n >= 2)
        else {
            return self.bootstrap();
        };
        let venue_variance = fit.within_variance.unwrap_or(0.0);
        let between = fit.between_variance.max(0.0);
        // Fills vary within pairs and between them.
        let venue_se = ((venue_variance + between) / fit.all.n as f64).sqrt();
        let venue_estimate = |n: usize| interval(fit.all.mean, venue_se, n, SlippageLevel::Venue);
        let Some(pair_fit) = fit.pairs.get(&pair_key(pair)) else {
            // A pair without fills: its own mean lies anywhere the venue's
            // pairs spread, around the venue mean.
            let se = (venue_se * venue_se + between).sqrt();
            return interval(fit.all.mean, se, fit.all.n, SlippageLevel::Venue);
        };
        if fit.between_variance <= 0.0 || fit.within_variance.is_none() {
            // Pairs on this venue do not differ measurably: the venue mean is
            // the better estimate for every pair.
            return venue_estimate(fit.all.n);
        }
        let within = venue_variance;
        let precision_pair = pair_fit.n as f64 / within.max(f64::MIN_POSITIVE);
        let precision_prior = 1.0 / fit.between_variance;
        let total = precision_pair + precision_prior;
        let mean = (precision_pair * pair_fit.mean + precision_prior * fit.all.mean) / total;
        interval(mean, (1.0 / total).sqrt(), pair_fit.n, SlippageLevel::Pair)
    }

    fn bootstrap(&self) -> SlippageEstimate {
        SlippageEstimate {
            bps_per_side: self.bootstrap_bps_per_side,
            ci_low: self.bootstrap_bps_per_side,
            ci_high: self.bootstrap_bps_per_side,
            n: 0,
            source: SlippageSource::Bootstrap,
            level: SlippageLevel::Config,
        }
    }

    /// Per-venue summary for manifests and status.
    pub fn summary(&self) -> BTreeMap<String, VenueSlippageSummary> {
        self.venues
            .iter()
            .map(|(venue, fit)| {
                let estimate = self.estimate(venue, "\u{0}");
                (
                    venue.clone(),
                    VenueSlippageSummary {
                        fills: fit.all.n,
                        pairs: fit.pairs.len(),
                        venue_estimate: estimate,
                        within_pair_sd_bps: fit.within_variance.map(f64::sqrt),
                        between_pair_sd_bps: fit.between_variance.sqrt(),
                    },
                )
            })
            .collect()
    }
}

/// Venue-level fit summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VenueSlippageSummary {
    pub fills: usize,
    pub pairs: usize,
    /// The estimate for a pair of this venue without fills of its own.
    pub venue_estimate: SlippageEstimate,
    pub within_pair_sd_bps: Option<f64>,
    pub between_pair_sd_bps: f64,
}

fn interval(mean: f64, se: f64, n: usize, level: SlippageLevel) -> SlippageEstimate {
    let se = if se.is_finite() { se } else { 0.0 };
    SlippageEstimate {
        bps_per_side: mean,
        ci_low: mean - Z_95 * se,
        ci_high: mean + Z_95 * se,
        n,
        source: SlippageSource::Fitted,
        level,
    }
}

/// Fill observations from Gail's fill ledger. `reference(exchange, symbol,
/// ts)` returns the venue price observed at or before `ts` and its time.
/// Fills whose reference is older than `max_reference_age_seconds` are left
/// out: the venue moved since, so the gap is not slippage.
pub fn fill_observations<F>(
    trades: &[ExecutedTrade],
    reference: F,
    max_reference_age_seconds: f64,
) -> Vec<FillObservation>
where
    F: Fn(&str, &str, f64) -> Option<(f64, f64)>,
{
    trades
        .iter()
        .filter_map(|trade| {
            let side = match trade.action {
                TradeAction::Buy | TradeAction::StrongBuy => FillSide::Buy,
                TradeAction::Sell | TradeAction::StrongSell => FillSide::Sell,
                TradeAction::Hold | TradeAction::Cancel => return None,
            };
            let fill_price = trade
                .price
                .filter(|price| price.is_finite() && *price > 0.0)?;
            let (reference_price, reference_ts) =
                reference(&trade.exchange, &trade.symbol, trade.ts)?;
            let age = trade.ts - reference_ts;
            if !(age.is_finite() && (0.0..=max_reference_age_seconds).contains(&age)) {
                return None;
            }
            Some(FillObservation {
                ts: trade.ts,
                exchange: venue_key(&trade.exchange),
                symbol: pair_key(&trade.symbol),
                side,
                fill_price,
                reference_price,
                reference_age_seconds: age,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(
        exchange: &str,
        symbol: &str,
        side: FillSide,
        fill: f64,
        reference: f64,
    ) -> FillObservation {
        FillObservation {
            ts: 1.0,
            exchange: exchange.into(),
            symbol: symbol.into(),
            side,
            fill_price: fill,
            reference_price: reference,
            reference_age_seconds: 0.0,
        }
    }

    #[test]
    fn cost_sign_follows_the_side() {
        assert!(
            (fill("x", "A/USDT", FillSide::Buy, 100.1, 100.0)
                .slippage_bps()
                .unwrap()
                - 10.0)
                .abs()
                < 1e-9
        );
        assert!(
            (fill("x", "A/USDT", FillSide::Sell, 99.9, 100.0)
                .slippage_bps()
                .unwrap()
                - 10.0)
                .abs()
                < 1e-9
        );
        assert!(
            fill("x", "A/USDT", FillSide::Sell, 100.1, 100.0)
                .slippage_bps()
                .unwrap()
                < 0.0
        );
    }

    #[test]
    fn venue_without_fills_is_a_labelled_bootstrap() {
        let model = SlippageModel::fit(&[], 5.0);
        let estimate = model.estimate("bitget", "BTC/USDT");
        assert_eq!(estimate.source, SlippageSource::Bootstrap);
        assert_eq!(estimate.level, SlippageLevel::Config);
        assert_eq!(estimate.bps_per_side, 5.0);
        assert_eq!(estimate.n, 0);
    }

    #[test]
    fn identical_pairs_use_the_venue_mean() {
        let mut fills = Vec::new();
        for (index, symbol) in ["A/USDT", "B/USDT"].iter().enumerate() {
            for step in 0..20 {
                let noise = if (step + index) % 2 == 0 { 1.0 } else { -1.0 };
                fills.push(fill(
                    "bitget",
                    symbol,
                    FillSide::Buy,
                    100.0 * (1.0 + (8.0 + noise) / 1e4),
                    100.0,
                ));
            }
        }
        let model = SlippageModel::fit(&fills, 5.0);
        let estimate = model.estimate("bitget", "A/USDT");
        assert_eq!(estimate.source, SlippageSource::Fitted);
        assert_eq!(estimate.level, SlippageLevel::Venue);
        assert!((estimate.bps_per_side - 8.0).abs() < 1e-6);
        assert!(estimate.ci_low < 8.0 && estimate.ci_high > 8.0);
        // A pair with no fills on a measured venue gets the venue figure.
        let unseen = model.estimate("bitget", "C/USDT");
        assert_eq!(unseen.level, SlippageLevel::Venue);
    }

    #[test]
    fn distinct_pairs_shrink_towards_the_venue() {
        let mut fills = Vec::new();
        for step in 0..30 {
            let noise = if step % 2 == 0 { 0.5 } else { -0.5 };
            fills.push(fill(
                "binance",
                "THIN/USDT",
                FillSide::Buy,
                100.0 * (1.0 + (40.0 + noise) / 1e4),
                100.0,
            ));
            fills.push(fill(
                "binance",
                "DEEP/USDT",
                FillSide::Buy,
                100.0 * (1.0 + (2.0 + noise) / 1e4),
                100.0,
            ));
            fills.push(fill(
                "binance",
                "MID/USDT",
                FillSide::Buy,
                100.0 * (1.0 + (10.0 + noise) / 1e4),
                100.0,
            ));
        }
        let model = SlippageModel::fit(&fills, 5.0);
        let thin = model.estimate("binance", "THIN/USDT");
        assert_eq!(thin.level, SlippageLevel::Pair);
        assert!(thin.bps_per_side > 30.0 && thin.bps_per_side <= 40.0 + 1e-9);
        let deep = model.estimate("binance", "deep-usdt");
        assert!(deep.bps_per_side < 5.0);
        // A pair without fills carries the spread between pairs.
        let unseen = model.estimate("binance", "NEW/USDT");
        assert_eq!(unseen.level, SlippageLevel::Venue);
        assert!(unseen.ci_high - unseen.ci_low > 2.0 * 1.959_963_984_540_054 * 10.0);
        assert_eq!(model.observations(), 90);
    }

    #[test]
    fn stale_references_are_not_slippage() {
        let trade = |ts: f64| ExecutedTrade {
            ts,
            exchange: "Bitget".into(),
            symbol: "ZEC/USDT".into(),
            action: TradeAction::Buy,
            amount_usd: 12.0,
            price: Some(101.0),
            order_id: None,
            confidence: 0.0,
            rationale: String::new(),
            ai_votes: serde_json::Value::Null,
            fuzzy_confidence: 0.0,
            ai_confidence: 0.0,
            source: Default::default(),
            regime_overlay: None,
            strategy: None,
        };
        let observations = fill_observations(
            &[trade(1_000.0), trade(5_000.0)],
            |_, _, ts| Some((100.0, ts.min(1_000.0) - 10.0)),
            600.0,
        );
        assert_eq!(observations.len(), 1);
        assert_eq!(observations[0].exchange, "bitget");
        assert!((observations[0].slippage_bps().unwrap() - 100.0).abs() < 1e-6);
    }
}
