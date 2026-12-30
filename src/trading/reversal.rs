//! Shadow-only mean-reversion arms.
//!
//! Gail's directional signals follow momentum. These arms test the opposite
//! hypothesis, that a sharp fall is partly undone. Nothing is assumed about
//! whether it holds after costs: the arms only collect the evidence.
//!
//! Each arm buys on paper when the price has fallen, over its lookback, by at
//! least `z` times the market's own volatility, and is marked at its horizon
//! after costs. The arms place no order and have no path to one.
//! [`ReversalState::report`] says when an arm has earned a live trial: enough
//! trades to detect the minimum net edge, and a lower confidence bound above
//! zero after correcting for the number of arms tried.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    datalake::{MarketHistoricalFeatures, market_feature_key},
    octobot::MarketSnapshot,
    regime_tags::{RegimeTags, ToolOutcome},
    stats::{cluster_mean_interval, clusters_by_key, mean_and_sd, required_sample_size},
};

/// Conventional error rates (one-sided 5 % over all arms, 80 % power).
const ALPHA: f64 = 0.05;
const POWER: f64 = 0.8;
const RESAMPLES: usize = 2_000;
/// Falls are market-wide, so trades opened in the same four hours count as
/// one observation.
const CLUSTER_SECONDS: f64 = 4.0 * 3_600.0;

/// Every combination is an arm, so none is selected by hand. The report
/// corrects for their number.
const LOOKBACK_HOURS: [u32; 2] = [1, 4];
const FALL_SIGMAS: [u32; 2] = [2, 3];
const HORIZON_HOURS: [u32; 3] = [1, 4, 24];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ReversalConfig {
    /// Follow the arms on paper. There is no live mode.
    pub shadow_enabled: bool,
    /// Resolved shadow trades kept, over all arms.
    pub ledger_size: usize,
}

impl Default for ReversalConfig {
    fn default() -> Self {
        Self {
            shadow_enabled: true,
            ledger_size: 5_000,
        }
    }
}

impl ReversalConfig {
    pub fn normalize(&mut self) {
        self.ledger_size = self.ledger_size.clamp(100, 50_000);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReversalArm {
    pub lookback_hours: u32,
    pub fall_sigmas: u32,
    pub horizon_hours: u32,
}

impl ReversalArm {
    pub fn all() -> impl Iterator<Item = Self> {
        LOOKBACK_HOURS.into_iter().flat_map(|lookback_hours| {
            FALL_SIGMAS.into_iter().flat_map(move |fall_sigmas| {
                HORIZON_HOURS.into_iter().map(move |horizon_hours| Self {
                    lookback_hours,
                    fall_sigmas,
                    horizon_hours,
                })
            })
        })
    }

    pub fn name(self) -> String {
        format!(
            "reversal_{}h_{}sigma_hold_{}h",
            self.lookback_hours, self.fall_sigmas, self.horizon_hours
        )
    }

    /// Whether the market has fallen far enough for this arm to buy.
    fn triggers(self, features: &MarketHistoricalFeatures) -> bool {
        let change = match self.lookback_hours {
            1 => features.momentum_short_pct,
            _ => features.momentum_four_hour_pct,
        };
        change
            .zip(features.volatility_day_pct)
            .filter(|(_, volatility)| *volatility > 0.0)
            .is_some_and(|(change, volatility)| {
                change / (volatility * f64::from(self.lookback_hours).sqrt())
                    <= -f64::from(self.fall_sigmas)
            })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShadowReversal {
    pub arm: ReversalArm,
    pub exchange: String,
    pub symbol: String,
    pub at: f64,
    pub entry_price: f64,
    pub cost_bps: f64,
    pub regime: RegimeTags,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_bps: Option<f64>,
}

impl ShadowReversal {
    fn due_at(&self) -> f64 {
        self.at + f64::from(self.arm.horizon_hours) * 3_600.0
    }
}

/// Persisted shadow trades (`TradingState::reversal`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ReversalState {
    pub open: Vec<ShadowReversal>,
    pub resolved: VecDeque<ShadowReversal>,
    pub expired: u64,
}

impl ReversalState {
    /// Close due shadow trades at the observed prices, then open new ones.
    /// Each arm holds a market at most once at a time.
    #[allow(clippy::too_many_arguments)] // One flat list of what a cycle knows.
    pub fn observe(
        &mut self,
        snapshots: &[MarketSnapshot],
        features: &HashMap<String, MarketHistoricalFeatures>,
        regime: &RegimeTags,
        cost_bps: f64,
        tolerance_seconds: f64,
        now: f64,
        config: &ReversalConfig,
    ) {
        if !config.shadow_enabled {
            return;
        }
        let markets = snapshots
            .iter()
            .filter(|snapshot| snapshot.price.is_finite() && snapshot.price > 0.0)
            .map(|snapshot| {
                (
                    market_feature_key(&snapshot.exchange, &snapshot.symbol),
                    snapshot,
                )
            })
            .collect::<HashMap<_, _>>();
        let mut open = Vec::with_capacity(self.open.len());
        for mut trade in std::mem::take(&mut self.open) {
            if now < trade.due_at() {
                open.push(trade);
                continue;
            }
            // A price seen long after the horizon answers another question.
            if now > trade.due_at() + tolerance_seconds {
                self.expired = self.expired.saturating_add(1);
                continue;
            }
            match markets.get(&market_feature_key(&trade.exchange, &trade.symbol)) {
                Some(snapshot) => {
                    let gross = (snapshot.price / trade.entry_price - 1.0) * 10_000.0;
                    trade.net_bps = Some(gross - trade.cost_bps);
                    self.resolved.push_back(trade);
                }
                None => open.push(trade),
            }
        }
        while self.resolved.len() > config.ledger_size {
            self.resolved.pop_front();
        }
        let held = open
            .iter()
            .map(|trade| {
                (
                    trade.arm,
                    market_feature_key(&trade.exchange, &trade.symbol),
                )
            })
            .collect::<HashSet<_>>();
        for (key, snapshot) in &markets {
            let Some(features) = features.get(key) else {
                continue;
            };
            for arm in ReversalArm::all() {
                if !arm.triggers(features) || held.contains(&(arm, key.clone())) {
                    continue;
                }
                open.push(ShadowReversal {
                    arm,
                    exchange: snapshot.exchange.clone(),
                    symbol: snapshot.symbol.clone(),
                    at: now,
                    entry_price: snapshot.price,
                    cost_bps,
                    regime: regime.clone(),
                    net_bps: None,
                });
            }
        }
        self.open = open;
    }

    pub fn outcomes(&self) -> impl Iterator<Item = ToolOutcome> + '_ {
        self.resolved.iter().filter_map(|trade| {
            Some(ToolOutcome {
                tool: trade.arm.name(),
                at: trade.at,
                net_bps: trade.net_bps?,
                regime: trade.regime.clone(),
            })
        })
    }

    /// Evidence per arm against a live trial.
    pub fn report(&self, min_edge_bps: f64) -> Value {
        let arms = ReversalArm::all().collect::<Vec<_>>();
        // A one-sided bound at ALPHA over all arms (Bonferroni).
        let level = 1.0 - 2.0 * ALPHA / arms.len() as f64;
        let rows = arms
            .iter()
            .map(|arm| {
                let trades = self
                    .resolved
                    .iter()
                    .filter(|trade| trade.arm == *arm)
                    .filter_map(|trade| Some((trade.at, trade.net_bps?)))
                    .collect::<Vec<_>>();
                let values = trades.iter().map(|(_, net)| *net).collect::<Vec<_>>();
                let clusters = clusters_by_key(
                    trades
                        .iter()
                        .map(|(at, _)| (at / CLUSTER_SECONDS).floor() as i64),
                );
                let required = mean_and_sd(&values)
                    .and_then(|(_, sd)| required_sample_size(sd, min_edge_bps, ALPHA, POWER));
                let interval = cluster_mean_interval(&values, &clusters, level, RESAMPLES, 31);
                let earned = interval.is_some_and(|(_, low, _)| low > 0.0)
                    && required.is_some_and(|required| clusters.len() >= required);
                json!({
                    "arm": arm.name(),
                    "trades": values.len(),
                    "independent_blocks": clusters.len(),
                    "required_blocks": required,
                    "mean_net_bps": interval.map(|interval| interval.0),
                    "lower_bound_bps": interval.map(|interval| interval.1),
                    "earned_live_trial": earned,
                })
            })
            .collect::<Vec<_>>();
        json!({
            "mode": "shadow",
            "open": self.open.len(),
            "expired": self.expired,
            "arms": rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: f64 = 1_798_632_000.0;

    fn snapshot(price: f64) -> Vec<MarketSnapshot> {
        vec![MarketSnapshot {
            exchange: "bitget".into(),
            symbol: "SOL/USDT".into(),
            price,
            ..MarketSnapshot::default()
        }]
    }

    fn fall(four_hour_pct: f64) -> HashMap<String, MarketHistoricalFeatures> {
        HashMap::from([(
            market_feature_key("bitget", "SOL/USDT"),
            MarketHistoricalFeatures {
                momentum_short_pct: Some(-0.1),
                momentum_four_hour_pct: Some(four_hour_pct),
                volatility_day_pct: Some(1.0),
                ..MarketHistoricalFeatures::default()
            },
        )])
    }

    #[test]
    fn an_arm_buys_a_sharp_fall_once_and_is_marked_after_costs() {
        let config = ReversalConfig::default();
        let mut state = ReversalState::default();
        let mut step = |price: f64, features, at: f64| {
            state.observe(
                &snapshot(price),
                &features,
                &RegimeTags::default(),
                50.0,
                900.0,
                at,
                &config,
            );
            (state.open.len(), state.resolved.len(), state.expired)
        };
        // 3 % over 4 h at 1 % hourly volatility is 1.5 sigma: nothing.
        assert_eq!(step(100.0, fall(-3.0), NOW), (0, 0, 0));
        // 5 % is 2.5 sigma: the three 2-sigma arms with a 4 h lookback.
        assert_eq!(step(100.0, fall(-5.0), NOW + 60.0), (3, 0, 0));
        assert_eq!(step(100.0, fall(-5.0), NOW + 120.0), (3, 0, 0));
        assert_eq!(step(101.0, HashMap::new(), NOW + 3_700.0), (2, 1, 0));
        // The 4 h arm is not seen near its horizon and is dropped.
        assert_eq!(step(101.0, HashMap::new(), NOW + 40_000.0), (1, 1, 1));
        let net = state.resolved[0].net_bps.unwrap();
        assert!((net - 50.0).abs() < 1e-6, "{net}");
        assert_eq!(state.outcomes().count(), 1);
    }

    #[test]
    fn a_live_trial_needs_trades_and_a_corrected_lower_bound() {
        let arm = ReversalArm {
            lookback_hours: 4,
            fall_sigmas: 2,
            horizon_hours: 4,
        };
        let filled = |blocks: usize, mean: f64| ReversalState {
            resolved: (0..blocks)
                .map(|block| ShadowReversal {
                    arm,
                    at: NOW + block as f64 * CLUSTER_SECONDS,
                    net_bps: Some(mean + if block % 2 == 0 { 60.0 } else { -60.0 }),
                    ..ShadowReversal::default()
                })
                .collect(),
            ..ReversalState::default()
        };
        let earned = |state: &ReversalState| {
            let report = state.report(20.0);
            let row = report["arms"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["arm"] == arm.name())
                .unwrap()
                .clone();
            row["earned_live_trial"].as_bool().unwrap()
        };
        assert!(earned(&filled(200, 40.0)));
        assert!(!earned(&filled(20, 40.0)), "too few independent blocks");
        assert!(!earned(&filled(200, 2.0)), "not above zero");
        assert!(!earned(&ReversalState::default()));
    }
}
