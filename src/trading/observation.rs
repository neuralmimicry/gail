//! When did a market's price last really change?
//!
//! OctoBot re-stamps every ticker it serves, and Gail stamped `fetched_at`
//! with its own clock, so a price OctoBot stopped refreshing would still look
//! seconds old.
//!
//! This module records, per market, when Gail first saw the current OctoBot
//! payload and how often that payload normally changes, and it reads the
//! venue's own public ticker where one exists. A price is **stale** when:
//!
//! * **venue proof**: the venue's own ticker updated at least
//!   [`VENUE_PROOF_UPDATES`] times while OctoBot's payload stayed identical,
//!   and the venue's last price differs from OctoBot's; or
//! * **statistical limit**: the payload carries a complete set of 24 h
//!   statistics (so an unchanged payload is a proven repeat, because a rolling
//!   24 h volume moves whenever old trades leave the window) and it has been
//!   unchanged for longer than the pair's own staleness limit.
//!
//! ## The staleness limit
//!
//! The limit is a distribution-free upper tolerance bound on the pair's own
//! payload-change intervals: the smallest order statistic that covers at least
//! [`TOLERANCE_COVERAGE`] of the intervals with confidence
//! [`TOLERANCE_CONFIDENCE`] (both 0.95, a stated statistical convention, not a
//! tuned value). For `n` sorted intervals it is `x_(k)`, with `k` the smallest
//! rank for which `P(Binomial(n, coverage) <= k - 1) >= confidence`. The bound
//! exists only once `n >= 59`: below that even the largest interval does not
//! reach 95 % confidence. So, in order:
//!
//! 1. the pair's own intervals when it has at least 59;
//! 2. otherwise every pair on the same venue, pooled;
//! 3. otherwise [`BOOTSTRAP_LIMIT_SECONDS`], the old fixed venue-ticker age,
//!    reported with `source: "bootstrap"` so it is visible and temporary.
//!
//! Intervals that ended a venue-proven stale run are left out of the fit, so a
//! feed that freezes often does not teach the bound that freezing is normal.
//! Only the newest [`MAX_INTERVALS_PER_PAIR`] intervals are kept per pair.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use super::{octobot::MarketSnapshot, venue_tickers::VenueTicker};

/// Coverage of the tolerance bound (stated convention).
pub const TOLERANCE_COVERAGE: f64 = 0.95;
/// Confidence of the tolerance bound (stated convention).
pub const TOLERANCE_CONFIDENCE: f64 = 0.95;
/// Used only until a pair or its venue has enough intervals for the bound.
pub const BOOTSTRAP_LIMIT_SECONDS: f64 = super::venue_tickers::VENUE_TICKER_MAX_AGE_SECONDS;
/// Venue ticker updates seen during one unchanged OctoBot payload that prove
/// the OctoBot payload stale (one update could be a race between the reads).
pub const VENUE_PROOF_UPDATES: u32 = 2;
/// Newest payload-change intervals kept per pair.
pub const MAX_INTERVALS_PER_PAIR: usize = 256;
/// Markets tracked at most; the least recently seen is dropped beyond this.
const MAX_TRACKED_PAIRS: usize = 2_048;

fn pair_key(exchange: &str, symbol: &str) -> String {
    format!(
        "{}|{}",
        exchange.trim().to_ascii_lowercase(),
        symbol.trim().to_ascii_uppercase()
    )
}

fn venue_of(key: &str) -> &str {
    key.split('|').next().unwrap_or_default()
}

fn mix(hash: &mut u64, value: Option<f64>) {
    // FNV-1a over the IEEE bits; `None` hashes differently from every value.
    let bits = value.map(f64::to_bits).unwrap_or(u64::MAX ^ 0x5bd1_e995);
    for byte in bits.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Signature of the market fields OctoBot serves and whether every one is
/// present. Only a complete payload proves a repeat when it is unchanged.
pub fn payload_signature(snapshot: &MarketSnapshot) -> (u64, bool) {
    let fields = [
        Some(snapshot.price),
        snapshot.volume_24h,
        snapshot.microstructure.quote_volume_24h,
        snapshot.high_24h,
        snapshot.low_24h,
        snapshot.price_change_pct_24h,
    ];
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in fields {
        mix(&mut hash, value);
    }
    (hash, fields.iter().all(Option::is_some))
}

fn ticker_signature(ticker: &VenueTicker) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in [
        Some(ticker.last_price),
        ticker.base_volume_24h,
        ticker.quote_volume_24h,
        ticker.high_24h,
        ticker.low_24h,
        ticker.price_change_pct_24h,
        Some(ticker.observed_at),
    ] {
        mix(&mut hash, value);
    }
    hash
}

/// What Gail knows about one market's observations.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PairObservation {
    pub signature: u64,
    pub complete: bool,
    pub price: f64,
    /// When Gail first saw the current OctoBot payload.
    pub first_seen_at: f64,
    pub last_seen_at: f64,
    pub venue_signature: Option<u64>,
    pub venue_observed_at: Option<f64>,
    pub venue_last_price: Option<f64>,
    /// Venue ticker updates since `first_seen_at`.
    pub venue_updates_since_first_seen: u32,
    /// The current payload was proven stale by the venue at least once.
    pub venue_proved_stale: bool,
    /// Payload-change intervals (seconds), newest last, excluding intervals
    /// that ended a venue-proven stale run.
    pub intervals: VecDeque<f64>,
}

/// Where a staleness limit came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitSource {
    Pair,
    Venue,
    Bootstrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StalenessLimit {
    pub seconds: f64,
    pub source: LimitSource,
    /// Intervals the bound was fitted on.
    pub intervals: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StaleReason {
    /// The venue's ticker moved on while OctoBot's payload did not.
    VenueProof,
    /// A complete payload was unchanged for longer than the pair's limit.
    ExceededLimit,
}

/// Verdict for one market at one time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationVerdict {
    pub stale: Option<StaleReason>,
    /// Seconds since the current payload was first seen.
    pub age_seconds: f64,
    pub limit: StalenessLimit,
    pub complete_payload: bool,
    pub first_seen_at: f64,
    pub venue_observed_at: Option<f64>,
}

impl ObservationVerdict {
    pub fn is_stale(&self) -> bool {
        self.stale.is_some()
    }
}

/// Smallest 1-based rank `k` with `P(Binomial(n, p) <= k - 1) >= confidence`,
/// or `None` when no rank up to `n` reaches it.
pub fn tolerance_rank(n: usize, coverage: f64, confidence: f64) -> Option<usize> {
    if n == 0 || !(0.0..1.0).contains(&coverage) {
        return None;
    }
    // Iterate the binomial pmf in log space for numerical safety.
    let (p, q) = (coverage, 1.0 - coverage);
    let ln_p = p.ln();
    let ln_q = q.ln();
    let mut ln_choose = 0.0_f64; // ln C(n, 0)
    let mut cdf = 0.0_f64;
    for j in 0..n {
        if j > 0 {
            ln_choose += ((n - j + 1) as f64).ln() - (j as f64).ln();
        }
        cdf += (ln_choose + j as f64 * ln_p + (n - j) as f64 * ln_q).exp();
        // cdf is now P(X <= j); rank k = j + 1.
        if cdf >= confidence {
            return Some(j + 1);
        }
    }
    None
}

/// The tolerance bound of `intervals`, or `None` below the minimum count.
pub fn tolerance_bound(intervals: &[f64]) -> Option<f64> {
    let mut sorted = intervals
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect::<Vec<_>>();
    let rank = tolerance_rank(sorted.len(), TOLERANCE_COVERAGE, TOLERANCE_CONFIDENCE)?;
    sorted.sort_by(f64::total_cmp);
    sorted.get(rank - 1).copied()
}

/// Every tracked market's observations, persisted with the trading state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservationBook {
    pub pairs: HashMap<String, PairObservation>,
}

/// Counts from one screening pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ObservationScreenSummary {
    pub screened: usize,
    pub stale_venue_proof: usize,
    pub stale_exceeded_limit: usize,
    pub limits_pair: usize,
    pub limits_venue: usize,
    pub limits_bootstrap: usize,
    /// Up to ten stale markets, `exchange|SYMBOL`, for the log.
    pub stale_examples: Vec<String>,
}

impl ObservationBook {
    /// Record one OctoBot payload seen at `seen_at`.
    pub fn observe_payload(&mut self, snapshot: &MarketSnapshot, seen_at: f64) {
        if !(seen_at.is_finite() && snapshot.price.is_finite() && snapshot.price > 0.0) {
            return;
        }
        let key = pair_key(&snapshot.exchange, &snapshot.symbol);
        let (signature, complete) = payload_signature(snapshot);
        if !self.pairs.contains_key(&key) && self.pairs.len() >= MAX_TRACKED_PAIRS {
            self.evict_oldest();
        }
        let entry = self.pairs.entry(key).or_default();
        if entry.first_seen_at > 0.0 && entry.signature == signature {
            entry.last_seen_at = entry.last_seen_at.max(seen_at);
            return;
        }
        if entry.first_seen_at > 0.0 && seen_at > entry.first_seen_at && !entry.venue_proved_stale {
            entry.intervals.push_back(seen_at - entry.first_seen_at);
            while entry.intervals.len() > MAX_INTERVALS_PER_PAIR {
                entry.intervals.pop_front();
            }
        }
        entry.signature = signature;
        entry.complete = complete;
        entry.price = snapshot.price;
        entry.first_seen_at = seen_at;
        entry.last_seen_at = seen_at;
        entry.venue_updates_since_first_seen = 0;
        entry.venue_proved_stale = false;
    }

    /// Record the venue's own ticker for a market already observed.
    pub fn observe_venue(&mut self, exchange: &str, symbol: &str, ticker: &VenueTicker) {
        let Some(entry) = self.pairs.get_mut(&pair_key(exchange, symbol)) else {
            return;
        };
        let signature = ticker_signature(ticker);
        if entry.venue_signature != Some(signature) {
            if entry.venue_signature.is_some()
                && ticker.observed_at > entry.first_seen_at
                && entry
                    .venue_observed_at
                    .is_none_or(|previous| ticker.observed_at > previous)
            {
                entry.venue_updates_since_first_seen =
                    entry.venue_updates_since_first_seen.saturating_add(1);
            }
            entry.venue_signature = Some(signature);
        }
        entry.venue_observed_at = Some(ticker.observed_at);
        entry.venue_last_price = Some(ticker.last_price);
    }

    fn evict_oldest(&mut self) {
        if let Some(victim) = self
            .pairs
            .iter()
            .min_by(|left, right| left.1.last_seen_at.total_cmp(&right.1.last_seen_at))
            .map(|(key, _)| key.clone())
        {
            self.pairs.remove(&victim);
        }
    }

    /// The staleness limit for one market (see the module documentation).
    pub fn limit_for(&self, exchange: &str, symbol: &str) -> StalenessLimit {
        let key = pair_key(exchange, symbol);
        if let Some(entry) = self.pairs.get(&key) {
            let own = entry.intervals.iter().copied().collect::<Vec<_>>();
            if let Some(seconds) = tolerance_bound(&own) {
                return StalenessLimit {
                    seconds,
                    source: LimitSource::Pair,
                    intervals: own.len(),
                };
            }
        }
        let venue = venue_of(&key);
        let pooled = self
            .pairs
            .iter()
            .filter(|(other, _)| venue_of(other) == venue)
            .flat_map(|(_, entry)| entry.intervals.iter().copied())
            .collect::<Vec<_>>();
        if let Some(seconds) = tolerance_bound(&pooled) {
            return StalenessLimit {
                seconds,
                source: LimitSource::Venue,
                intervals: pooled.len(),
            };
        }
        StalenessLimit {
            seconds: BOOTSTRAP_LIMIT_SECONDS,
            source: LimitSource::Bootstrap,
            intervals: pooled.len(),
        }
    }

    /// Whether the market's current payload is stale at `now`. `None` for a
    /// market never observed.
    pub fn verdict(&self, exchange: &str, symbol: &str, now: f64) -> Option<ObservationVerdict> {
        let entry = self.pairs.get(&pair_key(exchange, symbol))?;
        let limit = self.limit_for(exchange, symbol);
        let age_seconds = (now - entry.first_seen_at).max(0.0);
        let venue_moved = entry.venue_updates_since_first_seen >= VENUE_PROOF_UPDATES
            && entry
                .venue_last_price
                .is_some_and(|venue| venue.is_finite() && venue != entry.price);
        let stale = if venue_moved {
            Some(StaleReason::VenueProof)
        } else if entry.complete && age_seconds > limit.seconds {
            Some(StaleReason::ExceededLimit)
        } else {
            None
        };
        Some(ObservationVerdict {
            stale,
            age_seconds,
            limit,
            complete_payload: entry.complete,
            first_seen_at: entry.first_seen_at,
            venue_observed_at: entry.venue_observed_at,
        })
    }

    /// Mark the market's current payload as proven stale by the venue, so the
    /// interval it ends is not learnt as a normal update interval.
    fn note_venue_proof(&mut self, exchange: &str, symbol: &str) {
        if let Some(entry) = self.pairs.get_mut(&pair_key(exchange, symbol)) {
            entry.venue_proved_stale = true;
        }
    }

    /// Observe `snapshots` (raw OctoBot payloads, before venue enrichment)
    /// and the venue tickers that match them, record the observation times
    /// on each snapshot, and split off the stale ones.
    ///
    /// `venue_ticker` returns the venue's ticker for a market, if any.
    pub fn screen<F>(
        &mut self,
        snapshots: Vec<MarketSnapshot>,
        now: f64,
        venue_ticker: F,
    ) -> (
        Vec<MarketSnapshot>,
        Vec<MarketSnapshot>,
        ObservationScreenSummary,
    )
    where
        F: Fn(&MarketSnapshot) -> Option<VenueTicker>,
    {
        let mut summary = ObservationScreenSummary {
            screened: snapshots.len(),
            ..ObservationScreenSummary::default()
        };
        let mut fresh = Vec::with_capacity(snapshots.len());
        let mut stale = Vec::new();
        for mut snapshot in snapshots {
            let seen_at = if snapshot.fetched_at.is_finite() && snapshot.fetched_at > 0.0 {
                snapshot.fetched_at.min(now)
            } else {
                now
            };
            self.observe_payload(&snapshot, seen_at);
            if let Some(ticker) = venue_ticker(&snapshot) {
                self.observe_venue(&snapshot.exchange, &snapshot.symbol, &ticker);
            }
            let Some(verdict) = self.verdict(&snapshot.exchange, &snapshot.symbol, now) else {
                fresh.push(snapshot);
                continue;
            };
            match verdict.limit.source {
                LimitSource::Pair => summary.limits_pair += 1,
                LimitSource::Venue => summary.limits_venue += 1,
                LimitSource::Bootstrap => summary.limits_bootstrap += 1,
            }
            snapshot.microstructure.observation_first_seen_at = Some(verdict.first_seen_at);
            snapshot.microstructure.venue_observed_at = verdict.venue_observed_at;
            snapshot.microstructure.observation_stale = Some(verdict.is_stale());
            match verdict.stale {
                Some(reason) => {
                    match reason {
                        StaleReason::VenueProof => {
                            summary.stale_venue_proof += 1;
                            self.note_venue_proof(&snapshot.exchange, &snapshot.symbol);
                        }
                        StaleReason::ExceededLimit => summary.stale_exceeded_limit += 1,
                    }
                    if summary.stale_examples.len() < 10 {
                        summary
                            .stale_examples
                            .push(pair_key(&snapshot.exchange, &snapshot.symbol));
                    }
                    stale.push(snapshot);
                }
                None => fresh.push(snapshot),
            }
        }
        (fresh, stale, summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(exchange: &str, symbol: &str, price: f64, volume: f64, at: f64) -> MarketSnapshot {
        let mut snapshot = MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price,
            price_change_pct_1h: None,
            price_change_pct_24h: Some(1.0),
            volume_24h: Some(volume),
            volume_change_pct: None,
            high_24h: Some(price * 1.01),
            low_24h: Some(price * 0.99),
            fetched_at: at,
            microstructure: Default::default(),
        };
        snapshot.microstructure.quote_volume_24h = Some(volume * price);
        snapshot
    }

    fn ticker(price: f64, volume: f64, at: f64) -> VenueTicker {
        VenueTicker {
            last_price: price,
            price_change_pct_24h: Some(1.0),
            base_volume_24h: Some(volume),
            quote_volume_24h: Some(volume * price),
            high_24h: None,
            low_24h: None,
            observed_at: at,
        }
    }

    #[test]
    fn tolerance_rank_needs_59_samples_and_tightens_with_more() {
        assert_eq!(tolerance_rank(58, 0.95, 0.95), None);
        assert_eq!(tolerance_rank(59, 0.95, 0.95), Some(59));
        let rank = tolerance_rank(200, 0.95, 0.95).unwrap();
        assert!((193..200).contains(&rank), "rank {rank}");
    }

    /// A pair updating every 240-720 s, sampled for 100 updates.
    fn normal_pair(book: &mut ObservationBook, exchange: &str, symbol: &str) -> f64 {
        let mut at = 1_000.0;
        for i in 0..100 {
            book.observe_payload(
                &snapshot(exchange, symbol, 1.0 + i as f64 * 1e-4, 1e6 + i as f64, at),
                at,
            );
            at += 240.0 + f64::from(i % 3) * 240.0;
        }
        at
    }

    #[test]
    fn normally_updating_pair_is_fresh_within_its_own_cadence() {
        let mut book = ObservationBook::default();
        let at = normal_pair(&mut book, "bitget", "ETH/USDT");
        let limit = book.limit_for("bitget", "ETH/USDT");
        assert_eq!(limit.source, LimitSource::Pair);
        assert!(
            (720.0 - 1e-9..=720.0 + 1e-9).contains(&limit.seconds),
            "{limit:?}"
        );
        // The last payload was first seen at the last observation; 500 s on it is normal.
        let last = book.pairs["bitget|ETH/USDT"].first_seen_at;
        let verdict = book.verdict("bitget", "ETH/USDT", last + 500.0).unwrap();
        assert!(!verdict.is_stale(), "{verdict:?}");
        assert!(at > last);
    }

    #[test]
    fn frozen_thin_pair_is_stale_after_its_limit() {
        // ANKR-like: normal cadence, then the same complete payload for 270 min.
        let mut book = ObservationBook::default();
        let at = normal_pair(&mut book, "bitget", "ANKR/USDT");
        let frozen = snapshot("bitget", "ANKR/USDT", 0.02, 5e6, at);
        book.observe_payload(&frozen, at);
        for minute in (4..=270).step_by(4) {
            let now = at + f64::from(minute) * 60.0;
            book.observe_payload(
                &MarketSnapshot {
                    fetched_at: now,
                    ..frozen.clone()
                },
                now,
            );
        }
        let verdict = book
            .verdict("bitget", "ANKR/USDT", at + 270.0 * 60.0)
            .unwrap();
        assert_eq!(verdict.stale, Some(StaleReason::ExceededLimit));
        // Within the pair's own limit the same payload is still fresh.
        let early = book.verdict("bitget", "ANKR/USDT", at + 600.0).unwrap();
        assert!(!early.is_stale(), "{early:?}");
    }

    #[test]
    fn venue_proof_flags_a_frozen_price_only_payload() {
        // OctoBot serves the same price-only payload while the
        // venue's own ticker keeps moving to another price.
        let mut book = ObservationBook::default();
        let mut payload = snapshot("bitget", "THIN/USDT", 0.10, 1e6, 100.0);
        payload.volume_24h = None;
        payload.microstructure.quote_volume_24h = None;
        let (fresh, stale, _) = book.screen(vec![payload.clone()], 100.0, |_| {
            Some(ticker(0.10, 1e6, 90.0))
        });
        assert_eq!((fresh.len(), stale.len()), (1, 0));
        for (i, now) in [400.0, 700.0, 1_000.0].into_iter().enumerate() {
            let venue = ticker(0.104, 1e6 + i as f64 * 1e3, now - 5.0);
            let (fresh, stale, summary) = book.screen(
                vec![MarketSnapshot {
                    fetched_at: now,
                    ..payload.clone()
                }],
                now,
                |_| Some(venue.clone()),
            );
            if i == 0 {
                assert_eq!(
                    (fresh.len(), stale.len()),
                    (1, 0),
                    "one venue update is not proof"
                );
            } else {
                assert_eq!((fresh.len(), stale.len()), (0, 1));
                assert_eq!(summary.stale_venue_proof, 1);
                assert_eq!(stale[0].microstructure.observation_stale, Some(true));
            }
        }
        // The price-only payload is never stale by age alone.
        let mut quiet = ObservationBook::default();
        quiet.observe_payload(&payload, 100.0);
        let verdict = quiet.verdict("bitget", "THIN/USDT", 100_000.0).unwrap();
        assert!(!verdict.is_stale());
    }

    #[test]
    fn unchanged_venue_price_is_not_proof() {
        let mut book = ObservationBook::default();
        let payload = snapshot("binance", "XLM/USDT", 0.3, 1e7, 100.0);
        book.observe_payload(&payload, 100.0);
        for (i, now) in [400.0, 700.0, 1_000.0].into_iter().enumerate() {
            book.observe_venue("binance", "XLM/USDT", &ticker(0.3, 1e7 + i as f64, now));
        }
        let verdict = book.verdict("binance", "XLM/USDT", 1_000.0).unwrap();
        assert_ne!(verdict.stale, Some(StaleReason::VenueProof));
    }

    #[test]
    fn venue_proven_runs_are_not_learnt_as_normal_intervals() {
        let mut book = ObservationBook::default();
        let payload = snapshot("bitget", "MANA/USDT", 0.5, 1e6, 100.0);
        book.screen(vec![payload.clone()], 100.0, |_| {
            Some(ticker(0.5, 1e6, 90.0))
        });
        for now in [400.0, 700.0] {
            book.screen(
                vec![MarketSnapshot {
                    fetched_at: now,
                    ..payload.clone()
                }],
                now,
                |_| Some(ticker(0.52, 1e6 + now, now)),
            );
        }
        let changed = snapshot("bitget", "MANA/USDT", 0.52, 2e6, 4_000.0);
        book.observe_payload(&changed, 4_000.0);
        assert!(book.pairs["bitget|MANA/USDT"].intervals.is_empty());
    }

    #[test]
    fn sparse_pair_borrows_the_venue_bound_then_the_bootstrap() {
        let mut book = ObservationBook::default();
        assert_eq!(
            book.limit_for("bitget", "NEW/USDT").source,
            LimitSource::Bootstrap
        );
        normal_pair(&mut book, "bitget", "ETH/USDT");
        book.observe_payload(&snapshot("bitget", "NEW/USDT", 1.0, 1.0, 10.0), 10.0);
        let limit = book.limit_for("bitget", "NEW/USDT");
        assert_eq!(limit.source, LimitSource::Venue);
        assert_eq!(
            book.limit_for("binance", "NEW/USDT").source,
            LimitSource::Bootstrap
        );
    }
}
