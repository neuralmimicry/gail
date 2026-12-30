//! Price series for labels, with proven repeats removed.
//!
//! A stored ticker time cannot show that a price is stale: OctoBot stamps its
//! payload when it answers, so every row looks fresh. What the lake can prove
//! is a repeat: a row whose whole ticker payload (price, 24 h base volume,
//! 24 h quote volume, 24 h high, 24 h low, 24 h change; all present) equals
//! the previous row of the same pair. The venue did not refresh its ticker,
//! so that row is not an observation at its own time. Labels use the
//! observed series: repeats removed, the first row of each run kept at its
//! own time. Nothing else is removed. A zero return between two different
//! payloads is a real outcome (a price on the venue's tick grid).

use std::collections::BTreeMap;

use serde::Serialize;

use crate::trading::datalake::{MarketSample, market_feature_key};

/// The payload fields compared, as stored bits; `None` when any is absent.
fn payload(sample: &MarketSample) -> Option<[u64; 6]> {
    let fields = [
        Some(sample.price),
        sample.volume_24h,
        sample.microstructure.quote_volume_24h,
        sample.high_24h,
        sample.low_24h,
        sample.price_change_pct_24h,
    ];
    let mut bits = [0u64; 6];
    for (slot, value) in bits.iter_mut().zip(fields) {
        let value = value.filter(|value| value.is_finite())?;
        *slot = value.to_bits();
    }
    Some(bits)
}

/// One pair's prices: every row (`raw`) and the observed rows only.
#[derive(Clone, Debug, Default)]
pub struct PairSeries {
    pub raw_ts: Vec<f64>,
    pub raw_px: Vec<f64>,
    /// Whether raw row `i` is a proven repeat of row `i - 1`.
    pub repeat: Vec<bool>,
    pub obs_ts: Vec<f64>,
    pub obs_px: Vec<f64>,
}

/// Every pair's series, keyed by [`market_feature_key`].
#[derive(Clone, Debug, Default)]
pub struct PriceBook {
    pub pairs: BTreeMap<String, PairSeries>,
}

/// Counts for the datasheet.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RepeatStats {
    pub rule: String,
    pub samples: usize,
    pub proven_repeats: usize,
    pub samples_by_venue: BTreeMap<String, usize>,
    pub repeats_by_venue: BTreeMap<String, usize>,
    pub top_repeat_pairs: Vec<(String, usize)>,
    /// Runs of repeats lasting at least the label horizon, per pair.
    pub long_runs: Vec<RepeatRun>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatRun {
    pub pair: String,
    pub from_ts: f64,
    pub to_ts: f64,
    pub samples: usize,
}

impl PriceBook {
    /// Build from prepared lake rows (sorted by pair and time).
    /// `report_run_seconds` only selects which runs the datasheet lists.
    pub fn build(samples: &[MarketSample], report_run_seconds: f64) -> (Self, RepeatStats) {
        let mut by_pair: BTreeMap<String, Vec<&MarketSample>> = BTreeMap::new();
        for sample in samples {
            if sample.price.is_finite() && sample.price > 0.0 && sample.captured_ts.is_finite() {
                by_pair
                    .entry(market_feature_key(&sample.exchange, &sample.symbol))
                    .or_default()
                    .push(sample);
            }
        }
        let mut stats = RepeatStats {
            rule: "whole-payload repeat of the previous row of the same pair (price, 24 h base \
                   volume, 24 h quote volume, 24 h high, 24 h low, 24 h change; every field \
                   present); first row of a run kept at its own time"
                .into(),
            ..RepeatStats::default()
        };
        let mut per_pair_repeats: BTreeMap<String, usize> = BTreeMap::new();
        let mut pairs = BTreeMap::new();
        for (key, mut rows) in by_pair {
            rows.sort_by(|left, right| left.captured_ts.total_cmp(&right.captured_ts));
            let venue = key.split('|').next().unwrap_or_default().to_string();
            let mut series = PairSeries::default();
            let mut previous: Option<[u64; 6]> = None;
            let mut run_start: Option<(f64, usize)> = None;
            let mut last_ts = 0.0;
            for row in rows {
                // Rows of a pair within one second are one row.
                if series
                    .raw_ts
                    .last()
                    .is_some_and(|last| row.captured_ts - last < 1.0)
                {
                    continue;
                }
                let current = payload(row);
                let is_repeat = current.is_some() && current == previous;
                series.raw_ts.push(row.captured_ts);
                series.raw_px.push(row.price);
                series.repeat.push(is_repeat);
                *stats.samples_by_venue.entry(venue.clone()).or_default() += 1;
                stats.samples += 1;
                if is_repeat {
                    stats.proven_repeats += 1;
                    *stats.repeats_by_venue.entry(venue.clone()).or_default() += 1;
                    *per_pair_repeats.entry(key.clone()).or_default() += 1;
                    if let Some((start, count)) = run_start.as_mut() {
                        let _ = start;
                        *count += 1;
                    }
                } else {
                    if let Some((start, count)) = run_start.take()
                        && count > 0
                        && last_ts - start >= report_run_seconds
                    {
                        stats.long_runs.push(RepeatRun {
                            pair: key.clone(),
                            from_ts: start,
                            to_ts: last_ts,
                            samples: count + 1,
                        });
                    }
                    run_start = Some((row.captured_ts, 0));
                    series.obs_ts.push(row.captured_ts);
                    series.obs_px.push(row.price);
                }
                previous = current;
                last_ts = row.captured_ts;
            }
            if let Some((start, count)) = run_start
                && count > 0
                && last_ts - start >= report_run_seconds
            {
                stats.long_runs.push(RepeatRun {
                    pair: key.clone(),
                    from_ts: start,
                    to_ts: last_ts,
                    samples: count + 1,
                });
            }
            pairs.insert(key, series);
        }
        let mut top = per_pair_repeats.into_iter().collect::<Vec<_>>();
        top.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        top.truncate(15);
        stats.top_repeat_pairs = top;
        (Self { pairs }, stats)
    }

    pub fn pair(&self, exchange: &str, symbol: &str) -> Option<&PairSeries> {
        self.pairs.get(&market_feature_key(exchange, symbol))
    }

    /// The observed price at or before `ts` and its time.
    pub fn observed_at(&self, exchange: &str, symbol: &str, ts: f64) -> Option<(f64, f64)> {
        let series = self.pair(exchange, symbol)?;
        let index = series.obs_ts.partition_point(|value| *value <= ts);
        (index > 0).then(|| (series.obs_px[index - 1], series.obs_ts[index - 1]))
    }
}

/// A realised outcome under Gail's markout convention.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Realised {
    pub ret_bps: f64,
    pub entry_ts: f64,
    pub exit_ts: f64,
    pub entry_price: f64,
    pub exit_price: f64,
}

/// Why a row has no label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelGap {
    NoSeries,
    /// No observation within the entry tolerance before the decision.
    EntryGap,
    /// The raw series had an entry, but its last real observation is older
    /// than the entry tolerance: a stale price.
    StaleEntry,
    /// No observation within the exit tolerance after the horizon.
    ExitGap,
    /// The horizon has not ended by the dataset's as-of time.
    NotDue,
}

fn realised_on(
    ts: &[f64],
    px: &[f64],
    t0: f64,
    horizon: f64,
    entry_tolerance: f64,
    exit_tolerance: f64,
    as_of: f64,
) -> Result<(Realised, usize, usize), LabelGap> {
    let entry = ts.partition_point(|value| *value <= t0);
    if entry == 0 || t0 - ts[entry - 1] > entry_tolerance {
        return Err(LabelGap::EntryGap);
    }
    let i = entry - 1;
    let due = t0 + horizon;
    let j = ts.partition_point(|value| *value < due);
    if j >= ts.len() || ts[j] - due > exit_tolerance || ts[j] > as_of {
        return Err(if due + exit_tolerance > as_of {
            LabelGap::NotDue
        } else {
            LabelGap::ExitGap
        });
    }
    if px[i] <= 0.0 {
        return Err(LabelGap::EntryGap);
    }
    Ok((
        Realised {
            ret_bps: (px[j] / px[i] - 1.0) * 1e4,
            entry_ts: ts[i],
            exit_ts: ts[j],
            entry_price: px[i],
            exit_price: px[j],
        },
        i,
        j,
    ))
}

/// The label outcome on the observed series, and whether removing repeats
/// changed it (`repeat_touched`).
pub fn realise(
    series: &PairSeries,
    t0: f64,
    horizon: f64,
    entry_tolerance: f64,
    exit_tolerance: f64,
    as_of: f64,
) -> (Result<Realised, LabelGap>, bool) {
    let observed = realised_on(
        &series.obs_ts,
        &series.obs_px,
        t0,
        horizon,
        entry_tolerance,
        exit_tolerance,
        as_of,
    );
    let raw = realised_on(
        &series.raw_ts,
        &series.raw_px,
        t0,
        horizon,
        entry_tolerance,
        exit_tolerance,
        as_of,
    );
    let touched = match (&observed, &raw) {
        (Ok((obs, _, _)), Ok((raw, _, _))) => {
            obs.entry_ts != raw.entry_ts || obs.exit_ts != raw.exit_ts
        }
        (Ok(_), Err(_)) | (Err(_), Ok(_)) => true,
        (Err(_), Err(_)) => false,
    };
    // A raw row within the entry tolerance whose last real observation is
    // older: the entry price is stale, whatever the exit would have been.
    let raw_entry = series.raw_ts.partition_point(|value| *value <= t0);
    let raw_entry_fresh = raw_entry > 0 && t0 - series.raw_ts[raw_entry - 1] <= entry_tolerance;
    match observed {
        Err(LabelGap::EntryGap) if raw_entry_fresh => (Err(LabelGap::StaleEntry), true),
        result => (result.map(|(realised, _, _)| realised), touched),
    }
}

/// Standard deviation of one-step log returns between `from` and `to` on
/// the observed series, scaled to one hour. `None` with fewer than two steps.
pub fn realised_hourly_volatility_pct(series: &PairSeries, from: f64, to: f64) -> Option<f64> {
    let start = series.obs_ts.partition_point(|value| *value < from);
    let end = series.obs_ts.partition_point(|value| *value <= to);
    if end < start + 3 {
        return None;
    }
    let mut scaled = Vec::new();
    for index in start + 1..end {
        let step = series.obs_ts[index] - series.obs_ts[index - 1];
        if step <= 0.0 {
            continue;
        }
        let r = (series.obs_px[index] / series.obs_px[index - 1]).ln();
        scaled.push(r * (3_600.0 / step).sqrt());
    }
    super::stats::sd(&scaled).map(|value| value * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::octobot::MarketMicrostructure;

    fn sample(ts: f64, price: f64, volume: f64) -> MarketSample {
        MarketSample {
            observation_time_contract: 4,
            exchange: "bitget".into(),
            symbol: "ANKR/USDT".into(),
            captured_ts: ts,
            captured_bucket: (ts / 60.0) as i64,
            price,
            price_change_pct_24h: Some(1.0),
            volume_24h: Some(volume),
            high_24h: Some(price * 1.1),
            low_24h: Some(price * 0.9),
            microstructure: MarketMicrostructure {
                quote_volume_24h: Some(volume * price),
                ..MarketMicrostructure::default()
            },
        }
    }

    #[test]
    fn frozen_runs_are_removed_and_the_first_row_kept() {
        // 0: real, 240-960: frozen copies of 0, 1200: real again.
        let rows = vec![
            sample(0.0, 1.0, 10.0),
            sample(240.0, 1.0, 10.0),
            sample(480.0, 1.0, 10.0),
            sample(960.0, 1.0, 10.0),
            sample(1_200.0, 1.01, 11.0),
        ];
        let (book, stats) = PriceBook::build(&rows, 600.0);
        let series = book.pair("bitget", "ANKR/USDT").unwrap();
        assert_eq!(series.obs_ts, vec![0.0, 1_200.0]);
        assert_eq!(stats.proven_repeats, 3);
        assert_eq!(stats.long_runs.len(), 1);
        // A zero return between two different payloads stays.
        let rows = vec![sample(0.0, 1.0, 10.0), sample(240.0, 1.0, 12.0)];
        let (book, stats) = PriceBook::build(&rows, 600.0);
        assert_eq!(book.pair("bitget", "ANKR/USDT").unwrap().obs_ts.len(), 2);
        assert_eq!(stats.proven_repeats, 0);
    }

    #[test]
    fn stale_entries_drop_and_exits_move_to_the_next_observation() {
        let rows = vec![
            sample(0.0, 1.0, 10.0),
            sample(900.0, 1.0, 10.0),   // repeat: not an observation at 900
            sample(3_600.0, 1.0, 10.0), // still the same payload
            sample(3_900.0, 1.02, 11.0),
        ];
        let (book, _) = PriceBook::build(&rows, 600.0);
        let series = book.pair("bitget", "ANKR/USDT").unwrap();
        // Decision at 1,000 s: the raw entry (900 s) is 100 s old, but the
        // last real observation is 1,000 s old, beyond a 300 s tolerance.
        let (result, touched) = realise(series, 1_000.0, 3_600.0, 300.0, 900.0, 1e9);
        assert_eq!(result, Err(LabelGap::StaleEntry));
        assert!(touched);
        // Decision at 100 s: the exit moves from the frozen 3,600 s row to
        // the next real observation at 3,900 s.
        let (result, touched) = realise(series, 100.0, 3_500.0, 300.0, 900.0, 1e9);
        let realised = result.unwrap();
        assert_eq!(realised.exit_ts, 3_900.0);
        assert!(touched);
        assert!((realised.ret_bps - 200.0).abs() < 1e-6);
    }

    #[test]
    fn rows_not_due_by_as_of_are_not_labelled() {
        let rows = vec![sample(0.0, 1.0, 10.0), sample(3_600.0, 1.01, 11.0)];
        let (book, _) = PriceBook::build(&rows, 600.0);
        let series = book.pair("bitget", "ANKR/USDT").unwrap();
        let (result, _) = realise(series, 0.0, 3_600.0, 300.0, 900.0, 3_000.0);
        assert_eq!(result, Err(LabelGap::NotDue));
    }
}
