//! Market-regime tags on evaluations, advisories, intents and outcomes.
//!
//! The raw measurements are stored; bands are applied when a report is made,
//! so a better banding can be applied to old records.
//!
//! * **Fear & Greed**: the alternative.me index (0-100), read from the
//!   research text Refiner returns for the advisory prompt.
//! * **Market volatility**: BTC/USDT hourly volatility over the last day.
//! * **Trend**: BTC's last daily close against the regime overlay's moving
//!   average, in percent.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    datalake::MarketHistoricalFeatures,
    quantitative::regime::RegimeOverlayState,
    refiner::parse_yyyy_mm_dd_timestamp,
    stats::{cluster_mean_interval, clusters_by_key, quantile},
};

/// Resamples behind every reported interval.
const REPORT_RESAMPLES: usize = 1_000;

/// Outcomes closer together than this count as one cluster in a report.
const REPORT_CLUSTER_SECONDS: f64 = 4.0 * 3_600.0;

/// A Fear & Greed value older than this no longer describes the market: the
/// index is published once a day.
const FEAR_GREED_MAX_AGE_DAYS: i64 = 2;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeTags {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fear_greed: Option<f64>,
    /// Publication day of `fear_greed` (`YYYY-MM-DD`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fear_greed_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub market_volatility_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trend_pct: Option<f64>,
}

impl RegimeTags {
    /// The tags now: the last index value that is still current, and the
    /// latest volatility and trend. A measurement that is missing now is
    /// `None`, not its old value.
    pub fn refreshed(
        &self,
        features: &HashMap<String, MarketHistoricalFeatures>,
        overlay: &RegimeOverlayState,
        now: f64,
    ) -> Self {
        let mut next = Self {
            market_volatility_pct: market_volatility_pct(features),
            trend_pct: trend_pct(overlay),
            ..Self::default()
        };
        if let Some((value, date)) = self.fear_greed.zip(self.fear_greed_date.as_ref())
            && fear_greed_is_current(date, now)
        {
            next.fear_greed = Some(value);
            next.fear_greed_date = Some(date.clone());
        }
        next
    }

    /// Only what Gail measured itself: without the index value, which comes from
    /// the news.
    pub(super) fn without_index(&self) -> Self {
        Self {
            fear_greed: None,
            fear_greed_date: None,
            ..self.clone()
        }
    }

    /// Take the index value from research text, when it carries a current
    /// one. Research is untrusted: only a bounded number and a date are read.
    pub fn observe_research(&mut self, context: &str, now: f64) {
        if let Some((value, date)) = parse_fear_greed(context, now)
            && self
                .fear_greed_date
                .as_ref()
                .is_none_or(|known| *known <= date)
        {
            self.fear_greed = Some(value);
            self.fear_greed_date = Some(date);
        }
    }
}

fn fear_greed_is_current(date: &str, now: f64) -> bool {
    if date.len() != "YYYY-MM-DD".len() {
        return false;
    }
    let Some(day) = parse_yyyy_mm_dd_timestamp(date) else {
        return false;
    };
    let today = (now / 86_400.0).floor() as i64;
    (0..=FEAR_GREED_MAX_AGE_DAYS).contains(&(today - day.div_euclid(86_400)))
}

/// The newest current value in text such as
/// `Crypto Fear & Greed Index for 2026-12-30: 10 of 100 (Extreme Fear).`
fn parse_fear_greed(text: &str, now: f64) -> Option<(f64, String)> {
    const MARKER: &str = "Crypto Fear & Greed Index for ";
    text.match_indices(MARKER)
        .filter_map(|(at, _)| {
            let rest = &text[at + MARKER.len()..];
            let (date, rest) = rest.split_once(": ")?;
            let (value, _) = rest.split_once(" of 100")?;
            let value = value.trim().parse::<u8>().ok()?;
            (value <= 100 && fear_greed_is_current(date, now))
                .then(|| (f64::from(value), date.to_string()))
        })
        .max_by(|left, right| left.1.cmp(&right.1))
}

fn market_volatility_pct(features: &HashMap<String, MarketHistoricalFeatures>) -> Option<f64> {
    let values = features
        .iter()
        .filter(|(key, _)| {
            key.to_ascii_uppercase()
                .rsplit(|c: char| c != '/' && !c.is_ascii_alphanumeric())
                .next()
                == Some("BTC/USDT")
        })
        .filter_map(|(_, features)| features.volatility_day_pct)
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect::<Vec<_>>();
    quantile(&values, 0.5)
}

fn trend_pct(overlay: &RegimeOverlayState) -> Option<f64> {
    let evaluation = &overlay.assets.get("BTC")?.evaluation;
    let (close, sma) = evaluation.close.zip(evaluation.sma)?;
    (sma > 0.0 && close > 0.0).then(|| (close / sma - 1.0) * 100.0)
}

/// The bands alternative.me publishes for its index.
pub fn fear_greed_band(value: Option<f64>) -> &'static str {
    match value {
        Some(value) if value < 25.0 => "extreme_fear",
        Some(value) if value < 45.0 => "fear",
        Some(value) if value <= 55.0 => "neutral",
        Some(value) if value <= 75.0 => "greed",
        Some(_) => "extreme_greed",
        None => "unknown",
    }
}

fn trend_band(value: Option<f64>) -> &'static str {
    match value {
        Some(value) if value > 0.0 => "above_average",
        Some(_) => "below_average",
        None => "unknown",
    }
}

/// One resolved result of one tool (an advisor path, a quant arm, a shadow
/// arm), net of fees.
#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub tool: String,
    pub at: f64,
    pub net_bps: f64,
    pub regime: RegimeTags,
}

fn summarise(outcomes: &[&ToolOutcome]) -> Value {
    let values = outcomes.iter().map(|o| o.net_bps).collect::<Vec<_>>();
    let clusters = clusters_by_key(
        outcomes
            .iter()
            .map(|o| (o.at / REPORT_CLUSTER_SECONDS).floor() as i64),
    );
    let interval = cluster_mean_interval(&values, &clusters, 0.95, REPORT_RESAMPLES, 29);
    let wins = values.iter().filter(|value| **value > 0.0).count();
    json!({
        "trades": values.len(),
        "independent_blocks": clusters.len(),
        "mean_net_bps": interval.map(|interval| interval.0),
        "interval_95": interval.map(|interval| [interval.1, interval.2]),
        "win_rate": (!values.is_empty()).then(|| wins as f64 / values.len() as f64),
    })
}

fn split_by(outcomes: &[&ToolOutcome], band: impl Fn(&ToolOutcome) -> &'static str) -> Value {
    let mut groups = BTreeMap::<&str, Vec<&ToolOutcome>>::new();
    for outcome in outcomes {
        groups.entry(band(outcome)).or_default().push(outcome);
    }
    groups
        .into_iter()
        .map(|(band, group)| (band.to_string(), summarise(&group)))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Net result per tool, overall and per regime band. Volatility bands are
/// terciles of the reported outcomes.
pub fn results_by_regime(outcomes: &[ToolOutcome]) -> Value {
    let volatilities = outcomes
        .iter()
        .filter_map(|outcome| outcome.regime.market_volatility_pct)
        .collect::<Vec<_>>();
    let terciles = quantile(&volatilities, 1.0 / 3.0).zip(quantile(&volatilities, 2.0 / 3.0));
    let volatility_band =
        |outcome: &ToolOutcome| match (outcome.regime.market_volatility_pct, terciles) {
            (Some(value), Some((low, _))) if value <= low => "low",
            (Some(value), Some((_, high))) if value <= high => "middle",
            (Some(_), Some(_)) => "high",
            _ => "unknown",
        };
    let mut tools = BTreeMap::<&str, Vec<&ToolOutcome>>::new();
    for outcome in outcomes
        .iter()
        .filter(|outcome| outcome.net_bps.is_finite())
    {
        tools
            .entry(outcome.tool.as_str())
            .or_default()
            .push(outcome);
    }
    let tools = tools
        .into_iter()
        .map(|(tool, outcomes)| {
            let value = json!({
                "all": summarise(&outcomes),
                "fear_greed": split_by(&outcomes, |o| fear_greed_band(o.regime.fear_greed)),
                "trend": split_by(&outcomes, |o| trend_band(o.regime.trend_pct)),
                "market_volatility": split_by(&outcomes, volatility_band),
            });
            (tool.to_string(), value)
        })
        .collect::<serde_json::Map<_, _>>();
    json!({
        "tools": tools,
        "market_volatility_terciles_pct": terciles.map(|(low, high)| [low, high]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::{datalake::market_feature_key, quantitative::regime::RegimeAssetState};

    /// 30 December 2026, 12:00 UTC.
    const NOW: f64 = 1_798_632_000.0;

    #[test]
    fn the_index_is_read_from_research_only_when_well_formed_and_current() {
        let mut tags = RegimeTags::default();
        tags.observe_research(
            "[1] Crypto Fear & Greed Index for 2026-12-29: 14 of 100 (Extreme Fear).\n\
             [2] Crypto Fear & Greed Index for 2026-12-30: 10 of 100 (Extreme Fear).",
            NOW,
        );
        assert_eq!(tags.fear_greed, Some(10.0));
        assert_eq!(tags.fear_greed_date.as_deref(), Some("2026-12-30"));

        // An older value does not replace it; nor do out-of-range, future or
        // malformed ones.
        for text in [
            "Crypto Fear & Greed Index for 2026-12-29: 90 of 100 (Extreme Greed).",
            "Crypto Fear & Greed Index for 2026-12-30: 250 of 100 (Extreme Greed).",
            "Crypto Fear & Greed Index for 2030-01-01: 90 of 100 (Extreme Greed).",
            "Crypto Fear & Greed Index for today: buy now of 100",
        ] {
            tags.observe_research(text, NOW);
            assert_eq!(tags.fear_greed, Some(10.0), "{text}");
        }
        let later = tags.refreshed(
            &HashMap::new(),
            &RegimeOverlayState::default(),
            NOW + 4.0 * 86_400.0,
        );
        assert_eq!(later, RegimeTags::default());
    }

    #[test]
    fn volatility_and_trend_come_from_btc() {
        let mut overlay = RegimeOverlayState::default();
        let mut btc = RegimeAssetState::default();
        btc.evaluation.close = Some(90.0);
        btc.evaluation.sma = Some(100.0);
        overlay.assets.insert("BTC".into(), btc);
        let day = |value: f64| MarketHistoricalFeatures {
            volatility_day_pct: Some(value),
            ..MarketHistoricalFeatures::default()
        };
        let features = HashMap::from([
            (market_feature_key("binance", "BTC/USDT"), day(0.4)),
            (market_feature_key("bitget", "WBTC/USDT"), day(9.0)),
            (market_feature_key("binance", "ETH/USDT"), day(9.0)),
        ]);
        let tags = RegimeTags::default().refreshed(&features, &overlay, NOW);
        assert_eq!(tags.market_volatility_pct, Some(0.4));
        assert!((tags.trend_pct.unwrap() + 10.0).abs() < 1e-9);
    }

    #[test]
    fn results_are_split_by_tool_and_band_with_clustered_intervals() {
        let outcome = |tool: &str, hour: usize, net_bps: f64, fear_greed: f64| ToolOutcome {
            tool: tool.into(),
            at: NOW + hour as f64 * 3_600.0,
            net_bps,
            regime: RegimeTags {
                fear_greed: Some(fear_greed),
                ..RegimeTags::default()
            },
        };
        let mut outcomes = Vec::new();
        for hour in 0..48 {
            outcomes.push(outcome("quant", hour, -50.0, 10.0));
            outcomes.push(outcome("reversal", hour, 20.0, 80.0));
        }
        let report = results_by_regime(&outcomes);
        let quant = &report["tools"]["quant"];
        assert_eq!(quant["all"]["trades"], 48);
        assert_eq!(quant["all"]["independent_blocks"], 12);
        assert_eq!(quant["fear_greed"]["extreme_fear"]["mean_net_bps"], -50.0);
        assert!(quant["fear_greed"]["extreme_greed"].is_null());
        let reversal = &report["tools"]["reversal"];
        assert_eq!(reversal["fear_greed"]["extreme_greed"]["trades"], 48);
        assert_eq!(reversal["trend"]["unknown"]["win_rate"], 1.0);
    }
}
