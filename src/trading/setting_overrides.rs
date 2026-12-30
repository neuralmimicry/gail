//! Which decision settings were changed while Gail runs, by whom and when.
//!
//! A runtime change takes effect at once and does not restart the paper
//! qualification window: only the build, the models and the configuration
//! file do. This record makes such a change visible beside the window.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::config::TradingConfigOverride;

/// Settings the backtest auto-tuning may change.
pub const AUTO_TUNED_SETTINGS: [&str; 6] = [
    "fuzzy_confidence_threshold",
    "fuzzy_weight",
    "micro_trade_max_usd",
    "micro_trade_min_usd",
    "decision_roi_feedback_max_confidence_penalty",
    "decision_roi_feedback_max_signal_adjustment",
];

const CHANGES_KEPT: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverrideSource {
    /// `POST /v1/trading/config`.
    Operator,
    /// A backtest tuning trial, or its reversal.
    AutoTuning,
    /// A venue's minimum order size.
    VenueMinimum,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettingChange {
    pub at: f64,
    pub setting: String,
    /// `null`: the configured value applies again.
    pub value: Value,
    pub source: OverrideSource,
}

/// Persisted as `TradingState::setting_changes`, oldest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SettingChanges {
    pub changes: Vec<SettingChange>,
}

fn settings(overrides: Option<&TradingConfigOverride>) -> Map<String, Value> {
    match overrides.map(serde_json::to_value) {
        Some(Ok(Value::Object(fields))) => fields
            .into_iter()
            .filter(|(_, value)| !value.is_null())
            .collect(),
        _ => Map::new(),
    }
}

impl SettingChanges {
    /// Record each setting that differs between two sets of overrides.
    pub fn record(
        &mut self,
        before: Option<&TradingConfigOverride>,
        after: Option<&TradingConfigOverride>,
        source: OverrideSource,
        at: f64,
    ) {
        let (before, after) = (settings(before), settings(after));
        let cleared = before
            .keys()
            .filter(|setting| !after.contains_key(*setting))
            .map(|setting| (setting, Value::Null));
        let set = after
            .iter()
            .filter(|(setting, value)| before.get(*setting) != Some(*value))
            .map(|(setting, value)| (setting, value.clone()));
        self.changes
            .extend(cleared.chain(set).map(|(setting, value)| SettingChange {
                at,
                setting: setting.clone(),
                value,
                source,
            }));
        let excess = self.changes.len().saturating_sub(CHANGES_KEPT);
        self.changes.drain(..excess);
    }

    /// The overrides in force and the changes since the paper window opened.
    /// An override older than this record has no time and no source.
    pub fn report(
        &self,
        overrides: Option<&TradingConfigOverride>,
        window_started_at: Option<f64>,
    ) -> Value {
        let active = settings(overrides)
            .into_iter()
            .map(|(setting, value)| {
                let last = self
                    .changes
                    .iter()
                    .rev()
                    .find(|change| change.setting == setting);
                json!({
                    "setting": setting,
                    "value": value,
                    "changed_at": last.map(|change| change.at),
                    "source": last.map(|change| change.source),
                })
            })
            .collect::<Vec<_>>();
        let in_window = self
            .changes
            .iter()
            .filter(|change| window_started_at.is_some_and(|started| change.at >= started))
            .collect::<Vec<_>>();
        json!({
            "active": active,
            "changed_since_window_opened": in_window,
            "restarts_the_window": false,
            "auto_tuning_can_change": AUTO_TUNED_SETTINGS,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_is_recorded_with_its_source_and_time() {
        let first = TradingConfigOverride {
            fuzzy_weight: Some(0.3),
            max_open_positions: Some(5),
            ..Default::default()
        };
        let second = TradingConfigOverride {
            fuzzy_weight: Some(0.2),
            ..Default::default()
        };
        let mut record = SettingChanges::default();
        record.record(None, Some(&first), OverrideSource::Operator, 10.0);
        record.record(Some(&first), Some(&first), OverrideSource::Operator, 15.0);
        record.record(
            Some(&first),
            Some(&second),
            OverrideSource::AutoTuning,
            20.0,
        );
        let seen = record
            .changes
            .iter()
            .map(|change| (change.at, change.setting.as_str(), change.value.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            seen,
            vec![
                (10.0, "fuzzy_weight", json!(0.3)),
                (10.0, "max_open_positions", json!(5)),
                (20.0, "max_open_positions", Value::Null),
                (20.0, "fuzzy_weight", json!(0.2)),
            ]
        );

        let report = record.report(Some(&second), Some(12.0));
        assert_eq!(
            report["active"],
            json!([{
                "setting": "fuzzy_weight",
                "value": 0.2,
                "changed_at": 20.0,
                "source": "auto_tuning",
            }])
        );
        assert_eq!(
            report["changed_since_window_opened"]
                .as_array()
                .map(Vec::len),
            Some(2)
        );
        // No window yet: nothing changed in it.
        assert_eq!(
            record.report(Some(&second), None)["changed_since_window_opened"],
            json!([])
        );
    }

    #[test]
    fn setting_the_overrides_records_the_change() {
        let mut state = crate::trading::state::TradingState::new(10, 10);
        let overrides = TradingConfigOverride {
            fuzzy_weight: Some(0.3),
            ..Default::default()
        };
        state.set_config_overrides(Some(overrides.clone()), OverrideSource::VenueMinimum);
        assert_eq!(state.config_overrides, Some(overrides));
        let changes = &state.setting_changes.changes;
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].setting, "fuzzy_weight");
        assert_eq!(changes[0].source, OverrideSource::VenueMinimum);
        assert!(changes[0].at > 0.0);
    }

    #[test]
    fn an_override_older_than_the_record_is_still_listed() {
        let overrides = TradingConfigOverride {
            target_currencies: Some(vec!["BTC/USDT".to_string()]),
            ..Default::default()
        };
        let report = SettingChanges::default().report(Some(&overrides), Some(1.0));
        assert_eq!(report["active"][0]["setting"], "target_currencies");
        assert_eq!(report["active"][0]["changed_at"], Value::Null);
    }

    #[test]
    fn the_record_is_bounded() {
        let mut record = SettingChanges::default();
        for step in 0..500_usize {
            let overrides = TradingConfigOverride {
                max_open_positions: Some(step + 1),
                ..Default::default()
            };
            record.record(None, Some(&overrides), OverrideSource::Operator, 1.0);
        }
        assert_eq!(record.changes.len(), CHANGES_KEPT);
        assert_eq!(record.changes.last().unwrap().value, json!(500));
    }
}
