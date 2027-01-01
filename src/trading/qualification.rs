//! Persistent paper-trading qualification for live execution.
//!
//! Paper mode runs every read-only freshness, balance, economics, repricing,
//! and target-selection gate. Only the external OctoBot mutation is omitted.
//! Regime-overlay orders recorded as paper intents count too, under their own
//! `regime_<kind>|<venue>|<pair>|<stage>` keys, unless
//! `trading.quantitative.regime_overlay.paper_intents_qualify` is false. They
//! pass the same execution gates except the per-trade net-edge checks, which
//! overlay orders never face live either.
//! Qualification belongs to the running build revision, so deploying new code
//! deliberately requires a fresh paper observation window.
//!
//! The window opens at the build's first completed evaluation, not at its
//! first paper intent, so the evaluations of a build whose signals hold count
//! too. Evaluations alone never qualify a build: the distinct intents are
//! still needed, and only an observed intent grants the qualification.
//!
//! A decision the advisor risk gate stopped runs the same read-only checks as
//! a *gated shadow* and counts too: it proves the same path. Set
//! `trading.paper_qualification_require_ungated_intent` to demand at least one
//! intent that no gate stopped as well. It is off by default; the execution
//! monitor ([`super::evidence`]) says when the data give a reason to use it.
//!
//! A qualification ends after its validity, and a new one cannot be earned
//! while it lasts: real orders leave no paper intents. So the operator is told
//! before the end, as early as a new qualification has taken at the longest
//! ([`PaperQualificationState::requalification_seconds`]), and again when it
//! has ended.

use std::collections::{BTreeMap, HashMap};

use super::evidence::SOURCE_SIGNAL;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PaperQualificationState {
    pub build_revision: String,
    pub started_at: Option<f64>,
    pub last_observation_at: Option<f64>,
    pub qualified_at: Option<f64>,
    /// Lifetime evaluation counter captured when this build is first observed:
    /// at its first completed evaluation, or at an intent before that. Only
    /// evaluations completed by the current build count toward qualification.
    pub evaluation_count_at_start: u64,
    pub observed_evaluations: u64,
    pub validated_intents: u64,
    pub duplicate_intents_rejected: u64,
    /// `validated_intents` per source (signal, regime overlay, gated shadow).
    pub validated_by_source: BTreeMap<String, u64>,
    /// The first validated intent of this window, and the one that completed
    /// the required number.
    pub first_intent_at: Option<f64>,
    pub intents_complete_at: Option<f64>,
    /// The end of the qualification that this window follows, until reported.
    pub unreported_end_at: Option<f64>,
    /// The operator has been told that this qualification ends soon.
    pub end_announced: bool,
    recent_intents: HashMap<String, f64>,
}

/// When evaluations completed, whichever build ran them. Kept for one validity
/// period, and never fewer than one count needs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvaluationTimes {
    completed_at: Vec<f64>,
}

impl EvaluationTimes {
    pub fn record(&mut self, now: f64, policy: PaperQualificationPolicy) {
        // Times after `now` come from a clock that has been set back.
        self.completed_at.retain(|at| *at <= now);
        self.completed_at.push(now);
        let needed = usize::try_from(policy.min_evaluations)
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        let surplus = self.completed_at.len().saturating_sub(needed);
        let old = self.completed_at[..surplus]
            .iter()
            .take_while(|at| now - **at > policy.validity_seconds)
            .count();
        self.completed_at.drain(..old);
    }

    /// The longest time in which this many evaluations followed on another.
    fn longest(&self, evaluations: u64) -> Option<f64> {
        let steps = usize::try_from(evaluations).ok()?;
        self.completed_at
            .windows(steps.checked_add(1)?)
            .map(|times| times[steps] - times[0])
            .max_by(f64::total_cmp)
    }
}

/// What the operator is told about a qualification, once each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QualificationNotice {
    EndsSoon {
        ends_at: f64,
        requalification_seconds: f64,
    },
    Ended {
        ended_at: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct PaperQualificationPolicy {
    pub min_evaluations: u64,
    pub min_validated_intents: u64,
    pub validity_seconds: f64,
    pub intent_lease_seconds: f64,
    /// Also require one intent from a signal that no gate stopped.
    pub require_ungated_intent: bool,
}

impl PaperQualificationState {
    /// Records a completed evaluation of `revision`; `evaluation_count` is the
    /// lifetime counter with that evaluation included. Returns `true` when it
    /// opened a window: at the first evaluation of a new revision, or at the
    /// first one after the qualification expired. It never grants
    /// qualification, which takes an observed intent.
    pub fn observe_evaluation(
        &mut self,
        revision: &str,
        evaluation_count: u64,
        now: f64,
        policy: PaperQualificationPolicy,
    ) -> bool {
        self.advance_window(revision, evaluation_count, now, policy)
    }

    /// Records an intent after every read-only execution gate has succeeded.
    /// Returns `true` for a new paper intent and `false` for a duplicate.
    pub fn observe_intent(
        &mut self,
        source: &str,
        revision: &str,
        intent_key: &str,
        evaluation_count: u64,
        now: f64,
        policy: PaperQualificationPolicy,
    ) -> bool {
        self.advance_window(revision, evaluation_count, now, policy);
        self.last_observation_at = Some(now);
        self.recent_intents
            .retain(|_, expires_at| *expires_at > now);

        let is_new = !self.recent_intents.contains_key(intent_key);
        if is_new {
            self.validated_intents = self.validated_intents.saturating_add(1);
            self.first_intent_at.get_or_insert(now);
            if self.validated_intents >= policy.min_validated_intents {
                self.intents_complete_at.get_or_insert(now);
            }
            *self
                .validated_by_source
                .entry(source.to_string())
                .or_default() += 1;
            self.recent_intents.insert(
                intent_key.to_string(),
                now + policy.intent_lease_seconds.max(1.0),
            );
        } else {
            self.duplicate_intents_rejected = self.duplicate_intents_rejected.saturating_add(1);
        }
        if self.meets_counts(policy) {
            self.qualified_at.get_or_insert(now);
        }
        is_new
    }

    pub fn is_qualified(&self, revision: &str, now: f64, policy: PaperQualificationPolicy) -> bool {
        self.build_revision == revision
            && self.meets_counts(policy)
            && self
                .qualified_at
                .is_some_and(|qualified_at| now - qualified_at <= policy.validity_seconds.max(1.0))
    }

    pub fn ends_at(&self, policy: PaperQualificationPolicy) -> Option<f64> {
        self.qualified_at
            .map(|qualified_at| qualified_at + policy.validity_seconds.max(1.0))
    }

    /// How long a new qualification may take once a signal is there, measured
    /// on the operation itself: the longest time the required evaluations
    /// took, plus the time this window needed from its first validated intent
    /// to the last one required. `None` while either has not been seen.
    pub fn requalification_seconds(
        &self,
        evaluations: &EvaluationTimes,
        policy: PaperQualificationPolicy,
    ) -> Option<f64> {
        let intents = self.intents_complete_at? - self.first_intent_at?;
        Some(evaluations.longest(policy.min_evaluations)? + intents.max(0.0))
    }

    /// Whether the qualification ends sooner than a new one could be earned.
    pub fn ends_soon(
        &self,
        revision: &str,
        evaluations: &EvaluationTimes,
        now: f64,
        policy: PaperQualificationPolicy,
    ) -> bool {
        self.is_qualified(revision, now, policy)
            && self
                .ends_at(policy)
                .zip(self.requalification_seconds(evaluations, policy))
                .is_some_and(|(ends_at, needed)| ends_at - now <= needed)
    }

    /// The notice that is due now, if any. Each is returned once.
    pub fn take_notice(
        &mut self,
        revision: &str,
        evaluations: &EvaluationTimes,
        now: f64,
        policy: PaperQualificationPolicy,
    ) -> Option<QualificationNotice> {
        if let Some(ended_at) = self.unreported_end_at.take() {
            return Some(QualificationNotice::Ended { ended_at });
        }
        if self.end_announced || !self.ends_soon(revision, evaluations, now, policy) {
            return None;
        }
        let notice = QualificationNotice::EndsSoon {
            ends_at: self.ends_at(policy)?,
            requalification_seconds: self.requalification_seconds(evaluations, policy)?,
        };
        self.end_announced = true;
        Some(notice)
    }

    fn meets_counts(&self, policy: PaperQualificationPolicy) -> bool {
        self.observed_evaluations >= policy.min_evaluations
            && self.validated_intents >= policy.min_validated_intents
            && (!policy.require_ungated_intent
                || self.validated_by_source.contains_key(SOURCE_SIGNAL))
    }

    /// Opens a fresh window for a new revision or after expiry, else advances
    /// the evaluations seen in the current one. Returns `true` for a new window.
    fn advance_window(
        &mut self,
        revision: &str,
        evaluation_count: u64,
        now: f64,
        policy: PaperQualificationPolicy,
    ) -> bool {
        // Expired evidence may be renewed only by completing a fresh paper
        // window; historical counts never roll into the replacement window.
        let expired = self
            .qualified_at
            .is_some_and(|qualified_at| now - qualified_at > policy.validity_seconds.max(1.0));
        let opened = self.build_revision != revision || expired;
        if opened {
            let ended_at = self.ends_at(policy).filter(|_| expired);
            self.start_window(revision, evaluation_count, now);
            self.unreported_end_at = ended_at;
        }
        self.observed_evaluations = self
            .observed_evaluations
            .max(evaluation_count.saturating_sub(self.evaluation_count_at_start));
        opened
    }

    fn start_window(&mut self, revision: &str, evaluation_count: u64, now: f64) {
        *self = Self {
            build_revision: revision.to_string(),
            started_at: Some(now),
            evaluation_count_at_start: evaluation_count,
            ..Self::default()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> PaperQualificationPolicy {
        PaperQualificationPolicy {
            min_evaluations: 3,
            min_validated_intents: 2,
            validity_seconds: 100.0,
            intent_lease_seconds: 10.0,
            require_ungated_intent: false,
        }
    }

    #[test]
    fn the_strict_switch_wants_an_intent_no_gate_stopped() {
        let strict = PaperQualificationPolicy {
            require_ungated_intent: true,
            ..policy()
        };
        let mut state = PaperQualificationState::default();
        state.observe_intent("gated_shadow", "rev-a", "buy:x", 5, 10.0, strict);
        state.observe_intent("regime_overlay", "rev-a", "sell:y", 9, 11.0, strict);
        assert!(!state.is_qualified("rev-a", 11.0, strict));

        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:z", 10, 12.0, strict);
        assert!(state.is_qualified("rev-a", 12.0, strict));
        assert_eq!(state.validated_by_source["gated_shadow"], 1);

        // Without the switch the substitutes are enough.
        let mut state = PaperQualificationState::default();
        state.observe_intent("gated_shadow", "rev-a", "buy:x", 5, 10.0, policy());
        state.observe_intent("regime_overlay", "rev-a", "sell:y", 9, 11.0, policy());
        assert!(state.is_qualified("rev-a", 11.0, policy()));
    }

    #[test]
    fn qualification_requires_counts_and_rejects_duplicate_intents() {
        let mut state = PaperQualificationState::default();
        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 2, 10.0, policy()));
        assert!(!state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 5, 11.0, policy()));
        assert_eq!(state.duplicate_intents_rejected, 1);
        assert!(!state.is_qualified("rev-a", 11.0, policy()));

        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 5, 12.0, policy()));
        assert!(state.is_qualified("rev-a", 12.0, policy()));
        assert!(!state.is_qualified("rev-a", 200.0, policy()));
    }

    #[test]
    fn new_build_revision_requires_fresh_paper_evidence() {
        let mut state = PaperQualificationState::default();
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 3, 10.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 6, 11.0, policy());
        assert!(state.is_qualified("rev-a", 11.0, policy()));

        state.observe_intent(SOURCE_SIGNAL, "rev-b", "buy:z", 10, 12.0, policy());
        assert_eq!(state.build_revision, "rev-b");
        assert_eq!(state.evaluation_count_at_start, 10);
        assert_eq!(state.observed_evaluations, 0);
        assert_eq!(state.validated_intents, 1);
        assert!(!state.is_qualified("rev-b", 12.0, policy()));

        state.observe_intent(SOURCE_SIGNAL, "rev-b", "sell:z", 13, 13.0, policy());
        assert_eq!(state.observed_evaluations, 3);
        assert!(state.is_qualified("rev-b", 13.0, policy()));
    }

    #[test]
    fn expired_qualification_requires_a_complete_fresh_window() {
        let mut state = PaperQualificationState::default();
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 10, 10.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 13, 11.0, policy());
        assert!(state.is_qualified("rev-a", 11.0, policy()));

        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:z", 200, 112.0, policy());
        assert_eq!(state.evaluation_count_at_start, 200);
        assert_eq!(state.observed_evaluations, 0);
        assert_eq!(state.validated_intents, 1);
        assert!(!state.is_qualified("rev-a", 112.0, policy()));

        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:z", 203, 113.0, policy());
        assert!(state.is_qualified("rev-a", 113.0, policy()));
    }

    /// Evaluations at `times`, the second intent right before the last one.
    fn qualified_after(times: &[f64]) -> (PaperQualificationState, EvaluationTimes, u64) {
        let mut state = PaperQualificationState::default();
        let mut evaluations = EvaluationTimes::default();
        let (last, earlier) = times.split_last().unwrap();
        let mut count = 0;
        for at in earlier {
            count += 1;
            state.observe_evaluation("rev-a", count, *at, policy());
            evaluations.record(*at, policy());
        }
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", count, last - 8.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", count + 1, *last, policy());
        count += 1;
        state.observe_evaluation("rev-a", count, *last, policy());
        evaluations.record(*last, policy());
        (state, evaluations, count)
    }

    #[test]
    fn the_operator_hears_of_the_end_as_early_as_a_new_count_may_take() {
        // Three evaluations took 45 s at the longest, the intents 8 s.
        let (mut state, mut evaluations, mut count) =
            qualified_after(&[0.0, 10.0, 20.0, 45.0, 55.0, 60.0]);
        assert_eq!(state.ends_at(policy()), Some(160.0));
        assert_eq!(
            state.requalification_seconds(&evaluations, policy()),
            Some(53.0)
        );
        let mut notices = Vec::new();
        for now in [70.0, 80.0, 90.0, 100.0, 106.0, 107.0, 120.0, 160.0] {
            count += 1;
            state.observe_evaluation("rev-a", count, now, policy());
            evaluations.record(now, policy());
            if let Some(notice) = state.take_notice("rev-a", &evaluations, now, policy()) {
                notices.push((now, notice));
            }
        }
        let soon = QualificationNotice::EndsSoon {
            ends_at: 160.0,
            requalification_seconds: 53.0,
        };
        assert_eq!(notices, [(107.0, soon)], "once, and not a second earlier");

        // The end is reported once too, whoever opens the next window.
        let ended = Some(QualificationNotice::Ended { ended_at: 160.0 });
        let mut by_intent = state.clone();
        assert!(state.observe_evaluation("rev-a", count + 1, 170.0, policy()));
        by_intent.observe_intent(SOURCE_SIGNAL, "rev-a", "z", count + 1, 169.0, policy());
        assert!(!by_intent.observe_evaluation("rev-a", count + 1, 170.0, policy()));
        for mut state in [state, by_intent] {
            let mut next = || state.take_notice("rev-a", &evaluations, 170.0, policy());
            assert_eq!((next(), next()), (ended, None));
        }
    }

    #[test]
    fn nothing_is_announced_without_a_qualification_or_a_measurement() {
        let times = [0.0, 10.0, 20.0, 45.0, 55.0, 60.0];
        let (qualified, evaluations, count) = qualified_after(&times);
        let at_the_end = 159.0;
        assert!(qualified.ends_soon("rev-a", &evaluations, at_the_end, policy()));
        assert!(!qualified.ends_soon("rev-b", &evaluations, at_the_end, policy()));
        assert!(!qualified.ends_soon("rev-a", &EvaluationTimes::default(), at_the_end, policy()));
        assert!(!qualified.ends_soon("rev-a", &evaluations, 161.0, policy()));

        // A new build ends the qualification of the old one. Whoever deploys
        // it knows, so there is no notice.
        let mut replaced = qualified;
        assert!(replaced.observe_evaluation("rev-b", count + 1, 70.0, policy()));
        assert_eq!(
            replaced.take_notice("rev-b", &evaluations, 70.0, policy()),
            None
        );
        assert!(!replaced.end_announced);
    }

    #[test]
    fn the_evaluation_times_cover_one_validity_and_at_least_one_count() {
        let mut times = EvaluationTimes::default();
        assert_eq!(times.longest(3), None);
        for at in [0.0, 50.0, 60.0, 70.0] {
            times.record(at, policy());
        }
        assert_eq!(times.longest(3), Some(70.0));
        // The long gap leaves with the validity of 100 s ...
        times.record(100.0, policy());
        assert_eq!(times.longest(3), Some(70.0));
        times.record(101.0, policy());
        assert_eq!(times.longest(3), Some(50.0));
        // ... but one full count stays, however old it is.
        times.record(1_000.0, policy());
        assert_eq!(times.completed_at, [70.0, 100.0, 101.0, 1_000.0]);
        // A clock that is set back leaves no time in the future.
        times.record(500.0, policy());
        assert_eq!(times.completed_at, [70.0, 100.0, 101.0, 500.0]);
    }

    #[test]
    fn the_window_opens_at_the_first_completed_evaluation() {
        let mut state = PaperQualificationState::default();
        assert!(state.observe_evaluation("rev-a", 41, 10.0, policy()));
        assert_eq!(state.build_revision, "rev-a");
        assert_eq!(state.started_at, Some(10.0));
        assert_eq!(state.evaluation_count_at_start, 41);
        assert_eq!(state.observed_evaluations, 0);
        // Later evaluations count, and do not move the start.
        assert!(!state.observe_evaluation("rev-a", 42, 11.0, policy()));
        assert!(!state.observe_evaluation("rev-a", 43, 12.0, policy()));
        assert_eq!(state.started_at, Some(10.0));
        assert_eq!(state.evaluation_count_at_start, 41);
        assert_eq!(state.observed_evaluations, 2);

        // The first intent joins the open window. The evaluations are there,
        // the second distinct intent is not.
        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 44, 13.0, policy()));
        assert_eq!(state.evaluation_count_at_start, 41);
        assert_eq!(state.observed_evaluations, 3);
        assert!(!state.is_qualified("rev-a", 13.0, policy()));
        assert!(!state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 44, 14.0, policy()));
        assert!(!state.is_qualified("rev-a", 14.0, policy()), "a duplicate");
        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 44, 15.0, policy()));
        assert!(state.is_qualified("rev-a", 15.0, policy()));
        assert_eq!(state.qualified_at, Some(15.0));
    }

    #[test]
    fn evaluations_alone_never_qualify() {
        let mut state = PaperQualificationState::default();
        for count in 1..=500 {
            state.observe_evaluation("rev-a", count, count as f64, policy());
            assert!(!state.is_qualified("rev-a", count as f64, policy()));
        }
        assert_eq!(state.observed_evaluations, 499);
        assert_eq!(state.qualified_at, None);

        // Enough intents but one evaluation short: not qualified either, and
        // the evaluation that completes the count leaves it to an intent.
        let mut state = PaperQualificationState::default();
        state.observe_evaluation("rev-a", 10, 1.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 12, 2.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 12, 3.0, policy());
        assert_eq!(state.observed_evaluations, 2);
        assert!(!state.is_qualified("rev-a", 3.0, policy()));
        state.observe_evaluation("rev-a", 13, 4.0, policy());
        assert_eq!(state.observed_evaluations, 3);
        assert!(!state.is_qualified("rev-a", 4.0, policy()));
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 13, 5.0, policy());
        assert!(state.is_qualified("rev-a", 5.0, policy()));
    }

    #[test]
    fn evaluations_and_intents_of_the_previous_build_never_count() {
        let mut state = PaperQualificationState::default();
        state.observe_evaluation("rev-a", 1, 1.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 50, 2.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 90, 3.0, policy());
        assert!(state.is_qualified("rev-a", 3.0, policy()));

        // The lifetime counter carries on; the new build starts from it.
        assert!(state.observe_evaluation("rev-b", 91, 4.0, policy()));
        assert_eq!(state.evaluation_count_at_start, 91);
        assert_eq!(state.observed_evaluations, 0);
        assert_eq!(state.validated_intents, 0);
        assert!(state.validated_by_source.is_empty());
        assert_eq!(state.qualified_at, None);
        assert!(!state.is_qualified("rev-a", 4.0, policy()));
        assert!(!state.is_qualified("rev-b", 4.0, policy()));

        // The same keys are new intents for the new build, and it still needs
        // its own evaluations.
        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-b", "buy:x", 93, 5.0, policy()));
        assert!(state.observe_intent(SOURCE_SIGNAL, "rev-b", "sell:y", 93, 6.0, policy()));
        assert_eq!(state.observed_evaluations, 2);
        assert!(!state.is_qualified("rev-b", 6.0, policy()));
        state.observe_intent(SOURCE_SIGNAL, "rev-b", "sell:y", 94, 7.0, policy());
        assert!(state.is_qualified("rev-b", 7.0, policy()));

        // Going back to the old build is a new revision again.
        assert!(state.observe_evaluation("rev-a", 95, 8.0, policy()));
        assert_eq!(state.observed_evaluations, 0);
        assert!(!state.is_qualified("rev-a", 8.0, policy()));
    }

    #[test]
    fn an_expired_window_is_replaced_by_a_complete_fresh_one() {
        let mut state = PaperQualificationState::default();
        state.observe_evaluation("rev-a", 10, 9.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 12, 10.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 13, 11.0, policy());
        assert!(state.is_qualified("rev-a", 111.0, policy()));

        // Within the validity an evaluation neither renews nor extends it.
        assert!(!state.observe_evaluation("rev-a", 60, 111.0, policy()));
        assert_eq!(state.qualified_at, Some(11.0));
        assert!(!state.is_qualified("rev-a", 111.5, policy()));

        // The first evaluation after expiry opens an empty window.
        assert!(state.observe_evaluation("rev-a", 61, 112.0, policy()));
        assert_eq!(state.evaluation_count_at_start, 61);
        assert_eq!(state.observed_evaluations, 0);
        assert_eq!(state.validated_intents, 0);
        assert_eq!(state.qualified_at, None);

        // Both counts are needed again in full.
        state.observe_evaluation("rev-a", 90, 113.0, policy());
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "buy:x", 90, 114.0, policy());
        assert!(!state.is_qualified("rev-a", 114.0, policy()));
        state.observe_intent(SOURCE_SIGNAL, "rev-a", "sell:y", 90, 115.0, policy());
        assert!(state.is_qualified("rev-a", 115.0, policy()));
    }
}
