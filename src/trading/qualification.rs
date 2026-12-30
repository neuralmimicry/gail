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
    recent_intents: HashMap<String, f64>,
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
            self.start_window(revision, evaluation_count, now);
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
