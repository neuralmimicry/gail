//! The human-readable datasheet of a dataset version, rendered from its
//! manifest (so the two cannot disagree), ending with the approval
//! checklist.

use std::fmt::Write as _;

use super::{Manifest, utc};

fn opt(value: Option<f64>, digits: usize) -> String {
    value.map_or_else(|| "n/a".into(), |value| format!("{value:.digits$}"))
}

fn ts(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".into(), utc)
}

fn yes(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

pub fn render(manifest: &Manifest) -> String {
    let mut out = String::new();
    let plan = &manifest.split_plan;
    let lineage = &manifest.lineage;
    let rows = &manifest.settings.rows;
    let _ = writeln!(out, "# Datasheet: {}\n", manifest.dataset_id);
    let _ = writeln!(
        out,
        "Format `{}`. Data-use permission: **{}**. Approval: **{}**.\n",
        manifest.format,
        if manifest.permitted {
            "granted"
        } else {
            "not granted"
        },
        manifest.approval.state
    );

    let _ = writeln!(out, "## Motivation and scope\n");
    let _ = writeln!(
        out,
        "Point-in-time rows of Gail's trading advisories (the advisor's recorded prompt, verbatim), each \
         labelled with the realised spot outcome {:.0} s later after round-trip cost, for training and \
         judging an advisory model (a LoRA trainer reads `messages`/`target`; Gail's ELM reads \
         `elm_quant_net_edge.json`). Rows without a recorded prompt are excluded.\n",
        rows.horizon_seconds
    );

    let _ = writeln!(out, "## Sources and lineage\n");
    let _ = writeln!(out, "| Input | Source | Rows | First | Last | sha256 |");
    let _ = writeln!(out, "|---|---|---:|---|---|---|");
    let _ = writeln!(
        out,
        "| Advisory ledger | {} | {} | {} | {} | `{}` |",
        lineage.sources.ledger,
        lineage.ledger_rows,
        ts(lineage.ledger_first_ts),
        ts(lineage.ledger_last_ts),
        lineage.ledger_sha256
    );
    let _ = writeln!(
        out,
        "| Market lake | {} | {} | {} | {} | `{}` |",
        lineage.sources.lake,
        lineage.lake_rows,
        ts(lineage.lake_first_ts),
        ts(lineage.lake_last_ts),
        lineage.lake_sha256
    );
    let _ = writeln!(
        out,
        "| Realised fills | {} | {} | | | `{}` |\n",
        lineage.sources.fills, lineage.fills_rows, lineage.fills_sha256
    );
    let _ = writeln!(
        out,
        "Built as of {} from code `{}` (build {}). Command: `{}`.\n",
        manifest.build.as_of_utc,
        manifest.build.code_commit,
        manifest.build.build_version,
        manifest.build.command
    );

    let _ = writeln!(out, "## Licences\n");
    let _ = writeln!(
        out,
        "**{}** (policy of {}).\n",
        manifest.licence.restriction, manifest.licence.policy
    );
    let _ = writeln!(out, "| Source | Status | Restriction | Rows |");
    let _ = writeln!(out, "|---|---|---|---:|");
    for source in &manifest.licence.sources {
        let _ = writeln!(
            out,
            "| `{}`: {} | {} | {} | {} |",
            source.id,
            source.description,
            source.status,
            source.restriction.as_deref().unwrap_or("none"),
            source.rows
        );
    }
    let _ = writeln!(
        out,
        "\nEvery `{}` feature is derived from the venue ticker in the market lake and carries the licence of \
         the row's venue.\n",
        manifest.feature_schema.id
    );
    for restriction in &manifest.licence.restrictions {
        let _ = writeln!(out, "- **Restriction:** {restriction}");
    }
    if !manifest.licence.restrictions.is_empty() {
        let _ = writeln!(out);
    }

    let _ = writeln!(out, "## Labels\n");
    let _ = writeln!(
        out,
        "Entry: the last real observation at or before the decision, within {:.0} s; exit: the first real \
         observation at or after decision + {:.0} s, within {:.0} s. A stale entry drops the row; a stale exit \
         moves to the next real observation. Cost = 2 x (fee {:.1} bps + slippage) per round trip. Label = the \
         realised-best executable action (a spot sell needs a holding of at least ${:.0}); ties go to hold. \
         Zero returns are kept.\n",
        rows.entry_tolerance_seconds,
        rows.horizon_seconds,
        rows.exit_tolerance_seconds,
        rows.fee_bps_per_side,
        rows.sell_min_holding_usd
    );
    let _ = writeln!(
        out,
        "Staleness rule: {}.\n",
        manifest.quality.staleness.rule
    );
    let slip = &manifest.slippage;
    let _ = writeln!(
        out,
        "Slippage: {}. {} fills seen, {} usable observations; rows by source: {:?}.\n",
        slip.method, slip.fills_seen, slip.fill_observations, slip.rows_by_source
    );

    let _ = writeln!(out, "## Splits\n");
    let _ = writeln!(
        out,
        "{}. Purge gap {:.0} s (horizon + exit tolerance) between splits. Independent decisions: {}; sigma \
         {} bps; delta {} bps ({}); required per evaluation split {}; power sufficient: {}; held-out \
         detects {} bps per decision (one-sided alpha 0.05, power 0.8, conventions).\n",
        plan.method,
        plan.purge_seconds,
        plan.independent_decisions,
        opt(plan.sigma_bps, 1),
        opt(plan.delta_bps, 2),
        plan.delta_source,
        plan.n_required_per_eval_split
            .map_or_else(|| "n/a".into(), |value| value.to_string()),
        yes(plan.power_sufficient),
        opt(plan.heldout_mde_bps, 1)
    );
    let _ = writeln!(
        out,
        "| Split | Rows | Independent | Observations | Symbols | From | To | Labels | Served model | Zero returns | Repeat-touched | Personal trading only |"
    );
    let _ = writeln!(
        out,
        "|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|"
    );
    for (name, counts) in &manifest.splits {
        let _ = writeln!(
            out,
            "| {name} | {} | {} | {} | {} | {} | {} | {:?} | {:?} | {} | {} | {} |",
            counts.rows,
            counts.independent_decisions,
            counts.unique_observations,
            counts.symbols,
            ts(counts.first_ts),
            ts(counts.last_ts),
            counts.labels,
            counts.incumbent,
            counts.exact_zero_returns,
            counts.repeat_touched,
            counts.personal_trading_only_rows
        );
    }
    let _ = writeln!(out, "\nExcluded: {:?}.\n", manifest.exclusions);

    let _ = writeln!(out, "## Regime coverage\n");
    let _ = writeln!(
        out,
        "Fear & Greed classes and realised volatility are recorded per row (`regime`). Challenge regime tags: {}.\n",
        manifest.e2.regime_method
    );

    let _ = writeln!(out, "## Quality checks\n");
    let quality = &manifest.quality;
    let _ = writeln!(
        out,
        "- Duplicate recorded answers folded into one prompt: {}; duplicate row ids: {}; rows sharing one \
         observation: {}.",
        quality.duplicate_answers, quality.duplicate_ids, quality.rows_sharing_an_observation
    );
    let _ = writeln!(
        out,
        "- Staleness: {} of {} lake rows are proven repeats; stale-entry rows dropped: {}; repeat-touched rows \
         kept and tagged: {}.",
        quality.staleness.proven_repeats,
        quality.staleness.samples,
        quality.stale_entry_rows,
        quality.repeat_touched_rows
    );
    let _ = writeln!(
        out,
        "- Exact-zero returns: {} ({} of rows), kept as real outcomes.",
        quality.exact_zero_returns,
        quality
            .exact_zero_share
            .map_or_else(|| "n/a".into(), |share| format!("{:.1} %", share * 100.0))
    );
    let _ = writeln!(
        out,
        "- Missing feature values: {:?}; rows without lake features: {}; missing prompt fields: {:?}.",
        quality.missing_feature_values,
        quality.rows_without_features,
        quality.missing_prompt_features
    );
    let _ = writeln!(out, "\nKnown gaps:\n");
    for gap in &quality.known_gaps {
        let _ = writeln!(out, "- {gap}");
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "## Predictability (this version's own split)\n");
    let table = &manifest.predictability.table;
    let _ = writeln!(
        out,
        "Held-out edge: **{}** ({} bps per decision). Best train rule: {}. Always buy on held-out: {} bps per \
         decision. Rows (independent): train {}, validation {}, held-out {} over {} symbols.\n",
        yes(manifest.predictability.edge),
        opt(manifest.predictability.edge_per_decision_bps, 2),
        manifest
            .predictability
            .best_train_rule
            .as_deref()
            .unwrap_or("none"),
        opt(
            table
                .always_buy
                .as_ref()
                .map(|value| value.per_decision_bps),
            2
        ),
        table.train_rows,
        table.validation_rows,
        table.heldout_rows,
        table.heldout_symbols
    );
    let _ = writeln!(
        out,
        "| Family | Rule | Train | Validation | Held-out | Trades | CI by symbol | CI by 6 h block | Edge | Fails |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|---:|---|---|---|---|");
    let ci = |value: Option<(f64, f64)>| {
        value.map_or_else(
            || "n/a".into(),
            |(low, high)| format!("[{low:.1}, {high:.1}]"),
        )
    };
    for (name, rule) in &table.rules {
        let _ = writeln!(
            out,
            "| {name} | {} | {:.2} | {} | {:.2} | {} | {} | {} | {} | {} |",
            rule.rule,
            rule.train_per_decision_bps,
            opt(rule.validation_per_decision_bps, 2),
            rule.heldout_per_decision_bps,
            rule.heldout_trades,
            ci(rule.ci95_by_symbol),
            ci(rule.ci95_by_6h_block),
            yes(rule.edge),
            rule.fails.join(", ")
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "## E1 adversarial validation\n");
    let e1 = &manifest.e1;
    let _ = writeln!(
        out,
        "Classifier: {}; {} permutations.\n",
        e1.classifier, e1.permutations
    );
    let _ = writeln!(
        out,
        "| Test | AUC | Null q50 | Null q95 | p | Rows a / b | Detectable AUC | Differs |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---|---:|---|");
    for (name, test) in [
        ("train_vs_validation", &e1.train_vs_validation),
        ("train_vs_heldout", &e1.train_vs_heldout),
        ("live_vs_train", &e1.live_vs_train),
    ] {
        match test {
            Some(test) => {
                let _ = writeln!(
                    out,
                    "| {name} | {:.3} | {:.3} | {:.3} | {:.2} | {} / {} | {} | {} |",
                    test.auc,
                    test.null_q50,
                    test.null_q95,
                    test.p_value,
                    test.rows_a,
                    test.rows_b,
                    opt(e1.mde_auc.get(name).copied(), 3),
                    yes(test.differs)
                );
            }
            None => {
                let _ = writeln!(out, "| {name} | n/a | | | | | | |");
            }
        }
    }
    let _ = writeln!(
        out,
        "\nPoint-in-time: {} rows checked; features after decision {}; entries after decision {}; exits before \
         the horizon {}; newest feature lag up to {} s. Pass: {}.",
        e1.pit.rows_checked,
        e1.pit.feature_after_decision,
        e1.pit.entry_after_decision,
        e1.pit.exit_before_horizon,
        opt(e1.pit.max_feature_lag_seconds, 0),
        yes(e1.pit.pass)
    );
    if let Some(probe) = &e1.leakage_probe {
        let _ = writeln!(
            out,
            "\nLeakage probe ({}, {} rows, {} positive): family-wise null q95 |AUC - 0.5| = {:.3}; flagged: {:?}.",
            probe.label, probe.rows, probe.positives, probe.family_null_q95_abs_dev, probe.flagged
        );
    }
    for (name, drift) in &e1.drift_by_feature {
        let top = drift
            .iter()
            .take(6)
            .map(|(feature, value)| format!("{feature} {value:.3}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "\nLargest single-feature drift, {name}: {top}.");
    }
    if let Some(purge) = &e1.purge_sensitivity {
        let _ = writeln!(
            out,
            "\nPurge sensitivity (validation AUC of a {} model trained up to validation start minus {:?} x purge): \
             {:?}; null q50 {} q95 {}; sensitive: {}.",
            purge.label,
            purge.purge_multipliers,
            purge.validation_auc,
            opt(purge.null_q50, 3),
            opt(purge.null_q95, 3),
            yes(purge.sensitive)
        );
    }
    for note in &e1.notes {
        let _ = writeln!(out, "\n- {note}");
    }
    let _ = writeln!(out, "\nE1 pass: **{}**.\n", yes(e1.pass));

    let _ = writeln!(out, "## E2 challenge set\n");
    let e2 = &manifest.e2;
    let _ = writeln!(
        out,
        "Pool: {} independent held-out decisions. Required cases per tag: {} (sigma {} bps, delta {} bps). \
         Unmatched cases: {}.\n",
        e2.pool_rows,
        e2.n_required
            .map_or_else(|| "n/a".into(), |value| value.to_string()),
        opt(e2.sigma_bps, 1),
        opt(e2.delta_bps, 2),
        e2.unmatched_cases
    );
    let _ = writeln!(out, "| Tag | Cases | Controls | Sufficient |");
    let _ = writeln!(out, "|---|---:|---:|---|");
    for (tag, summary) in &e2.tags {
        let _ = writeln!(
            out,
            "| {tag} | {} | {} | {} |",
            summary.cases,
            summary.controls,
            summary.sufficient.map_or("n/a", yes)
        );
    }
    let _ = writeln!(out);

    if !manifest.included_datasheets.is_empty() {
        let _ = writeln!(out, "## Included datasheets\n");
        for entry in &manifest.included_datasheets {
            let _ = writeln!(out, "- `{}` sha256 `{}`", entry.name, entry.sha256);
        }
        let _ = writeln!(out);
    }

    let _ = writeln!(out, "## Files\n");
    for entry in &manifest.files {
        let _ = writeln!(
            out,
            "- `{}` sha256 `{}`{}",
            entry.name,
            entry.sha256,
            entry
                .rows
                .map_or_else(String::new, |rows| format!(" ({rows} rows)"))
        );
    }
    let _ = writeln!(
        out,
        "\n`manifest.json` and this file are listed in `SHA256SUMS`.\n"
    );

    let _ = writeln!(out, "## Approval checklist\n");
    let check = |done: bool| if done { "[x]" } else { "[ ]" };
    let _ = writeln!(out, "- {} Point-in-time check passes", check(e1.pit.pass));
    let _ = writeln!(
        out,
        "- {} E1 passes (point-in-time check and no purge sensitivity)",
        check(e1.pass)
    );
    let _ = writeln!(
        out,
        "- {} No leakage-probe flags, or each flagged feature reviewed",
        check(
            e1.leakage_probe
                .as_ref()
                .is_some_and(|probe| probe.flagged.is_empty())
        )
    );
    let _ = writeln!(
        out,
        "- {} Evaluation splits are power-sized",
        check(plan.power_sufficient)
    );
    let _ = writeln!(
        out,
        "- {} Splits exchangeable (no drift beyond the null)",
        check(
            e1.train_vs_heldout
                .as_ref()
                .is_some_and(|test| !test.differs)
                && e1
                    .train_vs_validation
                    .as_ref()
                    .is_some_and(|test| !test.differs)
        )
    );
    let _ = writeln!(
        out,
        "- {} Held-out predictability edge exists (informs whether training can help; not a gate)",
        check(manifest.predictability.edge)
    );
    let _ = writeln!(
        out,
        "- [ ] Approval is for the operator's own trading only: this version is `{}` and no approval lifts that",
        manifest.restriction
    );
    let _ = writeln!(
        out,
        "- [ ] Operator approval recorded (`approval.approved_by`, `approved_ts`, `manifest_sha256` = the \
         `manifest.json` line of `SHA256SUMS`)"
    );
    out
}
