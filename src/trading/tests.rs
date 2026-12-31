/// Comprehensive test suite for the Gail crypto trading bridge.
///
/// Tests cover:
/// - TradingConfig: defaults, normalisation, viability check, runtime overrides
/// - TradingState / SharedTradingState: ring buffers, logging, trade recording, persistence
/// - FuzzyEngine: all five input dimensions, boundary conditions, monotonicity, range invariants
/// - Advisor consensus aggregation: weighting, failure handling, edge cases
/// - DecisionEngine: blending, all three risk gates, override mechanism, trade sizing
/// - Pipeline integration: end-to-end signal flow from raw inputs to trade decision
#[cfg(test)]
pub(super) mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use serde_json::json;

    use crate::trading::advisor::{AiAdvice, AiConsensus};
    use crate::trading::config::{TradingConfig, TradingConfigOverride};
    use crate::trading::datalake::{MarketHistoricalFeatures, market_feature_key};
    use crate::trading::decision::{DecisionEngine, TradeDecision};
    use crate::trading::evidence::SOURCE_SIGNAL;
    use crate::trading::fuzzy::{FuzzyEngine, FuzzyInputs};
    use crate::trading::octobot::{
        CurrencyBalance, ExchangeCircuitState, MarketSnapshot, OctobotExchange, OctobotPortfolio,
    };
    use crate::trading::outcomes::TradeMarkout;
    use crate::trading::risk_gate::GateVerdict;
    use crate::trading::state::{
        ExecutedTrade, ExecutionIntentClaim, SharedTradingState, StateRestoreOutcome, TradeAction,
        TradeOverride, TradeRecordSource,
    };
    use crate::trading::venue_assets::AssetExclusions;
    use crate::trading::venue_tickers::DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    fn bullish_inputs() -> FuzzyInputs {
        FuzzyInputs {
            price_trend: 0.8,
            volume_ratio: 1.8,
            ai_consensus: 0.9,
            research_sentiment: 0.7,
            portfolio_exposure: 0.1,
        }
    }

    fn bearish_inputs() -> FuzzyInputs {
        FuzzyInputs {
            price_trend: -0.8,
            volume_ratio: 1.8,
            ai_consensus: -0.9,
            research_sentiment: -0.7,
            portfolio_exposure: 0.9,
        }
    }

    #[test]
    fn paper_decision_fingerprint_tracks_model_and_risk_policy_changes() {
        let config = TradingConfig::default();
        let baseline = super::super::paper_decision_fingerprint("build-a".into(), None, &config);
        let mut changed_risk = config.clone();
        changed_risk.minimum_net_edge_bps += 1.0;
        assert_ne!(
            baseline,
            super::super::paper_decision_fingerprint("build-a".into(), None, &changed_risk)
        );
        assert_ne!(
            baseline,
            super::super::paper_decision_fingerprint(
                "build-a".into(),
                Some("model-digest"),
                &config
            )
        );
        let mut rotated_secret = config.clone();
        rotated_secret.refiner_api_token = Some("new-secret-value".into());
        assert_eq!(
            baseline,
            super::super::paper_decision_fingerprint("build-a".into(), None, &rotated_secret)
        );
    }

    /// The status gate must report the auto gate going live without the
    /// operator flag, as `execute_if_warranted` does: the live-trial watchdog
    /// reads it to tell Gail's own fills from the owner's.
    #[test]
    fn live_execution_status_reports_the_auto_gate_not_only_the_operator_flag() {
        use crate::trading::quantitative::regime::RegimeOverlayMode;
        use crate::trading::state::TradingState;

        let mut config = default_config();
        config.live_execution_enabled = false;
        config.live_execution_auto_gate_enabled = true;
        config.backtesting_enabled = false;
        config.quantitative.regime_overlay.mode = RegimeOverlayMode::Live;
        let mut state = TradingState::new(10, 10);
        let now = 1_000_000.0;

        let unqualified = super::super::live_execution_status(&state, &config, None, now);
        assert_eq!(unqualified["effective"], false);
        assert_eq!(unqualified["overlay_exits_effective"], false);
        assert_eq!(unqualified["paper_qualified"], false);

        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let policy = super::super::paper_qualification_policy(&config);
        for index in 0..config.paper_qualification_min_validated_intents {
            state.paper_qualification.observe_intent(
                SOURCE_SIGNAL,
                &revision,
                &format!("fixture:{index}"),
                (index + 1) * (config.paper_qualification_min_evaluations + 1),
                now,
                policy,
            );
        }
        let live = super::super::live_execution_status(&state, &config, None, now);
        assert_eq!(live["effective"], true);
        assert_eq!(live["overlay_exits_effective"], true);
        assert_eq!(live["operator_permission"], false);
        assert_eq!(live["paper_revision_matches"], true);
        assert_eq!(
            live["paper_qualification_expires_at"],
            now + config.paper_qualification_validity_seconds as f64
        );

        // Another model fingerprint is another decision policy: not qualified.
        let other_model =
            super::super::live_execution_status(&state, &config, Some("model-digest"), now);
        assert_eq!(other_model["effective"], false);
        assert_eq!(other_model["paper_revision_matches"], false);

        // Expired evidence is not renewed by time alone.
        let expired = super::super::live_execution_status(
            &state,
            &config,
            None,
            now + config.paper_qualification_validity_seconds as f64 + 1.0,
        );
        assert_eq!(expired["effective"], false);

        // A failing profitability gate stops signal orders and re-entries but
        // not live overlay exits, which may skip it.
        config.backtesting_enabled = true;
        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let mut gated = TradingState::new(10, 10);
        for index in 0..config.paper_qualification_min_validated_intents {
            gated.paper_qualification.observe_intent(
                SOURCE_SIGNAL,
                &revision,
                &format!("fixture:{index}"),
                (index + 1) * (config.paper_qualification_min_evaluations + 1),
                now,
                policy,
            );
        }
        let exits_only = super::super::live_execution_status(&gated, &config, None, now);
        assert_eq!(exits_only["effective"], false);
        assert_eq!(exits_only["overlay_exits_effective"], true);

        // With neither the flag nor the auto gate nothing goes live.
        config.backtesting_enabled = false;
        config.live_execution_auto_gate_enabled = false;
        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let mut manual = TradingState::new(10, 10);
        for index in 0..config.paper_qualification_min_validated_intents {
            manual.paper_qualification.observe_intent(
                SOURCE_SIGNAL,
                &revision,
                &format!("fixture:{index}"),
                (index + 1) * (config.paper_qualification_min_evaluations + 1),
                now,
                policy,
            );
        }
        let off = super::super::live_execution_status(&manual, &config, None, now);
        assert_eq!(off["paper_qualified"], true);
        assert_eq!(off["effective"], false);
        assert_eq!(off["overlay_exits_effective"], false);
    }

    #[test]
    fn quant_elm_can_only_reduce_edge_and_invalid_output_keeps_the_baseline() {
        let baseline = 12.0;
        let lower = crate::trading::apply_elm_edge_veto(baseline, Some(20.0), Some(2.0), 0.5);
        assert_eq!(lower, baseline);
        let veto = crate::trading::apply_elm_edge_veto(baseline, Some(3.0), Some(2.0), 0.5);
        assert_eq!(veto, 6.5);
        assert!(veto <= baseline);
        assert_eq!(
            crate::trading::apply_elm_edge_veto(baseline, Some(f64::NAN), Some(1.0), 1.0),
            baseline
        );
    }

    #[test]
    fn quant_net_edge_schema_matches_feature_vector_and_missingness_columns() {
        let snapshot = make_snapshot("test", "BTC/USDT", 50_000.0, 0.5, 1_000_000.0);
        let (features, _) = crate::trading::quant_net_edge_features(&snapshot, None);
        let schema = crate::trading::quant_net_edge_feature_schema();
        assert_eq!(features.len(), schema.names.len());
        assert_eq!(features.len(), schema.units.len());
        assert!(schema.names.contains(&"order_flow_imbalance".into()));
        assert!(schema.names.contains(&"order_flow_missing".into()));
    }

    fn make_advice(action: &str, confidence: f64, weight: f64) -> AiAdvice {
        AiAdvice {
            provider: "test".to_string(),
            model: Some("test-model".to_string()),
            action: action.to_string(),
            confidence,
            reasoning: format!("test reasoning for {action}"),
            suggested_amount_usd: None,
            risk_score: 0.25,
            risk_flags: Vec::new(),
            target_symbol: Some("BTC/USDT".to_string()),
            raw_response: format!(
                r#"{{"action":"{action}","confidence":{confidence},"reasoning":"test"}}"#
            ),
            parsed_ok: true,
            weight,
            prompt_variant: "v1".to_string(),
            prompt_hash: String::new(),
        }
    }

    fn make_failed_advice(weight: f64) -> AiAdvice {
        AiAdvice {
            provider: "failing-provider".to_string(),
            model: None,
            action: "hold".to_string(),
            confidence: 0.0,
            reasoning: "provider error: timeout".to_string(),
            suggested_amount_usd: None,
            risk_score: 1.0,
            risk_flags: vec!["provider_error".to_string()],
            target_symbol: None,
            raw_response: String::new(),
            parsed_ok: false,
            weight,
            prompt_variant: "v1".to_string(),
            prompt_hash: String::new(),
        }
    }

    fn consensus_from_advices(advices: Vec<AiAdvice>, failures: usize) -> AiConsensus {
        // Mirror the aggregate_consensus logic from advisor.rs via a helper
        // that constructs an AiConsensus directly from computed values.
        let responders = advices.iter().filter(|a| a.parsed_ok).count();
        if responders == 0 {
            return AiConsensus {
                action: "hold".to_string(),
                confidence: 0.0,
                signal: 0.0,
                vote_distribution: json!({}),
                advices,
                responders: 0,
                failures: failures + responders,
            };
        }
        let action_to_signal = |a: &str| match a {
            "strong_buy" => 1.0,
            "buy" => 0.5,
            "sell" => -0.5,
            "strong_sell" => -1.0,
            _ => 0.0_f64,
        };
        let mut weighted_signal = 0.0_f64;
        let mut total_weight = 0.0_f64;
        for a in &advices {
            if !a.parsed_ok {
                continue;
            }
            let ew = (a.weight * a.confidence).max(0.01);
            weighted_signal += action_to_signal(&a.action) * ew;
            total_weight += ew;
        }
        let signal = if total_weight > 0.0 {
            weighted_signal / total_weight
        } else {
            0.0
        };
        let action = match signal {
            s if s >= 0.65 => "strong_buy",
            s if s >= 0.2 => "buy",
            s if s <= -0.65 => "strong_sell",
            s if s <= -0.2 => "sell",
            _ => "hold",
        }
        .to_string();
        let conf_num: f64 = advices
            .iter()
            .filter(|a| a.parsed_ok)
            .map(|a| a.confidence * a.weight)
            .sum();
        let conf_den: f64 = advices
            .iter()
            .filter(|a| a.parsed_ok)
            .map(|a| a.weight)
            .sum();
        let confidence = if conf_den > 0.0 {
            (conf_num / conf_den).clamp(0.0, 1.0)
        } else {
            0.0
        };
        AiConsensus {
            action,
            confidence,
            signal,
            vote_distribution: json!({}),
            advices,
            responders,
            failures,
        }
    }

    fn make_strong_bullish_consensus() -> AiConsensus {
        consensus_from_advices(
            vec![
                make_advice("strong_buy", 0.9, 1.0),
                make_advice("strong_buy", 0.85, 1.0),
                make_advice("buy", 0.8, 0.9),
            ],
            0,
        )
    }

    fn make_strong_bearish_consensus() -> AiConsensus {
        consensus_from_advices(
            vec![
                make_advice("strong_sell", 0.9, 1.0),
                make_advice("strong_sell", 0.85, 1.0),
                make_advice("sell", 0.8, 0.9),
            ],
            0,
        )
    }

    fn make_neutral_consensus() -> AiConsensus {
        consensus_from_advices(
            vec![make_advice("hold", 0.5, 1.0), make_advice("hold", 0.5, 1.0)],
            0,
        )
    }

    fn make_snapshot(
        exchange: &str,
        symbol: &str,
        price: f64,
        change_pct: f64,
        volume: f64,
    ) -> MarketSnapshot {
        MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price,
            price_change_pct_1h: None,
            price_change_pct_24h: Some(change_pct),
            volume_24h: Some(volume),
            volume_change_pct: None,
            high_24h: None,
            low_24h: None,
            fetched_at: 0.0,
            microstructure: Default::default(),
        }
    }

    fn make_portfolio(total_usd: f64) -> OctobotPortfolio {
        let mut currencies = std::collections::HashMap::new();
        currencies.insert(
            "BTC".to_string(),
            CurrencyBalance {
                free: 0.001,
                locked: 0.0,
                total: 0.001,
                value_usd: Some(total_usd * 0.8),
            },
        );
        currencies.insert(
            "USDT".to_string(),
            CurrencyBalance {
                free: total_usd * 0.2,
                locked: 0.0,
                total: total_usd * 0.2,
                value_usd: Some(total_usd * 0.2),
            },
        );
        OctobotPortfolio {
            currencies,
            total_value_usd: Some(total_usd),
            exchange_currencies: std::collections::HashMap::new(),
            ..OctobotPortfolio::default()
        }
    }

    fn make_portfolio_with_balances(
        balances: &[(&str, f64, f64, Option<f64>)],
        total_value_usd: Option<f64>,
    ) -> OctobotPortfolio {
        let mut currencies = std::collections::HashMap::new();
        for (asset, free, total, value_usd) in balances {
            currencies.insert(
                (*asset).to_string(),
                CurrencyBalance {
                    free: *free,
                    locked: 0.0,
                    total: *total,
                    value_usd: *value_usd,
                },
            );
        }
        OctobotPortfolio {
            currencies,
            total_value_usd,
            exchange_currencies: std::collections::HashMap::new(),
            ..OctobotPortfolio::default()
        }
    }

    fn record_resolved_markouts(
        state: &mut crate::trading::state::TradingState,
        symbol: &str,
        action: TradeAction,
        net_returns_bps: &[f64],
    ) {
        for (index, net_return_bps) in net_returns_bps.iter().copied().enumerate() {
            state.outcome_ledger.record(
                TradeMarkout {
                    order_id: format!("markout-{index}"),
                    executed_at: index as f64,
                    due_at: index as f64,
                    resolved_at: Some(index as f64 + 1.0),
                    exchange: "binance".to_string(),
                    symbol: symbol.to_string(),
                    action: action.clone(),
                    amount_usd: 10.0,
                    entry_price: 100.0,
                    observed_price: Some(100.0 * (1.0 + net_return_bps / 10_000.0)),
                    net_directional_return_bps: Some(net_return_bps),
                    ..TradeMarkout::default()
                },
                100,
            );
        }
    }

    fn make_decision_candidate(
        action: TradeAction,
        exchange: &str,
        symbol: &str,
        confidence: f64,
        blended_signal: f64,
        amount_usd: f64,
        composite_score: f64,
    ) -> crate::trading::DecisionCandidate {
        let mut decision = crate::trading::decision::TradeDecision::hold("candidate");
        decision.action = action;
        decision.exchange = exchange.to_string();
        decision.symbol = symbol.to_string();
        decision.confidence = confidence;
        decision.blended_signal = blended_signal;
        decision.amount_usd = amount_usd;
        let composite_score_reason =
            super::super::composite_score_reason(composite_score, &decision.action);
        crate::trading::DecisionCandidate {
            decision,
            market_history: None,
            composite_score,
            composite_score_reason,
            market_opportunity_score: 0.0,
        }
    }

    fn default_config() -> TradingConfig {
        TradingConfig {
            enabled: true,
            octobot_base_url: "http://localhost:5001".to_string(),
            ..TradingConfig::default()
        }
    }

    // -----------------------------------------------------------------------
    // TradingConfig tests
    // -----------------------------------------------------------------------

    #[test]
    fn config_defaults_are_disabled() {
        let cfg = TradingConfig::default();
        assert!(!cfg.enabled, "trading must be disabled by default");
        assert_eq!(cfg.micro_trade_max_usd, 25.0);
        assert_eq!(cfg.micro_trade_min_usd, 1.0);
        assert_eq!(cfg.fuzzy_confidence_threshold, 0.65);
        assert_eq!(cfg.fuzzy_weight, 0.4);
        assert!(cfg.quant_shadow_enabled);
        assert_eq!(cfg.quant_shadow_horizon_seconds, 900);
        assert_eq!(cfg.quant_migration_min_samples, 96);
        assert_eq!(cfg.quant_migration_required_streak, 3);
        assert!(cfg.decision_roi_feedback_enabled);
        assert_eq!(cfg.decision_roi_feedback_lookback_trades, 120);
        assert_eq!(cfg.decision_roi_feedback_min_samples, 8);
        assert_eq!(cfg.decision_roi_feedback_target_roi_pct, 1.0);
        assert_eq!(cfg.decision_roi_feedback_max_signal_adjustment, 0.2);
        assert_eq!(cfg.decision_roi_feedback_max_confidence_penalty, 0.35);
        assert_eq!(cfg.decision_roi_feedback_max_confidence_boost, 0.1);
        assert_eq!(cfg.max_open_positions, 40);
        assert_eq!(cfg.evaluation_interval_seconds, 900);
        assert_eq!(cfg.advisor_timeout_seconds, 840.0);
        assert_eq!(cfg.advisor_round_timeout_seconds, 900.0);
        assert_eq!(cfg.advisor_early_quorum, 1);
        assert_eq!(cfg.research_index_name, "crypto");
        assert_eq!(cfg.research_site_hints, vec!["bloomberg.com".to_string()]);
        assert_eq!(cfg.research_max_parallel_queries, 3);
        assert!(cfg.token_discovery_enabled);
        assert_eq!(cfg.token_discovery_interval_seconds, 1_800);
        assert_eq!(cfg.token_discovery_snapshot_limit, 20);
        assert_eq!(cfg.token_discovery_candidate_pool_size, 20);
        assert_eq!(cfg.token_discovery_min_composite_score, 0.55);
        assert!(cfg.portfolio_pruning_enabled);
        assert_eq!(cfg.portfolio_pruning_interval_seconds, 1_800);
        assert_eq!(cfg.portfolio_pruning_min_holding_usd, 0.0);
        assert!(cfg.portfolio_pruning_include_dust);
        assert_eq!(cfg.portfolio_pruning_candidate_pool_size, 64);
        assert_eq!(cfg.portfolio_pruning_min_composite_score, 0.55);
        assert!(!cfg.live_execution_enabled);
        assert!(cfg.live_execution_auto_gate_enabled);
        assert!(cfg.paper_qualification_required);
        assert_eq!(cfg.paper_qualification_min_evaluations, 100);
        assert_eq!(cfg.paper_qualification_min_validated_intents, 5);
        assert!(cfg.market_datalake_enabled);
        assert_eq!(cfg.market_datalake_retention_days, 365);
        assert_eq!(cfg.market_datalake_bucket_seconds, 60);
        assert_eq!(cfg.market_datalake_short_window_minutes, 60);
        assert_eq!(cfg.market_datalake_mid_window_hours, 24);
        assert_eq!(cfg.market_datalake_long_window_days, 60);
        assert_eq!(cfg.market_datalake_min_samples, 8);
        assert_eq!(cfg.market_datalake_feature_weight, 0.45);
        assert!(cfg.market_datalake_bootstrap_enabled);
        assert_eq!(cfg.market_datalake_bootstrap_symbol_limit, 120);
        assert_eq!(
            cfg.market_datalake_bootstrap_time_frames,
            vec!["1h".to_string(), "4h".to_string(), "1d".to_string()]
        );
        assert_eq!(cfg.market_datalake_bootstrap_retry_seconds, 1_800);
        assert!(cfg.backtesting_enabled);
        assert!(cfg.backtest_data_collection_enabled);
        assert_eq!(cfg.backtest_interval_seconds, 3_600);
        assert!(cfg.backtest_symbols.is_empty());
        assert_eq!(cfg.backtest_data_collection_exchange, "auto");
        assert_eq!(
            cfg.backtest_data_collection_time_frames,
            vec!["1h", "4h", "1d"]
        );
        assert_eq!(cfg.backtest_data_catalog_refresh_seconds, 900);
        assert_eq!(cfg.backtest_data_collection_cooldown_seconds, 900);
    }

    #[test]
    fn config_not_viable_when_disabled() {
        let cfg = TradingConfig::default();
        assert!(!cfg.is_viable(), "disabled config must not be viable");
    }

    #[test]
    fn config_not_viable_without_octobot_url() {
        let cfg = TradingConfig {
            enabled: true,
            ..TradingConfig::default()
        };
        assert!(
            !cfg.is_viable(),
            "config without octobot_base_url must not be viable"
        );
    }

    #[test]
    fn config_viable_with_enabled_and_url() {
        let cfg = default_config();
        assert!(cfg.is_viable());
    }

    #[test]
    fn config_normalize_clamps_values() {
        let mut cfg = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            micro_trade_max_usd: -5.0,
            micro_trade_min_usd: 100.0, // min > max before normalise
            fuzzy_confidence_threshold: 1.5,
            fuzzy_weight: -0.1,
            decision_roi_feedback_lookback_trades: 1,
            decision_roi_feedback_min_samples: 999,
            decision_roi_feedback_target_roi_pct: 0.0,
            decision_roi_feedback_max_signal_adjustment: 2.0,
            decision_roi_feedback_max_confidence_penalty: -0.4,
            decision_roi_feedback_max_confidence_boost: 2.0,
            evaluation_interval_seconds: 3, // below minimum of 10
            token_discovery_interval_seconds: 0,
            token_discovery_snapshot_limit: 1,
            token_discovery_candidate_pool_size: 0,
            token_discovery_min_composite_score: -1.0,
            portfolio_pruning_interval_seconds: 0,
            portfolio_pruning_min_holding_usd: -10.0,
            portfolio_pruning_candidate_pool_size: 0,
            portfolio_pruning_min_composite_score: 4.0,
            max_parallel_advisors: 0, // below minimum of 1
            quant_shadow_horizon_seconds: 0,
            quant_shadow_expiry_seconds: 0,
            quant_shadow_ledger_size: 1,
            quant_tuning_min_samples: 0,
            quant_tuning_min_actionable_samples: 999,
            quant_tuning_interval_samples: 0,
            quant_tuning_min_outperformance_bps: -1.0,
            quant_migration_min_samples: 0,
            quant_migration_min_actionable_samples: 999,
            quant_migration_window_samples: 0,
            quant_migration_min_outperformance_bps: -1.0,
            quant_migration_max_downside_regression_bps: -1.0,
            quant_migration_required_streak: 0,
            max_open_positions: 0,
            research_index_name: "   ".to_string(),
            research_site_hints: vec![
                " bloomberg.com ".to_string(),
                "".to_string(),
                "BLOOMBERG.com".to_string(),
            ],
            research_max_parallel_queries: 0,
            research_top_k: 0,
            log_ring_size: 0,
            trade_ring_size: 0,
            market_datalake_file_path: "  ".to_string(),
            market_datalake_retention_days: 1,
            market_datalake_bucket_seconds: 0,
            market_datalake_short_window_minutes: 0,
            market_datalake_mid_window_hours: 0,
            market_datalake_long_window_days: 0,
            market_datalake_min_samples: 1,
            market_datalake_feature_weight: 3.0,
            market_datalake_bootstrap_symbol_limit: 0,
            market_datalake_bootstrap_time_frames: vec![
                " 1h ".to_string(),
                "4h".to_string(),
                "".to_string(),
                "1H".to_string(),
            ],
            market_datalake_bootstrap_retry_seconds: 0,
            backtest_data_collection_exchange: "  ".to_string(),
            backtest_data_collection_time_frames: vec![
                " 1h ".to_string(),
                "".to_string(),
                "1H".to_string(),
            ],
            backtest_data_catalog_refresh_seconds: 0,
            backtest_data_collection_cooldown_seconds: 0,
            ..TradingConfig::default()
        };
        cfg.normalize();
        assert!(cfg.micro_trade_max_usd >= 0.01, "max_usd must be clamped");
        assert!(
            cfg.micro_trade_min_usd <= cfg.micro_trade_max_usd,
            "min must not exceed max after normalize"
        );
        assert!(cfg.fuzzy_confidence_threshold <= 1.0);
        assert!(cfg.fuzzy_weight >= 0.0);
        assert!(cfg.decision_roi_feedback_lookback_trades >= 10);
        assert!(cfg.decision_roi_feedback_min_samples >= 2);
        assert!(cfg.decision_roi_feedback_min_samples <= cfg.decision_roi_feedback_lookback_trades);
        assert!(cfg.decision_roi_feedback_target_roi_pct >= 0.1);
        assert!(cfg.decision_roi_feedback_max_signal_adjustment <= 0.5);
        assert!(cfg.decision_roi_feedback_max_confidence_penalty >= 0.0);
        assert!(cfg.decision_roi_feedback_max_confidence_boost <= 0.5);
        assert!(cfg.evaluation_interval_seconds >= 10);
        assert!(cfg.token_discovery_interval_seconds >= 60);
        assert!(cfg.token_discovery_snapshot_limit >= 10);
        assert!(cfg.token_discovery_candidate_pool_size >= 1);
        assert!(cfg.token_discovery_min_composite_score >= 0.0);
        assert!(cfg.portfolio_pruning_interval_seconds >= 60);
        assert!(cfg.portfolio_pruning_min_holding_usd >= 0.0);
        assert!(cfg.portfolio_pruning_candidate_pool_size >= 1);
        assert!(cfg.portfolio_pruning_min_composite_score <= 2.0);
        assert!(cfg.max_parallel_advisors >= 1);
        assert!(cfg.quant_shadow_horizon_seconds >= 60);
        assert!(cfg.quant_shadow_expiry_seconds >= cfg.quant_shadow_horizon_seconds);
        assert!(cfg.quant_shadow_ledger_size >= 100);
        assert!(cfg.quant_tuning_min_samples >= 3);
        assert!(cfg.quant_tuning_min_actionable_samples <= cfg.quant_tuning_min_samples);
        assert!(cfg.quant_tuning_interval_samples >= 1);
        assert!(cfg.quant_tuning_min_outperformance_bps >= 0.0);
        assert!(cfg.quant_migration_min_samples >= 10);
        assert!(cfg.quant_migration_min_actionable_samples <= cfg.quant_migration_min_samples);
        assert!(cfg.quant_migration_window_samples >= cfg.quant_migration_min_samples);
        assert!(cfg.quant_migration_min_outperformance_bps >= 0.0);
        assert!(cfg.quant_migration_max_downside_regression_bps >= 0.0);
        assert!(cfg.quant_migration_required_streak >= 1);
        assert!(cfg.max_open_positions >= 1);
        assert_eq!(cfg.research_index_name, "crypto");
        assert_eq!(cfg.research_site_hints, vec!["bloomberg.com".to_string()]);
        assert_eq!(cfg.research_max_parallel_queries, 1);
        assert_eq!(cfg.research_top_k, 1);
        assert!(cfg.log_ring_size >= 10);
        assert!(cfg.trade_ring_size >= 10);
        assert!(!cfg.market_datalake_file_path.is_empty());
        assert!(cfg.market_datalake_retention_days >= 7);
        assert!(cfg.market_datalake_bucket_seconds >= 10);
        assert!(cfg.market_datalake_short_window_minutes >= 5);
        assert!(
            cfg.market_datalake_mid_window_hours * 60 > cfg.market_datalake_short_window_minutes
        );
        assert!(cfg.market_datalake_long_window_days * 24 > cfg.market_datalake_mid_window_hours);
        assert!(cfg.market_datalake_min_samples >= 3);
        assert!((0.0..=1.0).contains(&cfg.market_datalake_feature_weight));
        assert!(cfg.market_datalake_bootstrap_symbol_limit >= 5);
        assert_eq!(
            cfg.market_datalake_bootstrap_time_frames,
            vec!["1h".to_string(), "4h".to_string()]
        );
        assert!(cfg.market_datalake_bootstrap_retry_seconds >= 60);
        assert_eq!(cfg.backtest_data_collection_exchange, "auto");
        assert_eq!(cfg.backtest_data_collection_time_frames, vec!["1h"]);
        assert!(cfg.backtest_data_catalog_refresh_seconds >= 60);
        assert!(cfg.backtest_data_collection_cooldown_seconds >= 60);
    }

    /// The price age limit in force is the one the configuration shows: a
    /// larger value is reported at start and never widens it.
    #[test]
    fn a_price_age_limit_above_the_maximum_becomes_the_maximum() {
        let maximum = crate::trading::config::MAX_MARKET_SNAPSHOT_TTL_SECONDS;
        assert_eq!(default_config().market_snapshot_ttl_seconds, maximum);
        for (configured, used) in [(maximum + 300.0, maximum), (maximum, maximum), (60.0, 60.0)] {
            let mut config = TradingConfig {
                market_snapshot_ttl_seconds: configured,
                ..default_config()
            };
            config.normalize();
            assert_eq!(config.market_snapshot_ttl_seconds, used);
        }
    }

    #[test]
    fn config_normalize_fills_empty_template() {
        let mut cfg = TradingConfig {
            research_query_template: "  ".to_string(),
            ..TradingConfig::default()
        };
        cfg.normalize();
        assert!(
            !cfg.research_query_template.trim().is_empty(),
            "empty template should be replaced with default"
        );
    }

    #[test]
    fn config_normalize_fills_empty_data_path() {
        let mut cfg = TradingConfig {
            data_path: "".to_string(),
            ..TradingConfig::default()
        };
        cfg.normalize();
        assert!(
            !cfg.data_path.is_empty(),
            "empty data_path should be replaced"
        );
    }

    #[test]
    fn config_override_fields_are_optional() {
        let ov = TradingConfigOverride::default();
        assert!(ov.evaluation_interval_seconds.is_none());
        assert!(ov.micro_trade_max_usd.is_none());
        assert!(ov.fuzzy_confidence_threshold.is_none());
        assert!(ov.fuzzy_weight.is_none());
        assert!(ov.decision_roi_feedback_target_roi_pct.is_none());
        assert!(ov.decision_roi_feedback_max_signal_adjustment.is_none());
        assert!(ov.decision_roi_feedback_max_confidence_penalty.is_none());
        assert!(ov.decision_roi_feedback_max_confidence_boost.is_none());
        assert!(ov.target_exchanges.is_none());
        assert!(ov.target_currencies.is_none());
        assert!(ov.regime_overlay_excluded_assets.is_none());
    }

    #[test]
    fn regime_overlay_exclusion_override_is_validated_and_normalised() {
        let mut ov: TradingConfigOverride = serde_json::from_value(serde_json::json!({
            "micro_trade_max_usd": 20.0,
            "regime_overlay_excluded_assets": ["zec", " ZEC ", "Sol"]
        }))
        .unwrap();
        ov.validate().unwrap();
        assert_eq!(
            ov.regime_overlay_excluded_assets,
            Some(vec!["ZEC".to_string(), "SOL".to_string()])
        );
        assert_eq!(ov.micro_trade_max_usd, Some(20.0), "other fields untouched");

        // Unset and empty are both valid, and differ: empty excludes nothing.
        let mut unset = TradingConfigOverride::default();
        assert!(unset.validate().is_ok());
        assert_eq!(unset.regime_overlay_excluded_assets, None);
        let mut empty = TradingConfigOverride {
            regime_overlay_excluded_assets: Some(Vec::new()),
            ..TradingConfigOverride::default()
        };
        assert!(empty.validate().is_ok());
        assert_eq!(empty.regime_overlay_excluded_assets, Some(Vec::new()));

        for bad in [
            serde_json::json!(["ZEC/USDT"]),
            serde_json::json!([""]),
            serde_json::json!(["ZEC", "BTC USDT"]),
            serde_json::json!(["A".repeat(33)]),
            serde_json::json!((0..65).map(|index| format!("C{index}")).collect::<Vec<_>>()),
        ] {
            let mut ov: TradingConfigOverride = serde_json::from_value(
                serde_json::json!({ "regime_overlay_excluded_assets": bad.clone() }),
            )
            .unwrap();
            let error = ov.validate().unwrap_err();
            assert!(
                error.starts_with("regime_overlay_excluded_assets:"),
                "{bad}: {error}"
            );
        }
    }

    #[test]
    fn a_reverted_tuning_trial_keeps_the_owners_overlay_exclusions() {
        use crate::trading::backtest::{ApproachAssessment, BacktestSummary};
        use crate::trading::state::TradingState;

        fn summary(ts: f64, profit: f64, assessment: ApproachAssessment) -> BacktestSummary {
            BacktestSummary {
                run_at: ts,
                assessment,
                profitability_pct: Some(profit),
                market_avg_pct: Some(0.0),
                beats_market: Some(profit > 0.0),
                total_trades: 8,
                errors_count: 0,
                symbols: vec!["BTC/USDT".to_string()],
                notes: "test".to_string(),
                run_id: None,
            }
        }

        // Excluded before the trial, during the trial, and cleared during it.
        for (before, during) in [
            (Some(vec!["ZEC".to_string()]), None::<Option<Vec<String>>>),
            (None, Some(Some(vec!["ZEC".to_string()]))),
            (Some(vec!["ZEC".to_string()]), Some(None)),
        ] {
            let config = TradingConfig::default();
            let mut state = TradingState::new(200, 200);
            state.config_overrides = before.clone().map(|excluded| TradingConfigOverride {
                regime_overlay_excluded_assets: Some(excluded),
                ..TradingConfigOverride::default()
            });
            let mut ts = 2_000.0;
            for profit in [-2.6, -2.3, -2.1, -1.9, -1.8] {
                state.record_backtest(summary(ts, profit, ApproachAssessment::Marginal));
                ts += 1.0;
            }
            let latest = state.backtest_history.back().cloned().unwrap();
            crate::trading::apply_backtest_auto_tuning(&config, &mut state, &latest);
            assert!(state.backtest_auto_tune.active_trial.is_some());
            assert_eq!(
                state
                    .config_overrides
                    .as_ref()
                    .and_then(|ov| ov.regime_overlay_excluded_assets.clone()),
                before,
                "the trial candidate carries the exclusions"
            );
            let expected = match &during {
                Some(changed) => {
                    state
                        .config_overrides
                        .as_mut()
                        .unwrap()
                        .regime_overlay_excluded_assets = changed.clone();
                    changed.clone()
                }
                None => before.clone(),
            };

            for profit in [-2.5, -2.7] {
                let validation = summary(ts, profit, ApproachAssessment::Unprofitable);
                ts += 1.0;
                state.record_backtest(validation.clone());
                crate::trading::apply_backtest_auto_tuning(&config, &mut state, &validation);
            }

            assert!(state.backtest_auto_tune.active_trial.is_none(), "reverted");
            let overrides = state.config_overrides.clone().unwrap_or_default();
            assert_eq!(overrides.regime_overlay_excluded_assets, expected);
            assert_eq!(
                TradingConfigOverride {
                    regime_overlay_excluded_assets: None,
                    ..overrides
                },
                TradingConfigOverride::default(),
                "the tuning profile itself is reverted"
            );
        }
    }

    #[test]
    fn trade_floor_feedback_does_not_create_empty_override() {
        use crate::trading::state::TradingState;

        let config = TradingConfig {
            micro_trade_min_usd: 5.0,
            micro_trade_max_usd: 25.0,
            ..TradingConfig::default()
        };
        let mut state = TradingState::new(100, 100);

        crate::trading::apply_trade_floor_feedback(&config, &mut state, 4.0);

        assert!(state.config_overrides.is_none());
    }

    #[test]
    fn trade_floor_feedback_raises_minimum_and_maximum() {
        use crate::trading::state::TradingState;

        let config = TradingConfig {
            micro_trade_min_usd: 1.0,
            micro_trade_max_usd: 3.0,
            ..TradingConfig::default()
        };
        let mut state = TradingState::new(100, 100);

        crate::trading::apply_trade_floor_feedback(&config, &mut state, 5.0);

        let overrides = state.config_overrides.expect("adaptive overrides");
        assert_eq!(overrides.micro_trade_min_usd, Some(5.0));
        assert_eq!(overrides.micro_trade_max_usd, Some(5.0));
        assert_eq!(state.activity_log.len(), 1);
    }

    #[test]
    fn backtest_auto_tuning_starts_validation_trial_on_marginal_results() {
        use crate::trading::backtest::{ApproachAssessment, BacktestSummary};
        use crate::trading::state::TradingState;

        fn summary(ts: f64, profit: f64, assessment: ApproachAssessment) -> BacktestSummary {
            BacktestSummary {
                run_at: ts,
                assessment,
                profitability_pct: Some(profit),
                market_avg_pct: Some(0.0),
                beats_market: Some(profit > 0.0),
                total_trades: 8,
                errors_count: 0,
                symbols: vec!["BTC/USDT".to_string()],
                notes: "test".to_string(),
                run_id: None,
            }
        }

        let config = TradingConfig::default();
        let mut state = TradingState::new(200, 200);
        let mut ts = 1_000.0;
        for profit in [-2.4, -2.1, -1.8, -1.5, -1.3] {
            state.record_backtest(summary(ts, profit, ApproachAssessment::Marginal));
            ts += 1.0;
        }
        let latest = state
            .backtest_history
            .back()
            .cloned()
            .expect("latest backtest summary");

        crate::trading::apply_backtest_auto_tuning(&config, &mut state, &latest);

        assert!(
            state.backtest_auto_tune.active_trial.is_some(),
            "expected auto-tune trial to start after marginal sequence"
        );
        let overrides = state
            .config_overrides
            .as_ref()
            .expect("auto-tune should apply candidate overrides");
        assert!(
            overrides
                .fuzzy_confidence_threshold
                .unwrap_or(config.fuzzy_confidence_threshold)
                >= config.fuzzy_confidence_threshold,
            "expected stricter confidence gate"
        );
        assert!(
            overrides
                .micro_trade_max_usd
                .unwrap_or(config.micro_trade_max_usd)
                <= config.micro_trade_max_usd,
            "expected reduced risk sizing"
        );
        assert_eq!(
            overrides.max_open_positions, None,
            "backtest auto-tuning must not override the 40-position operator policy"
        );
    }

    #[test]
    fn backtest_auto_tuning_reverts_candidate_when_validation_underperforms() {
        use crate::trading::backtest::{ApproachAssessment, BacktestSummary};
        use crate::trading::state::TradingState;

        fn summary(ts: f64, profit: f64, assessment: ApproachAssessment) -> BacktestSummary {
            BacktestSummary {
                run_at: ts,
                assessment,
                profitability_pct: Some(profit),
                market_avg_pct: Some(0.0),
                beats_market: Some(profit > 0.0),
                total_trades: 8,
                errors_count: 0,
                symbols: vec!["BTC/USDT".to_string()],
                notes: "test".to_string(),
                run_id: None,
            }
        }

        let config = TradingConfig::default();
        let mut state = TradingState::new(200, 200);
        let mut ts = 2_000.0;
        for profit in [-2.6, -2.3, -2.1, -1.9, -1.8] {
            state.record_backtest(summary(ts, profit, ApproachAssessment::Marginal));
            ts += 1.0;
        }
        let latest = state
            .backtest_history
            .back()
            .cloned()
            .expect("latest backtest summary");
        crate::trading::apply_backtest_auto_tuning(&config, &mut state, &latest);
        assert!(state.backtest_auto_tune.active_trial.is_some());
        assert!(state.config_overrides.is_some());

        // Validation runs that fail to improve should trigger reversion.
        for profit in [-2.5, -2.7] {
            let validation = summary(ts, profit, ApproachAssessment::Unprofitable);
            ts += 1.0;
            state.record_backtest(validation.clone());
            crate::trading::apply_backtest_auto_tuning(&config, &mut state, &validation);
        }

        assert!(
            state.backtest_auto_tune.active_trial.is_none(),
            "trial should complete and clear"
        );
        assert!(
            state.config_overrides.is_none(),
            "underperforming validation should revert candidate overrides"
        );
        assert!(
            state.backtest_auto_tune.cooldown_until.is_some(),
            "reversion should trigger cooldown"
        );
    }

    // -----------------------------------------------------------------------
    // TradingState tests
    // -----------------------------------------------------------------------

    #[test]
    fn state_log_ring_enforces_size() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(5, 10);
        for i in 0..10 {
            state.log_info("test", format!("message {i}"));
        }
        assert_eq!(
            state.activity_log.len(),
            5,
            "ring buffer must cap at log_ring_size"
        );
        // Most recent message should be the last one written.
        assert!(
            state
                .activity_log
                .back()
                .unwrap()
                .message
                .contains("message 9")
        );
    }

    #[test]
    fn state_trade_ring_enforces_size() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 3);
        for i in 0..6u64 {
            state.record_trade(ExecutedTrade {
                ts: i as f64,
                exchange: "binance".to_string(),
                symbol: "BTC/USDT".to_string(),
                action: TradeAction::Buy,
                amount_usd: 5.0,
                price: Some(50000.0),
                order_id: Some(format!("ord-{i}")),
                confidence: 0.8,
                rationale: "test".to_string(),
                ai_votes: serde_json::Value::Null,
                fuzzy_confidence: 0.7,
                ai_confidence: 0.9,
                source: TradeRecordSource::Gail,
                regime_overlay: None,
                strategy: None,
            });
        }
        assert_eq!(
            state.recent_trades.len(),
            3,
            "trade ring must cap at trade_ring_size"
        );
        assert_eq!(
            state.trade_count, 6,
            "trade_count must reflect all recorded trades"
        );
    }

    #[test]
    fn state_imports_full_octobot_history_idempotently() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 2);
        state.record_trade(ExecutedTrade {
            ts: 30.0,
            exchange: "binance".to_string(),
            symbol: "BTC/USDT".to_string(),
            action: TradeAction::Buy,
            amount_usd: 5.0,
            price: Some(100.0),
            order_id: Some("gail-order".to_string()),
            confidence: 0.8,
            rationale: "gail".to_string(),
            ai_votes: serde_json::Value::Null,
            fuzzy_confidence: 0.7,
            ai_confidence: 0.9,
            source: TradeRecordSource::Gail,
            regime_overlay: None,
            strategy: None,
        });
        let imported = || {
            vec![
                ExecutedTrade {
                    ts: 10.0,
                    exchange: "binance".to_string(),
                    symbol: "ETH/USDT".to_string(),
                    action: TradeAction::Sell,
                    amount_usd: 4.0,
                    price: Some(200.0),
                    order_id: Some("octobot-order-1".to_string()),
                    confidence: 0.0,
                    rationale: "imported".to_string(),
                    ai_votes: serde_json::Value::Null,
                    fuzzy_confidence: 0.0,
                    ai_confidence: 0.0,
                    source: TradeRecordSource::OctobotImported,
                    regime_overlay: None,
                    strategy: None,
                },
                ExecutedTrade {
                    ts: 20.0,
                    exchange: "binance".to_string(),
                    symbol: "ETH/USDT".to_string(),
                    action: TradeAction::Buy,
                    amount_usd: 6.0,
                    price: Some(210.0),
                    order_id: Some("octobot-order-2".to_string()),
                    confidence: 0.0,
                    rationale: "imported".to_string(),
                    ai_votes: serde_json::Value::Null,
                    fuzzy_confidence: 0.0,
                    ai_confidence: 0.0,
                    source: TradeRecordSource::OctobotImported,
                    regime_overlay: None,
                    strategy: None,
                },
            ]
        };
        assert_eq!(state.import_trade_history(imported()), 2);
        assert_eq!(state.import_trade_history(imported()), 0);
        assert_eq!(state.trade_history_len(), 3);
        assert_eq!(state.recent_trades.len(), 2);
        assert_eq!(
            state.recent_trades[0].order_id.as_deref(),
            Some("octobot-order-2")
        );
        assert_eq!(
            state.recent_trades[1].order_id.as_deref(),
            Some("gail-order")
        );
        assert_eq!(state.trade_count, 1);
    }

    #[test]
    fn state_record_trade_updates_last_trade_at() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 100);
        assert!(state.last_trade_at.is_none());
        state.record_trade(ExecutedTrade {
            ts: 12345.0,
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            action: TradeAction::Sell,
            amount_usd: 10.0,
            price: None,
            order_id: None,
            confidence: 0.7,
            rationale: String::new(),
            ai_votes: serde_json::Value::Null,
            fuzzy_confidence: 0.6,
            ai_confidence: 0.8,
            source: TradeRecordSource::Gail,
            regime_overlay: None,
            strategy: None,
        });
        assert_eq!(state.last_trade_at, Some(12345.0));
    }

    #[test]
    fn state_log_error_sets_last_error() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 100);
        assert!(state.last_error.is_none());
        state.log_error("test", "something went wrong");
        assert_eq!(state.last_error.as_deref(), Some("something went wrong"));
    }

    #[test]
    fn state_status_snapshot_reflects_state() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 100);
        state.evaluation_count = 7;
        state.trade_count = 3;
        state.paused = true;
        state.current_portfolio = Some(OctobotPortfolio {
            currencies: [
                (
                    "BTC".to_string(),
                    CurrencyBalance {
                        total: 0.1,
                        value_usd: Some(5_000.0),
                        ..CurrencyBalance::default()
                    },
                ),
                (
                    "ETH".to_string(),
                    CurrencyBalance {
                        total: 1.0,
                        value_usd: Some(3_000.0),
                        ..CurrencyBalance::default()
                    },
                ),
            ]
            .into_iter()
            .collect(),
            ..OctobotPortfolio::default()
        });
        let snap = state.status_snapshot(true);
        assert!(snap.enabled);
        assert!(snap.paused);
        assert_eq!(snap.evaluation_count, 7);
        assert_eq!(snap.trade_count, 3);
        assert_eq!(snap.open_positions, 2);
        assert_eq!(snap.quant_mode, "shadow");
        assert_eq!(snap.quant_active_parameter_id, "balanced-v1");
        assert_eq!(snap.quant_pending_evaluations, 0);
    }

    #[test]
    fn unvalued_non_cash_assets_do_not_count_as_open_positions() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 100);
        state.current_portfolio = Some(OctobotPortfolio {
            currencies: [
                (
                    "BTC".to_string(),
                    CurrencyBalance {
                        total: 0.1,
                        value_usd: Some(100.0),
                        ..CurrencyBalance::default()
                    },
                ),
                (
                    "UNKNOWN".to_string(),
                    CurrencyBalance {
                        total: 100.0,
                        value_usd: None,
                        ..CurrencyBalance::default()
                    },
                ),
            ]
            .into_iter()
            .collect(),
            ..OctobotPortfolio::default()
        });
        assert_eq!(state.open_position_count(), 1);
    }

    #[test]
    fn state_take_override_clears_it() {
        use crate::trading::state::TradingState;
        let mut state = TradingState::new(100, 100);
        state.pending_override = Some(TradeOverride {
            action: TradeAction::Buy,
            exchange: Some("binance".to_string()),
            symbol: Some("BTC/USDT".to_string()),
            amount_usd: Some(10.0),
            reason: None,
            issued_at: 0.0,
            issued_by: "pbisaacs".to_string(),
        });
        let ov = state.take_override();
        assert!(ov.is_some());
        assert!(
            state.pending_override.is_none(),
            "override must be cleared after take"
        );
    }

    #[tokio::test]
    async fn shared_state_persist_and_restore() {
        let state = SharedTradingState::new(100, 50);

        // Write some data.
        {
            let mut s = state.0.lock().await;
            s.paused = true;
            s.evaluation_count = 42;
            s.trade_count = 6; // record_trade will increment this to 7
            s.record_trade(ExecutedTrade {
                ts: 99999.0,
                exchange: "kraken".to_string(),
                symbol: "ETH/USDT".to_string(),
                action: TradeAction::Buy,
                amount_usd: 5.0,
                price: Some(3000.0),
                order_id: Some("test-order".to_string()),
                confidence: 0.75,
                rationale: "persist test".to_string(),
                ai_votes: serde_json::Value::Null,
                fuzzy_confidence: 0.6,
                ai_confidence: 0.9,
                source: TradeRecordSource::Gail,
                regime_overlay: None,
                strategy: None,
            });
            s.in_flight_order_intents.insert(
                "BUY|ETH/USDT".to_string(),
                ExecutionIntentClaim {
                    authority: "gail".to_string(),
                    claimed_at: 99_999.0,
                    expires_at: 100_179.0,
                },
            );
            s.outcome_ledger.record(
                TradeMarkout {
                    order_id: "test-order".to_string(),
                    executed_at: 99_999.0,
                    due_at: 100_899.0,
                    exchange: "kraken".to_string(),
                    symbol: "ETH/USDT".to_string(),
                    action: TradeAction::Buy,
                    amount_usd: 5.0,
                    entry_price: 3_000.0,
                    ..TradeMarkout::default()
                },
                100,
            );
            s.quant_migration.mode = crate::trading::quant::QuantMode::Primary;
            s.quant_migration.active_parameter_id = "fast-trend-v1".to_string();
            s.quant_migration.promoted_at = Some(99_999.0);
            s.quant_migration
                .pending
                .push_back(crate::trading::quant::QuantPendingEvaluation {
                    evaluation_id: "quant-pending".to_string(),
                    symbol: "ETH/USDT".to_string(),
                    exchange: "kraken".to_string(),
                    entry_price: 3_000.0,
                    ..crate::trading::quant::QuantPendingEvaluation::default()
                });
        }

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        let tmp_path = tmp.path().to_path_buf();
        state
            .persist_checked(&tmp_path)
            .await
            .expect("state should persist atomically");

        // Restore into a fresh state.
        let restored = SharedTradingState::new(100, 50);
        restored.restore(&tmp_path).await;
        let s = restored.0.lock().await;
        assert!(s.paused, "operator pause must survive restart");
        assert_eq!(s.evaluation_count, 42);
        assert_eq!(s.trade_count, 7);
        assert_eq!(s.recent_trades.len(), 1);
        assert_eq!(s.recent_trades[0].exchange, "kraken");
        assert_eq!(s.in_flight_order_intents.len(), 1);
        assert_eq!(s.in_flight_order_intents["BUY|ETH/USDT"].authority, "gail");
        assert_eq!(s.outcome_ledger.observations.len(), 1);
        assert_eq!(s.outcome_ledger.observations[0].order_id, "test-order");
        assert_eq!(
            s.quant_migration.mode,
            crate::trading::quant::QuantMode::Primary
        );
        assert_eq!(s.quant_migration.active_parameter_id, "fast-trend-v1");
        assert_eq!(s.quant_migration.promoted_at, Some(99_999.0));
        assert_eq!(s.quant_migration.pending.len(), 1);
        assert_eq!(s.quant_migration.pending[0].evaluation_id, "quant-pending");
    }

    #[tokio::test]
    async fn restarts_neither_reset_nor_shorten_the_paper_window() {
        let storage = tempfile::tempdir().unwrap();
        let mut config = default_config();
        config.data_path = storage.path().join("state.json").display().to_string();
        config.paper_qualification_min_evaluations = 4;
        config.paper_qualification_min_validated_intents = 2;
        let path = PathBuf::from(&config.data_path);
        let policy = super::super::paper_qualification_policy(&config);
        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let now = super::super::now_ts();
        let window = |state: &crate::trading::state::TradingState| {
            serde_json::to_value(&state.paper_qualification).unwrap()
        };

        let mut state = SharedTradingState::new(100, 50);
        {
            // An earlier build left a large counter and a qualified window.
            let mut current = state.0.lock().await;
            current.evaluation_count = 1_000;
            for (count, key) in [(900, "old:x"), (1_000, "old:y")] {
                current.paper_qualification.observe_intent(
                    SOURCE_SIGNAL,
                    "previous-build",
                    key,
                    count,
                    now,
                    policy,
                );
            }
            assert!(
                current
                    .paper_qualification
                    .is_qualified("previous-build", now, policy)
            );
        }

        let mut started_at = None;
        for completed in 0..=config.paper_qualification_min_evaluations {
            super::super::record_completed_evaluation(&state, &config, None, now, now).await;
            {
                let mut current = state.0.lock().await;
                let count = current.evaluation_count;
                let paper = &mut current.paper_qualification;
                assert_eq!(paper.build_revision, revision);
                assert_eq!(paper.evaluation_count_at_start, 1_001);
                assert_eq!(paper.observed_evaluations, completed);
                assert!(paper.started_at.is_some());
                if completed == 0 {
                    started_at = paper.started_at;
                    assert_eq!(paper.validated_intents, 0, "nothing carried over");
                    paper.observe_intent(SOURCE_SIGNAL, &revision, "new:x", count, now, policy);
                    paper.observe_intent(SOURCE_SIGNAL, &revision, "new:y", count, now, policy);
                }
                assert_eq!(paper.started_at, started_at, "the window did not restart");
                assert_eq!(paper.validated_intents, 2);
                assert!(!paper.is_qualified(&revision, now, policy));
            }

            // The process restarts after every single evaluation.
            state.persist_checked(&path).await.unwrap();
            let restarted = SharedTradingState::new(100, 50);
            restarted.restore(&path).await;
            assert_eq!(
                window(&*restarted.0.lock().await),
                window(&*state.0.lock().await),
                "a restart changes nothing"
            );
            state = restarted;
        }

        let mut current = state.0.lock().await;
        assert_eq!(
            current
                .activity_log
                .iter()
                .filter(|entry| entry.message == "Paper qualification window opened")
                .count(),
            1
        );
        let count = current.evaluation_count;
        let paper = &mut current.paper_qualification;
        paper.observe_intent(SOURCE_SIGNAL, &revision, "new:x", count, now, policy);
        assert!(paper.is_qualified(&revision, now, policy));
        drop(current);

        // A changed decision setting is a new revision: nothing carries over.
        config.fuzzy_weight /= 2.0;
        let changed =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        assert_ne!(changed, revision);
        super::super::record_completed_evaluation(&state, &config, None, now, now).await;
        let current = state.0.lock().await;
        let paper = &current.paper_qualification;
        assert_eq!(paper.build_revision, changed);
        assert_eq!(paper.evaluation_count_at_start, current.evaluation_count);
        assert_eq!(
            (paper.observed_evaluations, paper.validated_intents),
            (0, 0)
        );
        assert!(!paper.is_qualified(&revision, now, policy));
        assert!(!paper.is_qualified(&changed, now, policy));
    }

    #[tokio::test]
    async fn shared_state_persist_includes_null_log_context_field() {
        let state = SharedTradingState::new(100, 50);
        state.log_info("startup", "no context payload").await;

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        state.persist(&tmp.path().to_path_buf()).await;

        let payload: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tmp.path()).expect("state json"))
                .expect("valid state payload");
        assert!(
            payload["activity_log"][0].get("context").is_some(),
            "persisted activity_log entries must include context for backward compatibility"
        );
        assert!(payload["activity_log"][0]["context"].is_null());
    }

    #[tokio::test]
    async fn shared_state_restore_accepts_legacy_log_entries_without_context() {
        use crate::trading::state::TradingState;

        let mut legacy = TradingState::new(100, 50);
        legacy.evaluation_count = 17;
        legacy.log_info("startup", "legacy entry");
        let mut payload = serde_json::to_value(&legacy).expect("state json");
        payload["activity_log"][0]
            .as_object_mut()
            .expect("legacy log object")
            .remove("context");
        payload
            .as_object_mut()
            .expect("legacy state object")
            .remove("quant_migration");

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        std::fs::write(
            tmp.path(),
            serde_json::to_string_pretty(&payload).expect("legacy state json"),
        )
        .expect("write legacy state");

        let restored = SharedTradingState::new(100, 50);
        restored.restore(&tmp.path().to_path_buf()).await;
        let s = restored.0.lock().await;
        assert_eq!(s.evaluation_count, 17);
        assert_eq!(s.activity_log.front().unwrap().message, "legacy entry");
        assert!(s.activity_log.front().unwrap().context.is_null());
        assert_eq!(
            s.quant_migration.mode,
            crate::trading::quant::QuantMode::Shadow
        );
        drop(s);

        let repaired: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path()).expect("read repaired state"),
        )
        .expect("repaired state json");
        assert!(repaired["activity_log"][0].get("context").is_some());
    }

    #[tokio::test]
    async fn shared_state_restore_missing_file_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trading_state.json");
        let state = SharedTradingState::new(100, 50);
        assert_eq!(state.restore(&path).await, StateRestoreOutcome::Fresh);
        let s = state.0.lock().await;
        assert_eq!(s.evaluation_count, 0);
        assert!(!s.paused, "a missing state file is a fresh, unpaused start");
        assert!(s.state_restore_failure.is_none());
        assert!(quarantined_siblings(&path).is_empty());
    }

    // -----------------------------------------------------------------------
    // Fail-safe restore (GAIL-G06): a state file that exists but cannot be
    // read or parsed must never be treated as "no state".
    // -----------------------------------------------------------------------

    /// Files next to `path` named `<file name>.corrupt-*`.
    fn quarantined_siblings(path: &std::path::Path) -> Vec<PathBuf> {
        let prefix = format!("{}.corrupt-", path.file_name().unwrap().to_str().unwrap());
        let mut found = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|candidate| {
                candidate
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with(&prefix))
            })
            .collect::<Vec<_>>();
        found.sort();
        found
    }

    /// A value for every persisted field that differs from a fresh start.
    fn every_field_set() -> serde_json::Value {
        let trade = |id: &str, ts: f64| {
            json!({
                "ts": ts, "exchange": "venue-a", "symbol": "AAA/USDT", "action": "buy",
                "amount_usd": 12.5, "price": 2.0, "order_id": id, "confidence": 0.75,
                "rationale": "test", "ai_votes": { "buy": 2 }, "fuzzy_confidence": 0.5,
                "ai_confidence": 0.25, "source": "octobot_imported", "strategy": "test"
            })
        };
        let backtest = json!({
            "run_at": 5.0, "assessment": "marginal", "profitability_pct": 1.5,
            "market_avg_pct": 0.5, "beats_market": true, "total_trades": 3, "errors_count": 1,
            "symbols": ["AAA/USDT"], "notes": "test", "run_id": 9
        });
        let regime =
            json!({ "fear_greed": 40.0, "fear_greed_date": "2030-01-01", "trend_pct": -2.5 });
        let sample = json!({
            "exchange": "venue-a", "symbol": "AAA/USDT", "at": 100.0, "due_at": 200.0,
            "entry_price": 2.0, "low_price": 1.5, "high_price": 2.5, "advisor_risk": 0.5,
            "volatility_day_pct": 3.0, "regime": regime, "cost_bps": 50.0, "min_edge_bps": 20.0
        });
        let side = |threshold: f64| {
            json!({
                "threshold": threshold, "fitted_at": 300.0,
                "model": {
                    "groups": ["market_volatility"],
                    "scale": { "mean": [1.5], "sd": [0.5] },
                    "logistic": { "intercept": -1.25, "weights": [0.75] },
                    "reference": [0.125, 0.25, 0.5]
                },
                "calibration": {
                    "samples": 40, "out_of_sample": 30, "adverse_rate": 0.25,
                    "steps": [{ "group": "market_volatility", "brier_change": -0.5,
                                "interval_95": [-0.75, -0.25], "accepted": true }]
                },
                "review": { "at": 300.0, "from": 0.5, "to": threshold, "reason": "test" },
                "changes": [{ "at": 300.0, "from": 0.5, "to": threshold, "reason": "test" }]
            })
        };
        let markout = json!({ "order_id": "m-1", "due_at": 9.0, "exchange": "venue-a", "gate_percentile": 0.5 });
        // In parts: one literal this long exceeds the macro recursion limit.
        let mut state = json!({
            "paused": true,
            "last_evaluation_at": 11.0,
            "last_trade_at": 12.0,
            "evaluation_count": 13,
            "trade_count": 14,
            "pending_override": { "action": "sell", "exchange": null, "symbol": null, "amount_usd": 1.0,
                                  "reason": null, "issued_at": 1.0, "issued_by": "test" },
            "current_portfolio": { "currencies": { "AAA": { "free": 1.0, "locked": 0.0, "total": 1.0, "value_usd": 2.0 } },
                                   "total_value_usd": 2.0 },
            "open_positions": [{ "id": "o-1", "exchange": "venue-a", "symbol": "AAA/USDT", "side": "buy",
                                 "order_type": "limit", "amount": 1.0, "price": 2.0, "status": "open", "timestamp": 1.0 }],
            "available_exchanges": [{ "name": "venue-a", "enabled": true, "symbols": ["AAA/USDT"] }],
            "exchange_circuit": { "venue-a": { "consecutive_failures": 2, "opened_until": 50.0, "last_error": "test" } },
            "recent_trades": [trade("t-1", 1.0), trade("t-2", 2.0)],
            "trade_history": [trade("t-1", 1.0), trade("t-2", 2.0)],
            "activity_log": [{ "ts": 1.0, "level": "info", "category": "test", "message": "kept", "context": { "a": 1 } }]
        });
        let more = [
            json!({
                "last_error": "test",
                "config_overrides": { "max_open_positions": 3, "target_currencies": ["AAA"] },
                "log_ring_size": 70,
                "trade_ring_size": 50,
                "last_backtest": backtest,
                "backtest_in_progress": true,
                "backtest_history": [backtest],
                "backtest_auto_tune": { "cooldown_until": 60.0, "last_action": "test", "last_action_at": 6.0 },
                "api_schema": { "version": 3, "updated_at": 7.0, "numeric_hints": { "a": 0.5 },
                                "endpoints": { "GET /a": { "method": "GET", "path_template": "/a", "success_count": 4 } } },
                "observed_external_log_fingerprints": ["f-1"],
                "in_flight_order_intents": { "BUY|AAA/USDT": { "authority": "gail", "claimed_at": 1.0, "expires_at": 2.0 } },
                "outcome_ledger": { "observations": [markout] },
                // The weights add up to exactly 1: a restart divides them by
                // their sum, which moves the last bit of other values.
                "quant_migration": { "mode": "primary", "promotion_streak": 2, "initialized_at": 1.0, "total_resolved": 5,
                                     "pending": [{ "evaluation_id": "q-1", "entry_price": 2.0 }],
                                     "active_parameter_id": "exact",
                                     "parameter_sets": [{ "id": "exact", "short_momentum_weight": 0.5,
                                                          "mid_momentum_weight": 0.25, "long_momentum_weight": 0.125,
                                                          "live_momentum_weight": 0.125 }] }
            }),
            json!({
                "last_native_quant_backtest": { "generated_at": 8.0, "frames": 90, "rejection_reasons": ["test"] },
                "quant_edge_calibration": { "pending": [{ "observation_id": "h-1", "horizon_seconds": 900 }],
                                            "last_recorded_by_horizon": { "900": 3.0 } },
                "execution_telemetry": { "observations": [{ "order_id": "t-1", "fill_price": 2.0 }] },
                "paper_qualification": { "build_revision": "revision-a", "started_at": 10.0, "last_observation_at": 11.0,
                                         "qualified_at": 12.0, "evaluation_count_at_start": 5, "observed_evaluations": 8,
                                         "validated_intents": 2, "duplicate_intents_rejected": 1,
                                         "validated_by_source": { "signal": 2 }, "recent_intents": { "buy:x": 20.0 } },
                "alpha_sleeves": { "evaluations": 4, "last_evaluated_at": 5.0, "last_recorded_by_sleeve": { "pairs": 1.0 } },
                "llm_risk_overlay": { "updated_at": 1.0, "expires_at": 2.0, "risk_score": 0.25, "veto": true, "responders": 3 },
                "regime_overlay": { "assets": { "AAA": { "symbol": "AAA/USDT", "last_switch_at": 4.0 } },
                                    "last_refresh_at": 5.0, "exit_orders_total": 2 }
            }),
            json!({
                "bgb_float": { "last_check_at": 9.0, "last_value_usd": 3.0, "last_top_up_at": 8.0, "top_ups": 2,
                               "spent_usd": 6.0, "paper_top_ups": 1, "paper_spent_usd": 1.0, "spend_day": 4,
                               "spent_today_usd": 3.0, "last_error": "test" },
                "state_restore_failure": { "detected_at": 1.0, "state_path": "a", "kind": "parse", "error": "test" },
                "advised_markets": [{ "exchange": "venue-a", "symbol": "AAA/USDT", "last_advised_at": 5.0 }],
                "venues_read": ["venue-a"],
                "setting_changes": { "changes": [{ "at": 3.0, "setting": "max_open_positions", "value": 3,
                                                   "source": "operator" }] },
                "observations": { "pairs": { "venue-a|AAA/USDT": { "signature": 7, "price": 2.0, "first_seen_at": 1.0,
                                                                   "last_seen_at": 2.0, "intervals": [30.0, 60.0] } } },
                "risk_gate": { "pending": [sample], "resolved": [sample], "expired": 2, "buy": side(0.25), "sell": side(0.75) },
                "evidence": { "regime_tags": regime, "shadow_outcomes": { "observations": [markout] },
                              "live_attempts": [{ "at": 1.0, "source": "signal", "result": "placed" }],
                              "last_refresh_at": 2.0, "report": { "a": 1 } },
                "reversal": { "open": [{ "exchange": "venue-a", "symbol": "AAA/USDT", "at": 1.0, "entry_price": 2.0 }],
                              "resolved": [{ "exchange": "venue-a", "symbol": "BBB/USDT", "at": 1.0, "net_bps": -5.0 }],
                              "expired": 3 }
            }),
        ];
        for part in more {
            let fields = part.as_object().unwrap().clone();
            state.as_object_mut().unwrap().extend(fields);
        }
        state
    }

    async fn saved_state(path: &std::path::Path) -> serde_json::Map<String, serde_json::Value> {
        let raw = tokio::fs::read_to_string(path).await.unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    #[tokio::test]
    async fn every_saved_field_survives_a_restart() {
        use crate::trading::state::TradingState;

        // The reasons are given in `SharedTradingState::restore`.
        const NOT_RESTORED: [&str; 6] = [
            "pending_override",
            "current_portfolio",
            "open_positions",
            "available_exchanges",
            "last_error",
            "backtest_in_progress",
        ];
        let dir = tempfile::tempdir().unwrap();
        let (first, second) = (
            dir.path().join("first.json"),
            dir.path().join("second.json"),
        );
        let mut full = every_field_set();
        // The only field with one right value: the running build wrote it.
        full["state_writer"] = json!(crate::build_info::revision());
        let state = SharedTradingState::new(70, 50);
        {
            let mut current = state.0.lock().await;
            *current = serde_json::from_value::<TradingState>(full).unwrap();
            current.quant_migration.normalize();
        }
        state.persist_checked(&first).await.unwrap();
        let mut before = saved_state(&first).await;
        let fresh = serde_json::to_value(TradingState::new(100, 100)).unwrap();
        for (field, value) in fresh.as_object().unwrap() {
            assert!(
                before[field] != *value || field == "state_writer",
                "give {field} a value that differs from a fresh start"
            );
        }

        let restarted = SharedTradingState::new(70, 50);
        assert_eq!(
            restarted.restore(&first).await,
            StateRestoreOutcome::Restored
        );
        restarted.persist_checked(&second).await.unwrap();
        let mut after = saved_state(&second).await;

        for field in NOT_RESTORED {
            before.remove(field);
            assert_eq!(after.remove(field).as_ref(), fresh.get(field), "{field}");
        }
        let log = after["activity_log"].as_array_mut().unwrap();
        assert_eq!(
            log.pop().unwrap()["message"],
            json!("Restored trading state from disk")
        );
        let lost = before
            .iter()
            .filter(|(field, value)| after.get(*field) != Some(value))
            .map(|(field, _)| field.as_str())
            .collect::<Vec<_>>();
        assert!(lost.is_empty(), "lost by a restart: {lost:?}");
        assert_eq!(before, after);
    }

    /// `state` as a build from before these fields saves it.
    fn as_an_older_build_saves_it(state: &mut serde_json::Map<String, serde_json::Value>) {
        for field in [
            "state_writer",
            "setting_changes",
            "observations",
            "risk_gate",
            "evidence",
            "reversal",
        ] {
            state.remove(field);
        }
        if let Some(paper) = state["paper_qualification"].as_object_mut() {
            paper.remove("validated_by_source");
        }
    }

    #[tokio::test]
    async fn a_state_from_an_older_build_loads_with_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.json");
        let mut old = every_field_set().as_object().unwrap().clone();
        as_an_older_build_saves_it(&mut old);
        std::fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();

        let state = SharedTradingState::new(70, 50);
        assert_eq!(state.restore(&path).await, StateRestoreOutcome::Restored);
        state.persist_checked(&path).await.unwrap();
        let saved = saved_state(&path).await;
        let fresh = serde_json::to_value(crate::trading::state::TradingState::new(70, 50)).unwrap();
        for field in [
            "observations",
            "risk_gate",
            "evidence",
            "reversal",
            "paper_qualification",
        ] {
            assert_eq!(saved.get(field), fresh.get(field), "{field}");
        }
        for field in ["paused", "trade_history", "bgb_float", "outcome_ledger"] {
            assert_ne!(saved.get(field), fresh.get(field), "{field} is kept");
        }
    }

    #[tokio::test]
    async fn one_damaged_part_does_not_silently_reset_the_rest() {
        for field in ["risk_gate", "observations", "evidence", "reversal"] {
            let mut state = every_field_set();
            state["paused"] = json!(false);
            state["state_restore_failure"] = json!(null);
            state[field] = json!([1, "damaged"]);
            assert_damaged_state_fails_safe(&serde_json::to_vec(&state).unwrap()).await;
        }
    }

    #[tokio::test]
    async fn evaluations_of_a_build_rolled_back_to_never_count() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = default_config();
        config.paper_qualification_min_evaluations = 4;
        config.paper_qualification_min_validated_intents = 2;
        let path = dir.path().join("state.json");
        let policy = super::super::paper_qualification_policy(&config);
        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let now = super::super::now_ts();

        // This build sees its two intents and two of its four evaluations.
        let state = SharedTradingState::new(100, 50);
        for _ in 0..3 {
            super::super::record_completed_evaluation(&state, &config, None, now, now).await;
        }
        {
            let mut current = state.0.lock().await;
            let count = current.evaluation_count;
            let paper = &mut current.paper_qualification;
            paper.observe_intent(SOURCE_SIGNAL, &revision, "a", count, now, policy);
            paper.observe_intent(SOURCE_SIGNAL, &revision, "b", count, now, policy);
            assert_eq!(
                (paper.observed_evaluations, paper.validated_intents),
                (2, 2)
            );
        }
        state.persist_checked(&path).await.unwrap();

        // Rolled back: the older build runs ten evaluations and leaves the
        // window alone, because it only resets it at an intent.
        let mut saved = saved_state(&path).await;
        as_an_older_build_saves_it(&mut saved);
        saved.insert("evaluation_count".into(), json!(13));
        assert_eq!(
            saved["paper_qualification"]["build_revision"],
            json!(revision)
        );
        std::fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();

        // The same build again: it starts from nothing.
        let state = SharedTradingState::new(100, 50);
        assert_eq!(state.restore(&path).await, StateRestoreOutcome::Restored);
        super::super::record_completed_evaluation(&state, &config, None, now, now).await;
        let mut current = state.0.lock().await;
        assert_eq!(current.evaluation_count, 14);
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.message.starts_with("Another build wrote"))
        );
        let paper = &mut current.paper_qualification;
        assert_eq!(paper.build_revision, revision);
        assert_eq!(paper.evaluation_count_at_start, 14);
        assert_eq!(
            (paper.observed_evaluations, paper.validated_intents),
            (0, 0)
        );
        paper.observe_intent(SOURCE_SIGNAL, &revision, "a", 14, now, policy);
        paper.observe_intent(SOURCE_SIGNAL, &revision, "b", 14, now, policy);
        assert!(!paper.is_qualified(&revision, now, policy));
    }

    /// A persisted snapshot carrying the state G06 says must not be lost.
    async fn operator_state_snapshot_bytes() -> Vec<u8> {
        let state = SharedTradingState::new(100, 50);
        {
            let mut s = state.0.lock().await;
            s.paused = false;
            s.evaluation_count = 1234;
            s.in_flight_order_intents.insert(
                "BUY|BTC/USDT".to_string(),
                ExecutionIntentClaim {
                    authority: "gail".to_string(),
                    claimed_at: 1_000.0,
                    expires_at: 1_180.0,
                },
            );
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshot.json");
        state.persist_checked(&path).await.unwrap();
        std::fs::read(&path).unwrap()
    }

    /// Restore `bytes` from a fresh state directory and check the fail-safe
    /// contract: trading starts paused, the damaged bytes survive in a
    /// quarantined sibling, and the next persist does not destroy them.
    async fn assert_damaged_state_fails_safe(bytes: &[u8]) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trading_state.json");
        std::fs::write(&path, bytes).unwrap();

        let state = SharedTradingState::new(100, 50);
        let outcome = state.restore(&path).await;
        assert!(
            state.0.lock().await.paused,
            "an unparseable state file must start trading paused"
        );
        let StateRestoreOutcome::FailedSafe(failure) = outcome else {
            panic!("expected a fail-safe restore, got {outcome:?}");
        };
        assert_eq!(failure.kind, "parse");
        assert_eq!(failure.state_path, path.display().to_string());
        assert!(failure.quarantine_error.is_none());
        {
            let s = state.0.lock().await;
            let status = s.status_snapshot(true);
            assert!(status.paused);
            assert_eq!(status.state_restore_failure.as_ref(), Some(&failure));
            let last_error = status.last_error.expect("restore failure is reported");
            assert!(
                last_error.contains(failure.quarantined_path.as_deref().unwrap()),
                "the error must say where the file went: {last_error}"
            );
        }

        state
            .persist_checked(&path)
            .await
            .expect("persisting after quarantine must work");
        let quarantined = quarantined_siblings(&path);
        assert_eq!(quarantined.len(), 1, "damaged file must be moved aside");
        assert_eq!(
            failure.quarantined_path.as_deref(),
            Some(quarantined[0].display().to_string().as_str())
        );
        assert_eq!(
            std::fs::read(&quarantined[0]).unwrap(),
            bytes,
            "the damaged file must be preserved byte for byte"
        );
        let rewritten: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(rewritten["paused"], json!(true), "pause must be durable");

        // A further restart keeps both the pause and the explanation until an
        // operator resumes trading.
        let restarted = SharedTradingState::new(100, 50);
        assert_eq!(
            restarted.restore(&path).await,
            StateRestoreOutcome::Restored
        );
        let mut s = restarted.0.lock().await;
        assert!(s.paused);
        assert_eq!(s.state_restore_failure.as_ref(), Some(&failure));
        assert_eq!(s.acknowledge_state_restore_failure(), Some(failure));
        assert!(s.status_snapshot(true).state_restore_failure.is_none());
    }

    #[tokio::test]
    async fn restore_corrupt_json_starts_paused_and_preserves_file() {
        assert_damaged_state_fails_safe(b"{ this is not json ]").await;
    }

    #[tokio::test]
    async fn restore_truncated_state_starts_paused_and_preserves_file() {
        let full = operator_state_snapshot_bytes().await;
        assert_damaged_state_fails_safe(&full[..full.len() / 2]).await;
    }

    #[tokio::test]
    async fn restore_wrong_shape_state_starts_paused_and_preserves_file() {
        // Valid JSON, but not a TradingState (e.g. an operator copied the
        // wrong file into place).
        assert_damaged_state_fails_safe(br#"{"paused": "yes", "trade_count": -1}"#).await;
    }

    #[tokio::test]
    async fn restore_unreadable_path_starts_paused_and_moves_it_aside() {
        // A directory at the state path cannot be read even as root, so this
        // exercises the I/O error branch on every CI runner.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trading_state.json");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("marker"), b"operator data").unwrap();

        let state = SharedTradingState::new(100, 50);
        let outcome = state.restore(&path).await;
        assert!(
            state.0.lock().await.paused,
            "an unreadable state path must start trading paused"
        );
        assert!(
            matches!(&outcome, StateRestoreOutcome::FailedSafe(failure) if failure.kind == "read"),
            "{outcome:?}"
        );
        state
            .persist_checked(&path)
            .await
            .expect("persisting after quarantine must work");
        let quarantined = quarantined_siblings(&path);
        assert_eq!(quarantined.len(), 1);
        assert_eq!(
            std::fs::read(quarantined[0].join("marker")).unwrap(),
            b"operator data"
        );
        assert!(path.is_file(), "a fresh snapshot replaces the moved path");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn restore_permission_denied_starts_paused_and_preserves_file() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trading_state.json");
        let original = operator_state_snapshot_bytes().await;
        std::fs::write(&path, &original).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read(&path).is_ok() {
            // Running as root: permissions are not enforced, nothing to test.
            return;
        }

        let state = SharedTradingState::new(100, 50);
        state.restore(&path).await;
        assert!(state.0.lock().await.paused);
        assert_eq!(state.0.lock().await.evaluation_count, 0);
        state.persist_checked(&path).await.unwrap();
        let quarantined = quarantined_siblings(&path);
        assert_eq!(quarantined.len(), 1);
        std::fs::set_permissions(&quarantined[0], std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(std::fs::read(&quarantined[0]).unwrap(), original);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn restore_refuses_to_overwrite_a_state_file_it_cannot_move_aside() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let state_dir = dir.path().join("state");
        std::fs::create_dir(&state_dir).unwrap();
        let path = state_dir.join("trading_state.json");
        let original = operator_state_snapshot_bytes().await;
        std::fs::write(&path, &original).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::read(&path).is_ok() {
            std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            return; // Running as root.
        }

        let state = SharedTradingState::new(100, 50);
        let outcome = state.restore(&path).await;
        assert!(state.0.lock().await.paused);
        let StateRestoreOutcome::FailedSafe(failure) = outcome else {
            panic!("expected a fail-safe restore, got {outcome:?}");
        };
        assert_eq!(failure.kind, "read");
        assert!(failure.quarantined_path.is_none());
        assert!(failure.quarantine_error.is_some());
        assert!(
            state.persist_checked(&path).await.is_err(),
            "persisting must fail while the unreadable file is still in place"
        );
        assert!(path.exists(), "the unreadable file stays where it was");

        // Once the directory is writable again the next persist moves the
        // file aside first and only then writes the fresh snapshot.
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        state.persist_checked(&path).await.unwrap();
        let quarantined = quarantined_siblings(&path);
        assert_eq!(quarantined.len(), 1);
        std::fs::set_permissions(&quarantined[0], std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(std::fs::read(&quarantined[0]).unwrap(), original);
        let s = state.0.lock().await;
        let recorded = s.state_restore_failure.as_ref().unwrap();
        assert_eq!(
            recorded.quarantined_path.as_deref(),
            Some(quarantined[0].display().to_string().as_str())
        );
        assert!(recorded.quarantine_error.is_none());
    }

    // -----------------------------------------------------------------------
    // FuzzyEngine tests
    // -----------------------------------------------------------------------

    #[test]
    fn fuzzy_signal_always_in_range() {
        let engine = FuzzyEngine::new();
        let test_values = [-1.0, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0];
        for &pt in &test_values {
            for &ai in &test_values {
                for &rs in &[-0.5_f64, 0.0, 0.5] {
                    for &pe in &[0.1_f64, 0.5, 0.9] {
                        let out = engine.evaluate(&FuzzyInputs {
                            price_trend: pt,
                            volume_ratio: 1.0,
                            ai_consensus: ai,
                            research_sentiment: rs,
                            portfolio_exposure: pe,
                        });
                        assert!(
                            out.signal >= -1.0 && out.signal <= 1.0,
                            "signal {:.4} out of [-1,1] for pt={pt} ai={ai}",
                            out.signal
                        );
                        assert!(
                            out.confidence >= 0.0 && out.confidence <= 1.0,
                            "confidence {:.4} out of [0,1]",
                            out.confidence
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fuzzy_bullish_inputs_produce_positive_signal() {
        let engine = FuzzyEngine::new();
        let out = engine.evaluate(&bullish_inputs());
        assert!(
            out.signal > 0.2,
            "strongly bullish inputs should produce positive signal, got {:.4}",
            out.signal
        );
    }

    #[test]
    fn fuzzy_bearish_inputs_produce_negative_signal() {
        let engine = FuzzyEngine::new();
        let out = engine.evaluate(&bearish_inputs());
        assert!(
            out.signal < -0.2,
            "strongly bearish inputs should produce negative signal, got {:.4}",
            out.signal
        );
    }

    #[test]
    fn fuzzy_neutral_inputs_produce_hold_ish_signal() {
        let engine = FuzzyEngine::new();
        let out = engine.evaluate(&FuzzyInputs::default());
        assert!(
            out.signal.abs() < 0.4,
            "neutral inputs should produce hold-ish signal, got {:.4}",
            out.signal
        );
    }

    #[test]
    fn fuzzy_signal_directional_monotonicity() {
        // Increasing ai_consensus while keeping other inputs constant should
        // not decrease the signal.
        let engine = FuzzyEngine::new();
        let mut prev_signal = f64::NEG_INFINITY;
        for &ai in &[-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            let out = engine.evaluate(&FuzzyInputs {
                price_trend: 0.5,
                volume_ratio: 1.2,
                ai_consensus: ai,
                research_sentiment: 0.0,
                portfolio_exposure: 0.3,
            });
            assert!(
                out.signal >= prev_signal - 0.2,
                "signal should not sharply decrease as ai_consensus increases: prev={:.4} cur={:.4} ai={ai}",
                prev_signal,
                out.signal
            );
            prev_signal = out.signal;
        }
    }

    #[test]
    fn fuzzy_high_overexposure_inhibits_strong_buy() {
        let engine = FuzzyEngine::new();
        // Portfolio fully invested (overweight) with bullish signal.
        let out_overweight = engine.evaluate(&FuzzyInputs {
            price_trend: 0.8,
            volume_ratio: 1.5,
            ai_consensus: 0.8,
            research_sentiment: 0.5,
            portfolio_exposure: 0.95, // overweight
        });
        // Portfolio underweight with same signal.
        let out_underweight = engine.evaluate(&FuzzyInputs {
            price_trend: 0.8,
            volume_ratio: 1.5,
            ai_consensus: 0.8,
            research_sentiment: 0.5,
            portfolio_exposure: 0.05, // underweight
        });
        // Underweight should be at least as bullish or more bullish.
        assert!(
            out_underweight.signal >= out_overweight.signal - 0.1,
            "underweight exposure should not be less bullish than overweight; \
             underweight={:.4} overweight={:.4}",
            out_underweight.signal,
            out_overweight.signal
        );
    }

    #[test]
    fn fuzzy_term_activations_sum_reasonable() {
        let engine = FuzzyEngine::new();
        let out = engine.evaluate(&bullish_inputs());
        let sum = out.term_activations.strong_sell
            + out.term_activations.sell
            + out.term_activations.hold
            + out.term_activations.buy
            + out.term_activations.strong_buy;
        assert!(sum > 0.0, "at least one term should be activated");
        assert!(sum <= 5.0, "sum of activations should be bounded");
    }

    #[test]
    fn fuzzy_label_matches_signal() {
        let engine = FuzzyEngine::new();
        let out = engine.evaluate(&bullish_inputs());
        if out.signal >= 0.65 {
            assert_eq!(out.label, "strong_buy");
        } else if out.signal >= 0.2 {
            assert_eq!(out.label, "buy");
        } else if out.signal <= -0.65 {
            assert_eq!(out.label, "strong_sell");
        } else if out.signal <= -0.2 {
            assert_eq!(out.label, "sell");
        } else {
            assert_eq!(out.label, "hold");
        }
    }

    #[test]
    fn fuzzy_volume_high_amplifies_directional_signal() {
        let engine = FuzzyEngine::new();
        let high_vol = engine.evaluate(&FuzzyInputs {
            price_trend: 0.7,
            volume_ratio: 1.8,
            ai_consensus: 0.7,
            research_sentiment: 0.3,
            portfolio_exposure: 0.2,
        });
        let low_vol = engine.evaluate(&FuzzyInputs {
            price_trend: 0.7,
            volume_ratio: 0.2,
            ai_consensus: 0.7,
            research_sentiment: 0.3,
            portfolio_exposure: 0.2,
        });
        // High volume with bullish price/AI should be at least as bullish as low volume.
        assert!(
            high_vol.signal >= low_vol.signal - 0.15,
            "high volume should not inhibit bullish signal; high={:.4} low={:.4}",
            high_vol.signal,
            low_vol.signal
        );
    }

    // -----------------------------------------------------------------------
    // Advisor consensus aggregation tests
    // -----------------------------------------------------------------------

    #[test]
    fn consensus_all_strong_buy_produces_high_positive_signal() {
        let c = make_strong_bullish_consensus();
        assert!(
            c.signal > 0.4,
            "all buy advices should produce positive signal: {:.4}",
            c.signal
        );
        assert_eq!(c.responders, 3);
        assert_eq!(c.failures, 0);
    }

    #[test]
    fn consensus_all_strong_sell_produces_high_negative_signal() {
        let c = make_strong_bearish_consensus();
        assert!(
            c.signal < -0.4,
            "all sell advices should produce negative signal: {:.4}",
            c.signal
        );
    }

    #[test]
    fn consensus_all_hold_produces_near_zero_signal() {
        let c = make_neutral_consensus();
        assert!(
            c.signal.abs() < 0.1,
            "all hold advices should produce ~0 signal: {:.4}",
            c.signal
        );
    }

    #[test]
    fn consensus_all_failures_returns_uncertain() {
        let advices = vec![make_failed_advice(1.0), make_failed_advice(1.0)];
        let c = consensus_from_advices(advices, 0);
        assert_eq!(c.signal, 0.0);
        assert_eq!(c.confidence, 0.0);
        assert_eq!(c.action, "hold");
    }

    #[test]
    fn consensus_mixed_advices_signal_between_extremes() {
        let advices = vec![make_advice("buy", 0.8, 1.0), make_advice("sell", 0.8, 1.0)];
        let c = consensus_from_advices(advices, 0);
        // Equal buy/sell with equal weights → signal near 0.
        assert!(
            c.signal.abs() < 0.2,
            "balanced buy/sell should produce near-zero signal: {:.4}",
            c.signal
        );
    }

    #[test]
    fn consensus_higher_weight_provider_dominates() {
        let advices = vec![
            make_advice("strong_buy", 0.9, 10.0), // dominant weight
            make_advice("strong_sell", 0.9, 1.0),
            make_advice("strong_sell", 0.9, 1.0),
        ];
        let c = consensus_from_advices(advices, 0);
        assert!(
            c.signal > 0.0,
            "high-weight buy provider should dominate: signal={:.4}",
            c.signal
        );
    }

    #[test]
    fn consensus_failures_are_counted() {
        let advices = vec![
            make_advice("buy", 0.8, 1.0),
            make_failed_advice(1.0),
            make_failed_advice(1.0),
        ];
        let c = consensus_from_advices(advices, 1); // 1 extra failure from timeout
        assert_eq!(c.failures, 1, "failures parameter should be passed through");
        assert_eq!(c.responders, 1);
    }

    #[test]
    fn consensus_confidence_is_clamped() {
        let advices = vec![make_advice("buy", 1.0, 100.0)];
        let c = consensus_from_advices(advices, 0);
        assert!(c.confidence <= 1.0, "confidence must not exceed 1.0");
        assert!(c.confidence >= 0.0, "confidence must not be negative");
    }

    #[test]
    fn consensus_single_provider_preserves_signal() {
        let advices = vec![make_advice("strong_buy", 0.9, 1.0)];
        let c = consensus_from_advices(advices, 0);
        assert!(
            c.signal > 0.5,
            "single strong_buy should produce strong positive signal"
        );
    }

    /// The round's checks with an uncalibrated risk gate.
    fn degraded_live_execution_reason(
        consensus: &AiConsensus,
        config: &TradingConfig,
    ) -> Option<String> {
        let risk = GateVerdict::bootstrap(super::super::consensus_average_risk(consensus));
        super::super::degraded_live_execution_reason(consensus, config, &risk)
    }

    #[test]
    fn degraded_execution_guard_blocks_when_no_advisors_respond() {
        let config = default_config();
        let consensus = AiConsensus {
            action: "hold".to_string(),
            confidence: 0.0,
            signal: 0.0,
            vote_distribution: json!({}),
            advices: Vec::new(),
            responders: 0,
            failures: 2,
        };
        let reason = degraded_live_execution_reason(&consensus, &config);
        assert!(
            reason.is_some(),
            "guard should block execution when no advisor responds"
        );
    }

    #[test]
    fn degraded_execution_guard_blocks_high_risk_consensus() {
        let config = default_config();
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.8,
            signal: 0.5,
            vote_distribution: json!({
                "average_risk": 0.85,
                "coverage": 1.0,
                "agreement": 1.0
            }),
            advices: vec![make_advice("buy", 0.8, 1.0)],
            responders: 1,
            failures: 0,
        };
        let reason = degraded_live_execution_reason(&consensus, &config);
        assert!(
            reason
                .as_deref()
                .is_some_and(|value| value.contains("risk")),
            "guard should block high-risk consensus, reason={reason:?}"
        );
    }

    #[test]
    fn degraded_execution_guard_allows_stable_low_risk_consensus() {
        let config = default_config();
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.8,
            signal: 0.5,
            vote_distribution: json!({
                "average_risk": 0.2,
                "coverage": 1.0,
                "agreement": 1.0
            }),
            advices: vec![make_advice("buy", 0.8, 1.0)],
            responders: 1,
            failures: 0,
        };
        let reason = degraded_live_execution_reason(&consensus, &config);
        assert!(reason.is_none(), "stable consensus should not be blocked");
    }

    #[test]
    fn degraded_execution_guard_allows_strong_single_responder_during_failures() {
        let config = default_config();
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.7,
            signal: 0.6,
            vote_distribution: json!({
                "average_risk": 0.2,
                "coverage": 0.2,
                "agreement": 0.8
            }),
            advices: vec![make_advice("buy", 0.7, 1.0)],
            responders: 1,
            failures: 4,
        };
        let reason = degraded_live_execution_reason(&consensus, &config);
        assert!(
            reason.is_none(),
            "strong single-responder consensus should be allowed during provider degradation"
        );
    }

    // -----------------------------------------------------------------------
    // DecisionEngine tests
    // -----------------------------------------------------------------------

    fn make_default_state() -> crate::trading::state::TradingState {
        crate::trading::state::TradingState::new(100, 100)
    }

    #[test]
    fn decision_strong_bullish_signals_produce_buy() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let state = make_default_state();
        let config = default_config();
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert!(
            matches!(decision.action, TradeAction::Buy | TradeAction::StrongBuy),
            "strong bullish signals should produce a buy decision, got {:?}",
            decision.action
        );
    }

    #[test]
    fn persisted_policy_replay_exposes_position_and_confidence_blockers() {
        use crate::trading::fuzzy::FuzzyDecision;
        let config = TradingConfig {
            max_open_positions: 40,
            fuzzy_confidence_threshold: 0.65,
            micro_trade_min_usd: 1.0,
            micro_trade_max_usd: 25.0,
            ..default_config()
        };
        let mut state = make_default_state();
        state.current_portfolio = Some(OctobotPortfolio {
            currencies: (0..11)
                .map(|idx| {
                    (
                        format!("ASSET{idx}"),
                        CurrencyBalance {
                            total: 1.0,
                            value_usd: Some(20.0),
                            ..CurrencyBalance::default()
                        },
                    )
                })
                .collect(),
            ..OctobotPortfolio::default()
        });
        state.config_overrides = Some(TradingConfigOverride {
            max_open_positions: Some(4),
            fuzzy_confidence_threshold: Some(0.77),
            micro_trade_max_usd: Some(28.5),
            ..Default::default()
        });
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyDecision {
            signal: 0.9,
            confidence: 0.99,
            label: "buy".into(),
            term_activations: Default::default(),
        };
        let mut consensus = make_strong_bullish_consensus();
        consensus.confidence = 0.99;
        let market = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let blocked = engine.decide(&fuzzy, &consensus, Some(&market), &state, &config);
        assert_eq!(blocked.action, TradeAction::Hold);
        assert!(blocked.rationale.to_lowercase().contains("position"));
        let diagnostics = DecisionEngine::policy_status(&state, &config);
        assert_eq!(diagnostics["declared"]["max_open_positions"], 40);
        assert_eq!(diagnostics["effective"]["max_open_positions"], 4);
        assert_eq!(diagnostics["buy_capacity_exhausted"], true);

        // This is an isolated counterfactual, not a change to production limits.
        state.config_overrides.as_mut().unwrap().max_open_positions = None;
        let allowed = engine.decide(&fuzzy, &consensus, Some(&market), &state, &config);
        assert!(matches!(
            allowed.action,
            TradeAction::Buy | TradeAction::StrongBuy
        ));
        let moderate = FuzzyDecision {
            confidence: 0.72,
            ..fuzzy
        };
        consensus.confidence = 0.72;
        let blocked = engine.decide(&moderate, &consensus, Some(&market), &state, &config);
        assert_eq!(blocked.action, TradeAction::Hold);
        assert!(blocked.rationale.contains("adaptive threshold"));
        state
            .config_overrides
            .as_mut()
            .unwrap()
            .fuzzy_confidence_threshold = None;
        let allowed = engine.decide(&moderate, &consensus, Some(&market), &state, &config);
        assert!(matches!(
            allowed.action,
            TradeAction::Buy | TradeAction::StrongBuy
        ));
    }

    #[test]
    fn decision_strong_bearish_signals_produce_sell() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bearish_inputs());
        let consensus = make_strong_bearish_consensus();
        let state = make_default_state();
        let config = default_config();
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, -5.0, 2_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert!(
            matches!(decision.action, TradeAction::Sell | TradeAction::StrongSell),
            "strong bearish signals should produce a sell decision, got {:?}",
            decision.action
        );
    }

    #[test]
    fn decision_neutral_signals_produce_hold() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&FuzzyInputs::default());
        let consensus = make_neutral_consensus();
        let state = make_default_state();
        let config = default_config();
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 0.0, 1_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "neutral signals should hold, blended_signal={:.4}",
            decision.blended_signal
        );
    }

    #[test]
    fn decision_confidence_gate_blocks_low_confidence_trades() {
        let engine = DecisionEngine::new(0.5);
        // Construct very low confidence inputs.
        use crate::trading::fuzzy::FuzzyDecision;
        let fuzzy = FuzzyDecision {
            signal: 0.8,     // strong directional signal
            confidence: 0.1, // but very low confidence
            label: "buy".to_string(),
            term_activations: Default::default(),
        };
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.1,
            signal: 0.8,
            vote_distribution: json!({}),
            advices: vec![],
            responders: 1,
            failures: 0,
        };
        let state = make_default_state();
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.65, // threshold >> 0.1
            ..TradingConfig::default()
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 1_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "low confidence should be blocked by confidence gate"
        );
        assert!(
            decision.rationale.contains("Confidence"),
            "rationale should mention confidence gate"
        );
        assert_eq!(
            decision.exchange, "binance",
            "hold decisions should retain decision market exchange context"
        );
        assert_eq!(
            decision.symbol, "BTC/USDT",
            "hold decisions should retain decision market symbol context"
        );
    }

    #[test]
    fn decision_confidence_gate_tightens_when_advisors_are_degraded_but_responding() {
        let engine = DecisionEngine::new(0.5);
        use crate::trading::fuzzy::FuzzyDecision;
        let fuzzy = FuzzyDecision {
            signal: 0.8,
            confidence: 0.55,
            label: "buy".to_string(),
            term_activations: Default::default(),
        };
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.55,
            signal: 0.8,
            vote_distribution: json!({
                "agreement": 1.0,
                "average_risk": 0.2
            }),
            advices: vec![],
            responders: 1,
            failures: 4,
        };
        let state = make_default_state();
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.65,
            ..TradingConfig::default()
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 1_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(decision.action, TradeAction::Hold);
        assert!(decision.rationale.contains("adaptive threshold"));
    }

    #[test]
    fn decision_confidence_gate_does_not_relax_when_no_advisor_responded() {
        let engine = DecisionEngine::new(0.5);
        use crate::trading::fuzzy::FuzzyDecision;
        let fuzzy = FuzzyDecision {
            signal: 0.8,
            confidence: 0.55,
            label: "buy".to_string(),
            term_activations: Default::default(),
        };
        let consensus = AiConsensus {
            action: "hold".to_string(),
            confidence: 0.0,
            signal: 0.0,
            vote_distribution: json!({}),
            advices: vec![],
            responders: 0,
            failures: 4,
        };
        let state = make_default_state();
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.65,
            ..TradingConfig::default()
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 1_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(decision.action, TradeAction::Hold);
        assert!(
            decision.rationale.contains("adaptive threshold"),
            "hold rationale should show adaptive gate context"
        );
    }

    #[test]
    fn decision_position_gate_blocks_new_buys_when_full() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let mut state = make_default_state();
        // Fill to max open positions.
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            max_open_positions: 2,
            ..TradingConfig::default()
        };
        state.current_portfolio = Some(OctobotPortfolio {
            currencies: [
                (
                    "BTC".to_string(),
                    CurrencyBalance {
                        total: 0.1,
                        value_usd: Some(5_000.0),
                        ..CurrencyBalance::default()
                    },
                ),
                (
                    "ETH".to_string(),
                    CurrencyBalance {
                        total: 1.0,
                        value_usd: Some(3_000.0),
                        ..CurrencyBalance::default()
                    },
                ),
            ]
            .into_iter()
            .collect(),
            ..OctobotPortfolio::default()
        });
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "position gate should block buy when at max open positions"
        );
        assert!(
            decision.rationale.to_lowercase().contains("position")
                || decision.rationale.contains("Confidence"),
            "rationale should mention position gate or confidence gate"
        );
        assert_eq!(decision.exchange, "binance");
        assert_eq!(decision.symbol, "BTC/USDT");
    }

    #[test]
    fn decision_cooldown_gate_blocks_trade_within_interval() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let mut state = make_default_state();
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            min_trade_interval_seconds: 300,
            ..TradingConfig::default()
        };
        // Set last trade to "just now".
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        state.last_trade_at = Some(now - 10.0); // 10 seconds ago, cooldown is 300s
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let decision = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "cooldown gate should block trade within cooldown interval"
        );
        assert!(
            decision.rationale.to_lowercase().contains("cooldown")
                || decision.rationale.contains("Confidence"),
            "rationale should mention cooldown"
        );
        assert_eq!(decision.exchange, "binance");
        assert_eq!(decision.symbol, "BTC/USDT");
    }

    #[test]
    fn decision_operator_override_bypasses_pipeline() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&FuzzyInputs::default()); // neutral
        let consensus = make_neutral_consensus();
        let mut state = make_default_state();
        let config = default_config();
        // Inject a buy override.
        state.pending_override = Some(TradeOverride {
            action: TradeAction::Buy,
            exchange: Some("kraken".to_string()),
            symbol: Some("ETH/USDT".to_string()),
            amount_usd: Some(15.0),
            reason: Some("manual signal".to_string()),
            issued_at: 0.0,
            issued_by: "pbisaacs".to_string(),
        });
        let decision = engine.decide(&fuzzy, &consensus, None, &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Buy,
            "override action should take effect"
        );
        assert_eq!(decision.exchange, "kraken");
        assert_eq!(decision.symbol, "ETH/USDT");
        assert_eq!(decision.amount_usd, 15.0);
        assert!(
            decision.override_applied,
            "override_applied flag must be set"
        );
        assert!(
            decision.rationale.contains("pbisaacs"),
            "rationale should identify who issued the override"
        );
    }

    #[test]
    fn decision_override_amount_clamped_to_config_bounds() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&FuzzyInputs::default());
        let consensus = make_neutral_consensus();
        let mut state = make_default_state();
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            micro_trade_min_usd: 2.0,
            micro_trade_max_usd: 20.0,
            ..TradingConfig::default()
        };
        state.pending_override = Some(TradeOverride {
            action: TradeAction::Sell,
            exchange: Some("binance".to_string()),
            symbol: Some("BTC/USDT".to_string()),
            amount_usd: Some(999.0), // way above max
            reason: None,
            issued_at: 0.0,
            issued_by: "pbisaacs".to_string(),
        });
        let decision = engine.decide(&fuzzy, &consensus, None, &state, &config);
        assert!(
            decision.amount_usd <= 20.0,
            "override amount should be clamped to micro_trade_max_usd"
        );
        assert!(
            decision.amount_usd >= 2.0,
            "override amount should be at least micro_trade_min_usd"
        );
    }

    #[test]
    fn decision_trade_sizing_scales_with_signal_and_confidence() {
        let engine = DecisionEngine::new(0.4);
        let config = default_config(); // min=1.0, max=25.0
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);

        // High signal + high confidence → large trade.
        let high = engine.decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&snap),
            &make_default_state(),
            &config,
        );

        // Lower signal (but still buys) → smaller trade.
        let low_signal_consensus = consensus_from_advices(vec![make_advice("buy", 0.7, 1.0)], 0);
        let moderate_inputs = FuzzyInputs {
            price_trend: 0.3,
            volume_ratio: 1.0,
            ai_consensus: 0.3,
            research_sentiment: 0.1,
            portfolio_exposure: 0.3,
        };
        let low = engine.decide(
            &FuzzyEngine::new().evaluate(&moderate_inputs),
            &low_signal_consensus,
            Some(&snap),
            &make_default_state(),
            &config,
        );

        if matches!(high.action, TradeAction::Buy | TradeAction::StrongBuy)
            && matches!(low.action, TradeAction::Buy | TradeAction::StrongBuy)
        {
            assert!(
                high.amount_usd >= low.amount_usd,
                "stronger signal should produce larger or equal trade size; \
                 high={:.2} low={:.2}",
                high.amount_usd,
                low.amount_usd
            );
        }
        // In any case, trade size must stay within configured bounds.
        if high.amount_usd > 0.0 {
            assert!(high.amount_usd >= config.micro_trade_min_usd);
            assert!(high.amount_usd <= config.micro_trade_max_usd);
        }
    }

    #[test]
    fn decision_no_market_snapshot_produces_hold() {
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let state = make_default_state();
        let config = default_config();
        let decision = engine.decide(&fuzzy, &consensus, None, &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "missing market snapshot should produce hold"
        );
        assert!(
            decision.exchange.is_empty() && decision.symbol.is_empty(),
            "when no decision market exists, hold context should remain empty"
        );
    }

    #[test]
    fn decision_blended_signal_correct_weights() {
        // With fuzzy_weight=0.4: blended = fuzzy*0.4 + ai*0.6
        let engine = DecisionEngine::new(0.4);
        let config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.0, // disable gate
            min_trade_interval_seconds: 0,
            ..TradingConfig::default()
        };
        use crate::trading::fuzzy::{FuzzyDecision, FuzzyTermActivations};
        let fuzzy = FuzzyDecision {
            signal: 1.0,
            confidence: 1.0,
            label: "strong_buy".to_string(),
            term_activations: FuzzyTermActivations::default(),
        };
        let consensus = AiConsensus {
            action: "strong_sell".to_string(),
            confidence: 1.0,
            signal: -1.0,
            vote_distribution: json!({}),
            advices: vec![],
            responders: 1,
            failures: 0,
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 0.0, 1_000_000.0);
        let decision = engine.decide(
            &fuzzy,
            &consensus,
            Some(&snap),
            &make_default_state(),
            &config,
        );
        // Expected: 1.0 * 0.4 + (-1.0) * 0.6 = -0.2 → sell threshold
        let expected = 1.0 * 0.4 + -0.6;
        assert!(
            (decision.blended_signal - expected).abs() < 0.01,
            "blended_signal should be {expected:.3} got {:.3}",
            decision.blended_signal
        );
    }

    #[test]
    fn decision_roi_feedback_penalizes_underperforming_buy_direction() {
        use crate::trading::fuzzy::{FuzzyDecision, FuzzyTermActivations};

        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyDecision {
            signal: 0.25,
            confidence: 0.8,
            label: "buy".to_string(),
            term_activations: FuzzyTermActivations::default(),
        };
        let consensus = AiConsensus {
            action: "buy".to_string(),
            confidence: 0.8,
            signal: 0.25,
            vote_distribution: json!({}),
            advices: Vec::new(),
            responders: 1,
            failures: 0,
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50_000.0, 2.0, 1_000_000.0);
        let mut state = make_default_state();
        record_resolved_markouts(
            &mut state,
            "BTC/USDT",
            TradeAction::Buy,
            &[-500.0, -545.0, -500.0],
        );

        let disabled_config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.0,
            decision_roi_feedback_enabled: false,
            decision_roi_feedback_min_samples: 2,
            decision_roi_feedback_lookback_trades: 20,
            decision_roi_feedback_max_signal_adjustment: 0.25,
            estimated_fee_bps: 0.0,
            estimated_slippage_bps: 0.0,
            minimum_net_edge_bps: 0.0,
            ..TradingConfig::default()
        };
        let enabled_config = TradingConfig {
            decision_roi_feedback_enabled: true,
            ..disabled_config.clone()
        };

        let without_feedback =
            engine.decide(&fuzzy, &consensus, Some(&snap), &state, &disabled_config);
        let with_feedback = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &enabled_config);

        assert!(
            matches!(
                without_feedback.action,
                TradeAction::Buy | TradeAction::StrongBuy
            ),
            "baseline signal should still produce buy without ROI feedback"
        );
        assert_eq!(
            with_feedback.action,
            TradeAction::Hold,
            "negative historical buy ROI should dampen a marginal buy into hold"
        );
        assert!(with_feedback.roi_feedback_applied);
        assert!(with_feedback.roi_feedback_signal_adjustment < 0.0);
    }

    #[test]
    fn decision_roi_feedback_boosts_profitable_buy_direction() {
        use crate::trading::fuzzy::{FuzzyDecision, FuzzyTermActivations};

        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyDecision {
            signal: 0.15,
            confidence: 0.75,
            label: "hold".to_string(),
            term_activations: FuzzyTermActivations::default(),
        };
        let consensus = AiConsensus {
            action: "hold".to_string(),
            confidence: 0.75,
            signal: 0.15,
            vote_distribution: json!({}),
            advices: Vec::new(),
            responders: 1,
            failures: 0,
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50_000.0, 1.0, 1_000_000.0);
        let mut state = make_default_state();
        record_resolved_markouts(
            &mut state,
            "BTC/USDT",
            TradeAction::Buy,
            &[1_000.0, 1_200.0, 950.0],
        );

        let disabled_config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.0,
            decision_roi_feedback_enabled: false,
            decision_roi_feedback_min_samples: 2,
            decision_roi_feedback_lookback_trades: 20,
            decision_roi_feedback_max_signal_adjustment: 0.25,
            estimated_fee_bps: 0.0,
            estimated_slippage_bps: 0.0,
            minimum_net_edge_bps: 0.0,
            ..TradingConfig::default()
        };
        let enabled_config = TradingConfig {
            decision_roi_feedback_enabled: true,
            ..disabled_config.clone()
        };

        let without_feedback =
            engine.decide(&fuzzy, &consensus, Some(&snap), &state, &disabled_config);
        let with_feedback = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &enabled_config);

        assert_eq!(
            without_feedback.action,
            TradeAction::Hold,
            "baseline marginal signal should hold without ROI feedback"
        );
        assert!(
            matches!(
                with_feedback.action,
                TradeAction::Buy | TradeAction::StrongBuy
            ),
            "positive historical buy ROI should boost marginal signal into buy"
        );
        assert!(with_feedback.roi_feedback_applied);
        assert!(with_feedback.roi_feedback_signal_adjustment > 0.0);
    }

    #[test]
    fn decision_roi_feedback_penalizes_underperforming_sell_direction() {
        use crate::trading::fuzzy::{FuzzyDecision, FuzzyTermActivations};

        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyDecision {
            signal: -0.25,
            confidence: 0.8,
            label: "sell".to_string(),
            term_activations: FuzzyTermActivations::default(),
        };
        let consensus = AiConsensus {
            action: "sell".to_string(),
            confidence: 0.8,
            signal: -0.25,
            vote_distribution: json!({}),
            advices: Vec::new(),
            responders: 1,
            failures: 0,
        };
        let snap = make_snapshot("binance", "BTC/USDT", 50_000.0, -2.0, 1_000_000.0);
        let mut state = make_default_state();
        record_resolved_markouts(
            &mut state,
            "BTC/USDT",
            TradeAction::Sell,
            &[-600.0, -725.0, -750.0],
        );

        let disabled_config = TradingConfig {
            enabled: true,
            octobot_base_url: "http://x".to_string(),
            fuzzy_confidence_threshold: 0.0,
            decision_roi_feedback_enabled: false,
            decision_roi_feedback_min_samples: 2,
            decision_roi_feedback_lookback_trades: 20,
            decision_roi_feedback_max_signal_adjustment: 0.25,
            estimated_fee_bps: 0.0,
            estimated_slippage_bps: 0.0,
            minimum_net_edge_bps: 0.0,
            ..TradingConfig::default()
        };
        let enabled_config = TradingConfig {
            decision_roi_feedback_enabled: true,
            ..disabled_config.clone()
        };

        let without_feedback =
            engine.decide(&fuzzy, &consensus, Some(&snap), &state, &disabled_config);
        let with_feedback = engine.decide(&fuzzy, &consensus, Some(&snap), &state, &enabled_config);

        assert!(
            matches!(
                without_feedback.action,
                TradeAction::Sell | TradeAction::StrongSell
            ),
            "baseline signal should still produce sell without ROI feedback"
        );
        assert_eq!(
            with_feedback.action,
            TradeAction::Hold,
            "negative historical sell ROI should dampen a marginal sell into hold"
        );
        assert!(with_feedback.roi_feedback_applied);
        assert!(with_feedback.roi_feedback_signal_adjustment > 0.0);
    }

    #[test]
    fn decision_config_override_affects_threshold() {
        // If runtime config override raises the threshold above the signal,
        // the decision should be hold even though the base config would allow a trade.
        let engine = DecisionEngine::new(0.4);
        let fuzzy_out = FuzzyEngine::new().evaluate(&FuzzyInputs {
            price_trend: 0.5,
            volume_ratio: 1.2,
            ai_consensus: 0.5,
            research_sentiment: 0.2,
            portfolio_exposure: 0.2,
        });
        let consensus = consensus_from_advices(vec![make_advice("buy", 0.7, 1.0)], 0);
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 3.0, 1_500_000.0);
        let mut state = make_default_state();
        // Set runtime override to require very high confidence.
        state.config_overrides = Some(TradingConfigOverride {
            fuzzy_confidence_threshold: Some(0.99),
            ..TradingConfigOverride::default()
        });
        let config = default_config();
        let decision = engine.decide(&fuzzy_out, &consensus, Some(&snap), &state, &config);
        assert_eq!(
            decision.action,
            TradeAction::Hold,
            "runtime config override should raise threshold and block trade"
        );
    }

    // -----------------------------------------------------------------------
    // End-to-end pipeline integration tests
    // -----------------------------------------------------------------------

    #[test]
    fn pipeline_full_bullish_scenario_produces_buy_decision() {
        let fuzzy_engine = FuzzyEngine::new();
        let decision_engine = DecisionEngine::new(0.4);

        let inputs = FuzzyInputs {
            price_trend: 0.75,
            volume_ratio: 1.7,
            ai_consensus: 0.85,
            research_sentiment: 0.6,
            portfolio_exposure: 0.15,
        };
        let fuzzy = fuzzy_engine.evaluate(&inputs);
        let consensus = make_strong_bullish_consensus();
        let snap = make_snapshot("binance", "BTC/USDT", 65000.0, 4.5, 3_000_000.0);
        let state = make_default_state();
        let config = default_config();
        let decision = decision_engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);

        // The pipeline should recommend buying.
        assert!(
            matches!(decision.action, TradeAction::Buy | TradeAction::StrongBuy),
            "full bullish scenario should produce buy/strong_buy, got {:?} \
             (fuzzy.signal={:.4}, ai.signal={:.4}, blended={:.4}, confidence={:.4})",
            decision.action,
            fuzzy.signal,
            consensus.signal,
            decision.blended_signal,
            decision.confidence
        );
        assert!(decision.amount_usd >= config.micro_trade_min_usd);
        assert!(decision.amount_usd <= config.micro_trade_max_usd);
        assert!(!decision.exchange.is_empty());
        assert!(!decision.symbol.is_empty());
    }

    #[test]
    fn pipeline_full_bearish_scenario_produces_sell_decision() {
        let fuzzy_engine = FuzzyEngine::new();
        let decision_engine = DecisionEngine::new(0.4);

        let inputs = FuzzyInputs {
            price_trend: -0.75,
            volume_ratio: 1.7,
            ai_consensus: -0.85,
            research_sentiment: -0.6,
            portfolio_exposure: 0.85,
        };
        let fuzzy = fuzzy_engine.evaluate(&inputs);
        let consensus = make_strong_bearish_consensus();
        let snap = make_snapshot("binance", "BTC/USDT", 65000.0, -4.5, 3_000_000.0);
        let state = make_default_state();
        let config = default_config();
        let decision = decision_engine.decide(&fuzzy, &consensus, Some(&snap), &state, &config);

        assert!(
            matches!(decision.action, TradeAction::Sell | TradeAction::StrongSell),
            "full bearish scenario should produce sell/strong_sell, got {:?} \
             (fuzzy.signal={:.4}, ai.signal={:.4}, blended={:.4})",
            decision.action,
            fuzzy.signal,
            consensus.signal,
            decision.blended_signal
        );
    }

    #[test]
    fn pipeline_conflicting_fuzzy_ai_signals_produce_moderate_decision() {
        let fuzzy_engine = FuzzyEngine::new();
        let decision_engine = DecisionEngine::new(0.5); // equal weights
        // Fuzzy says sell (bearish price/sentiment), AI says buy.
        let bearish_for_fuzzy = FuzzyInputs {
            price_trend: -0.6,
            volume_ratio: 0.3,
            ai_consensus: 0.8, // AI is bullish
            research_sentiment: -0.4,
            portfolio_exposure: 0.8,
        };
        let fuzzy = fuzzy_engine.evaluate(&bearish_for_fuzzy);
        let bullish_ai = make_strong_bullish_consensus();
        let snap = make_snapshot("binance", "ETH/USDT", 3000.0, -2.0, 1_000_000.0);
        let config = default_config();
        let decision = decision_engine.decide(
            &fuzzy,
            &bullish_ai,
            Some(&snap),
            &make_default_state(),
            &config,
        );
        // With conflicting signals the blended signal should be moderate; it may hold.
        assert!(
            decision.blended_signal.abs() <= 0.8,
            "conflicting signals should produce moderate blended signal: {:.4}",
            decision.blended_signal
        );
    }

    #[test]
    fn pipeline_rationale_is_non_empty() {
        let fuzzy_engine = FuzzyEngine::new();
        let decision_engine = DecisionEngine::new(0.4);
        let fuzzy = fuzzy_engine.evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let decision = decision_engine.decide(
            &fuzzy,
            &consensus,
            Some(&snap),
            &make_default_state(),
            &default_config(),
        );
        assert!(
            !decision.rationale.is_empty(),
            "rationale must always be non-empty"
        );
    }

    #[test]
    fn pipeline_all_signals_recorded_in_decision() {
        let fuzzy_engine = FuzzyEngine::new();
        let decision_engine = DecisionEngine::new(0.4);
        let fuzzy = fuzzy_engine.evaluate(&bullish_inputs());
        let consensus = make_strong_bullish_consensus();
        let snap = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        let decision = decision_engine.decide(
            &fuzzy,
            &consensus,
            Some(&snap),
            &make_default_state(),
            &default_config(),
        );
        // Verify signal components are propagated into decision for auditability.
        assert!(
            (decision.fuzzy_signal - fuzzy.signal).abs() < 0.001,
            "fuzzy_signal must be recorded: expected {:.4} got {:.4}",
            fuzzy.signal,
            decision.fuzzy_signal
        );
        assert!(
            (decision.ai_signal - consensus.signal).abs() < 0.001,
            "ai_signal must be recorded: expected {:.4} got {:.4}",
            consensus.signal,
            decision.ai_signal
        );
        assert!((decision.fuzzy_confidence - fuzzy.confidence).abs() < 0.001);
        assert!((decision.ai_confidence - consensus.confidence).abs() < 0.001);
    }

    // -----------------------------------------------------------------------
    // Market candidate selection tests
    // -----------------------------------------------------------------------

    #[test]
    fn market_score_prefers_high_momentum_and_volume() {
        // Replicate the market_score logic used in mod.rs
        fn market_score(snap: &MarketSnapshot) -> f64 {
            let change_abs = snap.price_change_pct_24h.unwrap_or(0.0).abs();
            let vol = snap.volume_24h.unwrap_or(0.0);
            change_abs * (vol + 1.0).ln()
        }

        let high_momentum = make_snapshot("binance", "BTC/USDT", 50000.0, 8.0, 5_000_000.0);
        let low_momentum = make_snapshot("binance", "ETH/USDT", 3000.0, 0.5, 500_000.0);
        assert!(
            market_score(&high_momentum) > market_score(&low_momentum),
            "high momentum/volume market should score higher"
        );
    }

    #[test]
    fn market_score_handles_missing_fields() {
        fn market_score(snap: &MarketSnapshot) -> f64 {
            let change_abs = snap.price_change_pct_24h.unwrap_or(0.0).abs();
            let vol = snap.volume_24h.unwrap_or(0.0);
            change_abs * (vol + 1.0).ln()
        }
        let no_data = MarketSnapshot {
            exchange: "x".to_string(),
            symbol: "A/B".to_string(),
            price: 1.0,
            price_change_pct_1h: None,
            price_change_pct_24h: None,
            volume_24h: None,
            volume_change_pct: None,
            high_24h: None,
            low_24h: None,
            fetched_at: 0.0,
            microstructure: Default::default(),
        };
        let score = market_score(&no_data);
        assert!(
            score >= 0.0,
            "score with missing data should be non-negative: {score}"
        );
    }

    #[test]
    fn market_evidence_uses_history_when_live_momentum_is_missing() {
        let snapshot = MarketSnapshot {
            exchange: "binance".to_string(),
            symbol: "BNB/USDT".to_string(),
            price: 650.0,
            price_change_pct_1h: None,
            price_change_pct_24h: None,
            volume_24h: Some(5_000_000.0),
            ..MarketSnapshot::default()
        };
        let no_history = crate::trading::market_evidence_score(&snapshot, None, 0.0);
        let history = MarketHistoricalFeatures {
            momentum_short_pct: Some(12.0),
            momentum_mid_pct: Some(9.0),
            momentum_long_pct: Some(6.0),
            ..MarketHistoricalFeatures::default()
        };
        let with_history = crate::trading::market_evidence_score(&snapshot, Some(&history), 0.0);

        assert_eq!(
            no_history, 0.0,
            "no evidence should remain zero, not fake a signal"
        );
        assert!(
            with_history > 0.0,
            "historical momentum must keep a valid market from becoming an artificial zero"
        );
    }

    #[test]
    fn decision_market_selection_prefers_strongest_historical_evidence_without_target() {
        let snapshots = vec![
            make_snapshot("binance", "ADA/USDT", 0.42, 8.0, 20_000_000.0),
            make_snapshot("binance", "BNB/USDT", 650.0, 0.0, 5_000_000.0),
            make_snapshot("binance", "BTC/USDT", 68_000.0, 1.0, 4_000_000.0),
        ];
        let fallback = crate::trading::select_best_market_candidate(&snapshots)
            .expect("legacy fallback market candidate");
        assert_eq!(fallback.symbol, "ADA/USDT");

        let mut hold_one = make_advice("hold", 0.55, 1.0);
        hold_one.target_symbol = None;
        let consensus = consensus_from_advices(vec![hold_one], 0);
        let history = HashMap::from([(
            market_feature_key("binance", "BNB/USDT"),
            MarketHistoricalFeatures {
                momentum_short_pct: Some(30.0),
                momentum_mid_pct: Some(30.0),
                momentum_long_pct: Some(30.0),
                ..MarketHistoricalFeatures::default()
            },
        )]);
        let portfolio = make_portfolio(1_000.0);
        let regime = crate::trading::compute_market_regime_contagion(&snapshots);
        assert!(
            crate::trading::market_evidence_score(
                &snapshots[1],
                history.get(&market_feature_key("binance", "BNB/USDT")),
                0.0,
            ) > crate::trading::market_evidence_score(&snapshots[0], None, 0.0),
            "BNB evidence should exceed ADA evidence"
        );
        let selection = crate::trading::choose_decision_market_candidate_with_regime_and_history(
            &snapshots,
            &consensus,
            Some(&fallback),
            &portfolio,
            12.0,
            &regime,
            &history,
        );

        assert_eq!(
            selection
                .snapshot
                .as_ref()
                .map(|snapshot| snapshot.symbol.as_str()),
            Some("BNB/USDT"),
            "neutral AI output must not let an ADA-style fallback hide stronger historical evidence"
        );
        assert!(!selection.used_target_signal);
    }

    /// The prompt lists markets as `venue/BASE/QUOTE`, and advisors answer in
    /// that form too.
    #[test]
    fn a_target_with_its_venue_finds_that_market() {
        let snapshots = ["binance", "bitget"].map(|venue| {
            let mut snapshot = make_snapshot(venue, "AAA/USDT", 1.0, 1.0, 1_000_000.0);
            snapshot.fetched_at = crate::trading::now_ts();
            snapshot
        });
        let market = |target: &str| {
            crate::trading::resolve_target_snapshot_hint(&snapshots, target)
                .map(|snapshot| format!("{}/{}", snapshot.exchange, snapshot.symbol))
        };
        assert_eq!(
            market("bitget/AAA/USDT").as_deref(),
            Some("bitget/AAA/USDT")
        );
        // Another venue still means this coin.
        assert_eq!(
            market("kraken/AAA/USDT").as_deref(),
            Some("binance/AAA/USDT")
        );
        assert!(market("AAA").is_some_and(|found| found.ends_with("/AAA/USDT")));
        assert_eq!(market("binance/BBB/USDT"), None);
    }

    #[test]
    fn decision_market_selection_locks_high_confidence_target_symbol() {
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3000.0, 12.0, 9_000_000.0),
            make_snapshot("binance", "BNB/USDT", 650.0, 3.0, 3_000_000.0),
        ];
        let fallback = crate::trading::select_best_market_candidate(&snapshots)
            .expect("fallback market candidate");
        assert_eq!(
            fallback.symbol, "ETH/USDT",
            "pre-consensus fallback should prefer ETH for this setup"
        );

        let mut primary = make_advice("strong_sell", 0.90, 1.0);
        primary.target_symbol = Some("BNB".to_string());
        let mut secondary = make_advice("sell", 0.86, 0.9);
        secondary.target_symbol = Some("BNB/USDT".to_string());
        let consensus = consensus_from_advices(vec![primary, secondary], 0);
        let portfolio = make_portfolio_with_balances(
            &[
                ("BNB", 5.0, 5.0, Some(3_000.0)),
                ("ETH", 0.3, 0.3, Some(900.0)),
            ],
            Some(3_900.0),
        );

        let selection = crate::trading::choose_decision_market_candidate(
            &snapshots,
            &consensus,
            Some(&fallback),
            &portfolio,
            12.0,
        );
        let selected = selection.snapshot.expect("selected decision market");
        assert_eq!(selected.symbol, "BNB/USDT");
        assert!(selection.used_target_signal);
        assert!(selection.high_confidence_target);
        assert!(selection.override_reason.is_none());
    }

    #[test]
    fn quant_primary_market_selection_keeps_the_measured_exact_target() {
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3_000.0, 12.0, 9_000_000.0),
            make_snapshot("kraken", "BTC/USDT", 68_000.0, 2.0, 4_000_000.0),
        ];
        let signal = crate::trading::quant::QuantSignal {
            parameter_id: "balanced-v1".to_string(),
            exchange: "kraken".to_string(),
            symbol: "BTC/USDT".to_string(),
            signal: 0.55,
            actionable: true,
            ..crate::trading::quant::QuantSignal::default()
        };

        let selection = crate::trading::select_quant_primary_market(
            &snapshots,
            &signal,
            &OctobotPortfolio::default(),
            12.0,
        );

        let selected = selection.snapshot.expect("quant primary target");
        assert_eq!(selected.exchange, "kraken");
        assert_eq!(selected.symbol, "BTC/USDT");
        assert!(selection.override_reason.is_none());
        assert!(selection.used_target_signal);
    }

    #[test]
    fn quant_primary_sell_target_preserves_inventory_floor() {
        let snapshots = vec![make_snapshot(
            "binance",
            "ETH/USDT",
            3_000.0,
            -8.0,
            9_000_000.0,
        )];
        let signal = crate::trading::quant::QuantSignal {
            parameter_id: "risk-controlled-v1".to_string(),
            exchange: "binance".to_string(),
            symbol: "ETH/USDT".to_string(),
            signal: -0.60,
            actionable: true,
            ..crate::trading::quant::QuantSignal::default()
        };
        let dust = make_portfolio_with_balances(&[("ETH", 0.001, 0.001, Some(3.0))], Some(3.0));

        let selection =
            crate::trading::select_quant_primary_market(&snapshots, &signal, &dust, 12.0);

        assert!(selection.snapshot.is_some());
        assert!(selection.override_reason.is_some());
    }

    #[test]
    fn decision_market_selection_requires_reason_when_high_confidence_target_missing() {
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3000.0, 12.0, 9_000_000.0),
            make_snapshot("binance", "BTC/USDT", 68000.0, 4.0, 7_000_000.0),
        ];
        let fallback = crate::trading::select_best_market_candidate(&snapshots)
            .expect("fallback market candidate");

        let mut advice = make_advice("strong_sell", 0.92, 1.0);
        advice.target_symbol = Some("BNB/USDT".to_string());
        let consensus = consensus_from_advices(vec![advice], 0);
        let portfolio = make_portfolio_with_balances(
            &[
                ("ETH", 2.0, 2.0, Some(6_000.0)),
                ("BTC", 0.1, 0.1, Some(6_800.0)),
            ],
            Some(12_800.0),
        );

        let selection = crate::trading::choose_decision_market_candidate(
            &snapshots,
            &consensus,
            Some(&fallback),
            &portfolio,
            12.0,
        );
        assert!(
            selection.override_reason.is_some(),
            "missing high-confidence target should produce explicit override reason"
        );
        assert!(selection.high_confidence_target);
        assert!(!selection.used_target_signal);
        assert!(
            selection
                .override_reason
                .as_deref()
                .unwrap_or_default()
                .contains("BNB/USDT")
        );
    }

    // -----------------------------------------------------------------------
    // The evaluation loop trades only a coin that an advisor named.
    // -----------------------------------------------------------------------

    fn advisor_says(
        action: &str,
        confidence: f64,
        risk: f64,
        weight: f64,
        target: Option<&str>,
    ) -> AiAdvice {
        AiAdvice {
            risk_score: risk,
            target_symbol: target.map(str::to_string),
            ..make_advice(action, confidence, weight)
        }
    }

    /// Three advisors, the last with a small weight, all saying the same.
    fn all_say(action: &str, target: Option<&str>) -> Vec<AiAdvice> {
        [0.30, 0.20, 0.05]
            .map(|weight| advisor_says(action, 0.75, 0.65, weight, target))
            .to_vec()
    }

    /// One advisor of the three is sure of a buy, the others hold.
    fn one_strong_buy(target: &str) -> Vec<AiAdvice> {
        vec![
            advisor_says("hold", 0.72, 0.65, 0.30, None),
            advisor_says("strong_buy", 0.85, 0.30, 0.20, Some(target)),
            advisor_says("hold", 0.72, 0.65, 0.05, None),
        ]
    }

    /// Two coins on two venues that move in one direction; `first` moves most,
    /// so the loop ranks it first.
    fn market_led_by(first: &str, second: &str, direction: f64) -> Vec<MarketSnapshot> {
        let row = |exchange: &str, coin: &str, change: f64| MarketSnapshot {
            volume_change_pct: Some(100.0),
            fetched_at: super::super::now_ts(),
            ..make_snapshot(exchange, &format!("{coin}/USDT"), 10.0, change, 5_000_000.0)
        };
        vec![
            row("bitget", second, 6.0 * direction),
            row("binance", first, 20.0 * direction),
        ]
    }

    /// The loop's own steps from the advisors' answers to its decision: the
    /// decision without the rule, the decision with it, and the logged reason.
    fn loop_decision(
        markets: &[MarketSnapshot],
        advices: Vec<AiAdvice>,
        portfolio: &OctobotPortfolio,
        quant_primary: bool,
    ) -> (TradeDecision, TradeDecision, Option<String>) {
        let config = TradingConfig {
            fuzzy_confidence_threshold: 0.75,
            ..default_config()
        };
        let consensus = crate::trading::advisor::aggregate_consensus(advices, 0);
        let regime = crate::trading::compute_market_regime_contagion(markets);
        let target = crate::trading::choose_decision_market_candidate_with_regime(
            markets, &consensus, None, portfolio, 12.0, &regime,
        )
        .snapshot
        .expect("a target market");
        let fuzzy = FuzzyEngine::new().evaluate(&crate::trading::compute_fuzzy_inputs(
            Some(&target),
            None,
            &consensus,
            &crate::trading::refiner::ResearchContext::empty("test"),
            portfolio,
            Some(&regime),
            &config,
        ));
        let engine = DecisionEngine::new(0.4);
        let state = crate::trading::state::TradingState::new(10, 10);
        let unguarded = engine.decide(&fuzzy, &consensus, Some(&target), &state, &config);
        let (decision, stopped) = crate::trading::decide_for_target(
            &engine,
            &fuzzy,
            &consensus,
            Some(&target),
            &state,
            &config,
            quant_primary,
        );
        (unguarded, decision, stopped)
    }

    fn funded() -> OctobotPortfolio {
        make_portfolio_with_balances(&[("USDT", 1_000.0, 1_000.0, Some(1_000.0))], Some(1_000.0))
    }

    /// Without the rule the loop trades `coin`; with it, it holds and says why.
    fn assert_stopped(markets: &[MarketSnapshot], advices: Vec<AiAdvice>, coin: &str, buy: bool) {
        let portfolio = if buy {
            funded()
        } else {
            make_portfolio_with_balances(
                &[
                    ("AAA", 50.0, 50.0, Some(500.0)),
                    ("BBB", 50.0, 50.0, Some(500.0)),
                ],
                Some(1_000.0),
            )
        };
        let (unguarded, decision, stopped) = loop_decision(markets, advices, &portfolio, false);
        let wanted = if buy {
            [TradeAction::Buy, TradeAction::StrongBuy]
        } else {
            [TradeAction::Sell, TradeAction::StrongSell]
        };
        assert!(
            wanted.contains(&unguarded.action) && unguarded.symbol == format!("{coin}/USDT"),
            "the case must reach an order for {coin}: {unguarded:?}"
        );
        assert_eq!(decision.action, TradeAction::Hold, "{decision:?}");
        assert_eq!(decision.amount_usd, 0.0);
        let reason = stopped.expect("the reason is logged");
        assert!(reason.contains(&format!("{coin}/USDT")), "{reason}");
        assert_eq!(decision.rationale, reason);
    }

    /// The rule changes nothing: an order for `coin` goes on.
    fn assert_unchanged(markets: &[MarketSnapshot], advices: Vec<AiAdvice>, coin: &str) {
        let (unguarded, decision, stopped) = loop_decision(markets, advices, &funded(), false);
        assert!(
            matches!(decision.action, TradeAction::Buy | TradeAction::StrongBuy),
            "{decision:?}"
        );
        assert_eq!(decision.symbol, format!("{coin}/USDT"));
        assert_eq!(decision.action, unguarded.action);
        assert_eq!(decision.amount_usd, unguarded.amount_usd);
        assert_eq!(decision.rationale, unguarded.rationale);
        assert_eq!(stopped, None);
    }

    #[test]
    fn a_buy_for_another_coin_than_all_advisors_named_is_held() {
        let markets = market_led_by("BBB", "AAA", 1.0);
        assert_stopped(&markets, all_say("buy", Some("AAA/USDT")), "BBB", true);
        // A buy without a coin is no reason to buy the best-ranked one.
        assert_stopped(&markets, all_say("buy", None), "BBB", true);
    }

    #[test]
    fn a_buy_for_another_coin_than_one_sure_advisor_named_is_held() {
        let markets = market_led_by("BBB", "AAA", 1.0);
        assert_stopped(&markets, one_strong_buy("AAA/USDT"), "BBB", true);
    }

    #[test]
    fn a_buy_for_the_coin_an_advisor_named_is_unchanged() {
        let markets = market_led_by("AAA", "BBB", 1.0);
        assert_unchanged(&markets, all_say("buy", Some("AAA/USDT")), "AAA");
        assert_unchanged(&markets, one_strong_buy("AAA/USDT"), "AAA");
    }

    /// The prompt lists markets as `venue/BASE/QUOTE`, and advisors repeat it.
    /// AAA is ranked first on binance: naming it on bitget names the coin.
    #[test]
    fn a_target_with_its_venue_names_the_coin_on_every_venue() {
        for target in ["binance/AAA/USDT", "bitget/aaa/USDC", "AAA", "AAAUSDT"] {
            assert_unchanged(
                &market_led_by("AAA", "BBB", 1.0),
                one_strong_buy(target),
                "AAA",
            );
            assert_stopped(
                &market_led_by("BBB", "AAA", 1.0),
                one_strong_buy(target),
                "BBB",
                true,
            );
        }
    }

    /// These forms are not read as the coin, and end in a hold even for the
    /// coin they mean. Allow one only together with a test of its own.
    #[test]
    fn an_unknown_target_form_names_no_coin() {
        for target in ["AAA/USDT:USDT", "binance/AAA"] {
            assert_stopped(
                &market_led_by("AAA", "BBB", 1.0),
                one_strong_buy(target),
                "AAA",
                true,
            );
        }
    }

    /// Two advisors name different coins: only the coin about to be traded
    /// counts, and only a recommendation in the same direction.
    #[test]
    fn advice_for_different_coins_is_checked_for_the_traded_one() {
        let mut split = all_say("buy", Some("AAA/USDT"));
        split[1].target_symbol = Some("CCC/USDT".to_string());
        assert_stopped(
            &market_led_by("BBB", "AAA", 1.0),
            split.clone(),
            "BBB",
            true,
        );
        assert_unchanged(&market_led_by("AAA", "BBB", 1.0), split, "AAA");

        let mut against = one_strong_buy("AAA/USDT");
        against[2] = advisor_says("sell", 0.40, 0.65, 0.05, Some("BBB/USDT"));
        assert_stopped(&market_led_by("BBB", "AAA", 1.0), against, "BBB", true);
    }

    #[test]
    fn a_sell_for_a_coin_nobody_named_is_held() {
        // Both coins are held; the advisors name a third one.
        let markets = market_led_by("BBB", "AAA", -1.0);
        assert_stopped(&markets, all_say("sell", Some("CCC/USDT")), "BBB", false);
        assert_stopped(&markets, all_say("sell", Some("AAA/USDT")), "BBB", false);
    }

    /// The exemption follows the flag the loop took its consensus by, not the
    /// saved quant mode, which can change during a cycle.
    #[test]
    fn only_a_leading_quant_strategy_is_exempt() {
        let markets = market_led_by("BBB", "AAA", 1.0);
        let advices = || one_strong_buy("AAA/USDT");
        let (_, led_by_quant, stopped) = loop_decision(&markets, advices(), &funded(), true);
        assert_ne!(led_by_quant.action, TradeAction::Hold);
        assert_eq!(stopped, None);
        assert_stopped(&markets, advices(), "BBB", true);

        let consensus = crate::trading::advisor::aggregate_consensus(advices(), 0);
        let mut state = crate::trading::state::TradingState::new(10, 10);
        state.quant_migration.mode = crate::trading::quant::QuantMode::Primary;
        let config = default_config();
        let engine = DecisionEngine::new(0.4);
        let fuzzy = FuzzyEngine::new().evaluate(&bullish_inputs());
        let unguarded = engine.decide(&fuzzy, &consensus, Some(&markets[1]), &state, &config);
        assert_ne!(unguarded.action, TradeAction::Hold, "{unguarded:?}");
        let (decision, stopped) = crate::trading::decide_for_target(
            &engine,
            &fuzzy,
            &consensus,
            Some(&markets[1]),
            &state,
            &config,
            false,
        );
        assert_eq!(decision.action, TradeAction::Hold);
        assert!(stopped.is_some());
    }

    #[test]
    fn an_operator_override_needs_no_advisor() {
        let mut state = crate::trading::state::TradingState::new(10, 10);
        state.pending_override = Some(buy_override(super::super::now_ts()));
        let consensus = crate::trading::advisor::aggregate_consensus(all_say("hold", None), 0);
        let markets = market_led_by("BBB", "AAA", 1.0);
        let (decision, stopped) = crate::trading::decide_for_target(
            &DecisionEngine::new(0.4),
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &consensus,
            Some(&markets[1]),
            &state,
            &default_config(),
            false,
        );
        assert!(decision.override_applied);
        assert_eq!(decision.action, TradeAction::Buy);
        assert_eq!(decision.symbol, "BTC/USDT");
        assert_eq!(stopped, None);
    }

    #[test]
    fn decision_market_selection_excludes_dust_assets_for_sell() {
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3000.0, 12.0, 9_000_000.0),
            make_snapshot("binance", "BNB/USDT", 650.0, 3.0, 3_000_000.0),
        ];
        let fallback = crate::trading::select_best_market_candidate(&snapshots)
            .expect("fallback market candidate");
        assert_eq!(fallback.symbol, "ETH/USDT");

        let mut advice = make_advice("sell", 0.95, 0.15);
        advice.target_symbol = Some("BNB/USDT".to_string());
        let consensus = consensus_from_advices(vec![advice], 0);
        let portfolio = make_portfolio_with_balances(
            &[
                ("BNB", 0.0002, 0.0002, Some(0.16)),
                ("ETH", 0.6, 0.6, Some(1_800.0)),
            ],
            Some(1_800.16),
        );

        let selection = crate::trading::choose_decision_market_candidate(
            &snapshots,
            &consensus,
            Some(&fallback),
            &portfolio,
            12.0,
        );
        let selected = selection.snapshot.expect("sell-eligible fallback market");
        assert_eq!(selected.symbol, "ETH/USDT");
        assert!(!selection.used_target_signal);
        assert_eq!(selection.target_support, 0.0);
        assert!(
            !selection.note.contains("BNB/USDT"),
            "dust target should not appear in sell ranking note"
        );
    }

    #[test]
    fn decision_market_selection_returns_none_when_only_dust_is_sellable() {
        let snapshots = vec![make_snapshot(
            "binance",
            "ETH/USDT",
            1800.0,
            -5.0,
            7_000_000.0,
        )];
        let mut advice = make_advice("sell", 0.9, 1.0);
        advice.target_symbol = None;
        let consensus = consensus_from_advices(vec![advice], 0);
        let portfolio =
            make_portfolio_with_balances(&[("ETH", 0.00009, 0.00009, Some(0.16))], Some(0.16));

        let selection = crate::trading::choose_decision_market_candidate(
            &snapshots, &consensus, None, &portfolio, 12.0,
        );
        assert!(
            selection.snapshot.is_none(),
            "sell path should produce no decision market when only dust is available"
        );
        assert!(selection.note.contains("no sell-eligible symbols"));
        assert!(!selection.used_target_signal);
    }

    #[test]
    fn market_regime_contagion_selects_dynamic_non_btc_leaders() {
        let snapshots = vec![
            make_snapshot("binance", "BTC/USDT", 68_000.0, -0.3, 1_000_000.0),
            make_snapshot("binance", "ETH/USDT", 3_400.0, -6.0, 9_000_000.0),
            make_snapshot("binance", "BNB/USDT", 620.0, -7.5, 8_000_000.0),
            make_snapshot("binance", "SOL/USDT", 170.0, -10.0, 12_000_000.0),
            make_snapshot("binance", "ADA/USDT", 0.42, -5.0, 6_000_000.0),
            make_snapshot("binance", "XRP/USDT", 0.61, -4.0, 5_000_000.0),
            make_snapshot("binance", "DOGE/USDT", 0.17, -3.0, 4_000_000.0),
            make_snapshot("binance", "AVAX/USDT", 42.0, -8.0, 7_000_000.0),
            make_snapshot("binance", "LINK/USDT", 16.0, -2.0, 3_000_000.0),
        ];

        let regime = crate::trading::compute_market_regime_contagion(&snapshots);
        assert_eq!(
            regime.leaders.len(),
            3,
            "leader count should adapt from universe size"
        );
        assert!(
            !regime
                .leaders
                .iter()
                .any(|leader| leader.symbol == "BTC/USDT"),
            "weak BTC signal should not be hard-pinned as a contagion leader"
        );
        assert!(
            regime.signal < -0.2,
            "regime signal should capture broad bearish pressure, got {:.3}",
            regime.signal
        );
        assert!(
            regime.confidence > 0.4,
            "regime confidence should reflect aligned breadth, got {:.3}",
            regime.confidence
        );
    }

    #[test]
    fn decision_market_selection_dynamic_sell_target_prioritizes_sell_pressure_and_inventory() {
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3_500.0, 12.0, 16_000_000.0),
            make_snapshot("binance", "BNB/USDT", 600.0, -6.5, 4_000_000.0),
            make_snapshot("binance", "BTC/USDT", 68_000.0, 2.0, 20_000_000.0),
        ];
        let fallback = crate::trading::select_best_market_candidate(&snapshots)
            .expect("fallback market candidate");
        assert_eq!(fallback.symbol, "ETH/USDT");

        let mut sell_one = make_advice("sell", 0.82, 1.0);
        sell_one.target_symbol = None;
        let mut sell_two = make_advice("sell", 0.79, 0.9);
        sell_two.target_symbol = None;
        let consensus = consensus_from_advices(vec![sell_one, sell_two], 0);
        let portfolio = make_portfolio_with_balances(
            &[
                ("BNB", 4.0, 4.0, Some(2_400.0)),
                ("ETH", 0.03, 0.03, Some(105.0)),
            ],
            Some(2_505.0),
        );

        let selection = crate::trading::choose_decision_market_candidate(
            &snapshots,
            &consensus,
            Some(&fallback),
            &portfolio,
            20.0,
        );
        let selected = selection.snapshot.expect("selected decision market");
        assert_eq!(
            selected.symbol, "BNB/USDT",
            "sell fallback should prioritize held asset with bearish pressure"
        );
    }

    #[test]
    fn fuzzy_inputs_apply_bearish_contagion_pressure() {
        let snapshot = make_snapshot("binance", "SOL/USDT", 170.0, 5.0, 8_000_000.0);
        let consensus = make_neutral_consensus();
        let research = crate::trading::refiner::ResearchContext::empty("sol test");
        let portfolio = make_portfolio(1_000.0);
        let config = default_config();

        let baseline = crate::trading::compute_fuzzy_inputs(
            Some(&snapshot),
            None,
            &consensus,
            &research,
            &portfolio,
            None,
            &config,
        );
        let bearish_regime = crate::trading::MarketRegimeContagion {
            signal: -1.0,
            confidence: 1.0,
            leaders: Vec::new(),
        };
        let blended = crate::trading::compute_fuzzy_inputs(
            Some(&snapshot),
            None,
            &consensus,
            &research,
            &portfolio,
            Some(&bearish_regime),
            &config,
        );

        assert!(
            (baseline.price_trend - 1.0).abs() < 0.001,
            "baseline should remain fully bullish from local 24h trend"
        );
        assert!(
            (blended.price_trend - 0.30).abs() < 0.01,
            "contagion blend should dampen trend to ~0.30, got {:.3}",
            blended.price_trend
        );
        assert!(
            blended.price_trend < baseline.price_trend,
            "bearish contagion should reduce optimistic local trend"
        );
    }

    #[test]
    fn discovery_candidates_exclude_held_assets_and_dedupe_symbol_bases() {
        let portfolio = make_portfolio(1_000.0); // includes BTC + USDT
        let snapshots = vec![
            make_snapshot("binance", "BTC/USDT", 70_000.0, 8.0, 5_000_000.0),
            make_snapshot("binance", "SOL/USDT", 150.0, 9.0, 8_000_000.0),
            make_snapshot("binance", "SOL/BUSD", 150.1, 8.5, 7_900_000.0),
            make_snapshot("binance", "ETH/USDT", 3_500.0, 4.0, 6_000_000.0),
            make_snapshot("binance", "XRP/BTC", 0.00001, 6.0, 2_500_000.0),
        ];
        let selected = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            10,
            12.0,
            &HashMap::new(),
            &AssetExclusions::default(),
        );

        assert!(
            !selected.iter().any(|snap| snap.symbol == "BTC/USDT"),
            "already-held assets should be excluded from discovery candidates"
        );
        assert!(
            selected
                .iter()
                .filter(|snap| snap.symbol.starts_with("SOL/"))
                .count()
                == 1,
            "only one candidate per base asset should be kept"
        );
        assert!(
            !selected.iter().any(|snap| snap.symbol == "XRP/BTC"),
            "non-stable quote candidates should be excluded from discovery"
        );
    }

    #[test]
    fn pruning_candidates_focus_on_held_non_stable_assets() {
        let mut currencies = std::collections::HashMap::new();
        currencies.insert(
            "ETH".to_string(),
            CurrencyBalance {
                free: 1.0,
                locked: 0.0,
                total: 1.0,
                value_usd: Some(3500.0),
            },
        );
        currencies.insert(
            "BNB".to_string(),
            CurrencyBalance {
                free: 3.0,
                locked: 0.0,
                total: 3.0,
                value_usd: Some(1800.0),
            },
        );
        currencies.insert(
            "USDT".to_string(),
            CurrencyBalance {
                free: 500.0,
                locked: 0.0,
                total: 500.0,
                value_usd: Some(500.0),
            },
        );
        let portfolio = OctobotPortfolio {
            currencies,
            total_value_usd: Some(5800.0),
            exchange_currencies: std::collections::HashMap::new(),
            ..OctobotPortfolio::default()
        };
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3500.0, -7.0, 9_000_000.0),
            make_snapshot("binance", "ETH/BTC", 0.05, -7.5, 8_000_000.0),
            make_snapshot("binance", "BNB/USDT", 600.0, -4.5, 3_000_000.0),
            make_snapshot("binance", "DOGE/USDT", 0.2, -10.0, 12_000_000.0),
        ];
        let selected = crate::trading::select_portfolio_pruning_candidates(
            &snapshots,
            &portfolio,
            20.0,
            10,
            true,
            &Default::default(),
        );
        let selected_symbols = selected
            .iter()
            .map(|snap| snap.symbol.as_str())
            .collect::<Vec<_>>();

        assert!(
            selected_symbols.contains(&"ETH/USDT"),
            "held ETH should be represented by a stable-quote symbol"
        );
        assert!(
            selected_symbols.contains(&"BNB/USDT"),
            "held BNB should be represented in pruning candidates"
        );
        assert!(
            !selected_symbols.contains(&"DOGE/USDT"),
            "non-held assets should not be included in pruning candidates"
        );
        assert!(
            !selected_symbols.contains(&"ETH/BTC"),
            "non-stable quote pairs should not be selected for pruning"
        );
    }

    #[test]
    fn discovery_candidates_include_sub_floor_holdings_but_only_stable_quotes() {
        let portfolio = make_portfolio_with_balances(
            &[
                ("ETH", 0.001, 0.001, Some(5.0)),
                ("USDT", 100.0, 100.0, Some(100.0)),
            ],
            Some(105.0),
        );
        let snapshots = vec![
            make_snapshot("binance", "ETH/USDT", 3500.0, 8.0, 8_000_000.0),
            make_snapshot("binance", "ETH/BTC", 0.05, 20.0, 20_000_000.0),
            make_snapshot("binance", "SOL/USDT", 150.0, 7.0, 7_000_000.0),
        ];

        let selected = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            20,
            12.0,
            &HashMap::new(),
            &AssetExclusions::default(),
        );
        let symbols = selected
            .iter()
            .map(|snapshot| snapshot.symbol.as_str())
            .collect::<Vec<_>>();

        assert!(
            symbols.contains(&"ETH/USDT"),
            "a held balance below the executable floor must be reviewed for a top-up"
        );
        assert!(
            symbols.contains(&"SOL/USDT"),
            "a non-portfolio stable-quote market must remain discoverable"
        );
        assert!(
            !symbols.contains(&"ETH/BTC"),
            "non-stable quote pairs must not enter discovery"
        );
    }

    #[test]
    fn discovery_uses_market_price_to_classify_unvalued_holdings_and_dust() {
        let portfolio = make_portfolio_with_balances(
            &[
                // OctoBot's JSON portfolio route omits value_usd.  This
                // holding is dust by its live market value and should be
                // reviewed for a possible top-up.
                ("DUST", 0.001, 0.001, None),
                // This holding is valuable despite having no value_usd field;
                // it must not be mistaken for a new discovery candidate.
                ("ETH", 1.0, 1.0, None),
                ("USDT", 100.0, 100.0, Some(100.0)),
            ],
            Some(100.0),
        );
        let snapshots = vec![
            make_snapshot("bitget", "DUST/USDT", 2.0, 8.0, 8_000_000.0),
            make_snapshot("bitget", "ETH/USDT", 3_500.0, 7.0, 7_000_000.0),
            make_snapshot("bitget", "SOL/USDT", 150.0, 6.0, 6_000_000.0),
        ];

        let selected = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            20,
            12.0,
            &HashMap::new(),
            &AssetExclusions::default(),
        );
        let symbols = selected
            .iter()
            .map(|snapshot| snapshot.symbol.as_str())
            .collect::<Vec<_>>();
        assert!(symbols.contains(&"DUST/USDT"));
        assert!(symbols.contains(&"SOL/USDT"));
        assert!(!symbols.contains(&"ETH/USDT"));
    }

    #[test]
    fn pruning_candidates_include_dust_when_enabled_and_respect_opt_out() {
        let portfolio = make_portfolio_with_balances(
            &[
                ("DUST", 0.001, 0.001, Some(0.16)),
                ("ETH", 1.0, 1.0, Some(3500.0)),
                ("USDT", 100.0, 100.0, Some(100.0)),
            ],
            Some(3600.16),
        );
        let snapshots = vec![
            make_snapshot("binance", "DUST/USDT", 160.0, -8.0, 4_000_000.0),
            make_snapshot("binance", "DUST/BTC", 0.000002, -20.0, 20_000_000.0),
            make_snapshot("binance", "ETH/USDT", 3500.0, -3.0, 8_000_000.0),
        ];

        let included = crate::trading::select_portfolio_pruning_candidates(
            &snapshots,
            &portfolio,
            20.0,
            20,
            true,
            &Default::default(),
        );
        assert!(
            included
                .iter()
                .any(|snapshot| snapshot.symbol == "DUST/USDT"),
            "dust holdings must be reviewed when dust inclusion is enabled"
        );
        assert!(
            !included
                .iter()
                .any(|snapshot| snapshot.symbol == "DUST/BTC"),
            "pruning must continue to require a stable quote"
        );

        let excluded = crate::trading::select_portfolio_pruning_candidates(
            &snapshots,
            &portfolio,
            20.0,
            20,
            false,
            &Default::default(),
        );
        assert!(
            !excluded
                .iter()
                .any(|snapshot| snapshot.symbol == "DUST/USDT"),
            "dust holdings must honor the configured opt-out"
        );
    }

    #[test]
    fn composite_symbol_score_tracks_buy_vs_sell_direction() {
        let snapshot = make_snapshot("binance", "SOL/USDT", 150.0, 10.0, 5_500_000.0);
        let mut buy_decision = crate::trading::decision::TradeDecision::hold("");
        buy_decision.action = TradeAction::Buy;
        buy_decision.confidence = 0.8;
        buy_decision.blended_signal = 0.6;

        let mut sell_decision = crate::trading::decision::TradeDecision::hold("");
        sell_decision.action = TradeAction::Sell;
        sell_decision.confidence = 0.8;
        sell_decision.blended_signal = -0.6;

        let buy_score = crate::trading::composite_symbol_score(&snapshot, &buy_decision);
        let sell_score = crate::trading::composite_symbol_score(&snapshot, &sell_decision);

        assert!(
            buy_score > 0.0,
            "buy score should be positive, got {buy_score}"
        );
        assert!(
            sell_score < 0.0,
            "sell score should be negative, got {sell_score}"
        );
    }

    #[test]
    fn actionable_decision_filter_excludes_hold_and_cancel() {
        assert!(crate::trading::decision_is_actionable(&TradeAction::Buy));
        assert!(crate::trading::decision_is_actionable(
            &TradeAction::StrongBuy
        ));
        assert!(crate::trading::decision_is_actionable(&TradeAction::Sell));
        assert!(crate::trading::decision_is_actionable(
            &TradeAction::StrongSell
        ));
        assert!(!crate::trading::decision_is_actionable(&TradeAction::Hold));
        assert!(!crate::trading::decision_is_actionable(
            &TradeAction::Cancel
        ));
    }

    #[test]
    fn actionable_decisions_sort_by_confidence_then_signal_then_composite_score() {
        let mut candidates = vec![
            make_decision_candidate(TradeAction::Buy, "xt", "MEME/USDT", 0.92, 0.44, 6.0, 0.65),
            make_decision_candidate(
                TradeAction::Sell,
                "bitget",
                "DOGE/USDT",
                0.85,
                -0.98,
                6.0,
                -0.92,
            ),
            make_decision_candidate(
                TradeAction::StrongBuy,
                "kucoin",
                "SOL/USDT",
                0.92,
                0.79,
                6.0,
                0.31,
            ),
        ];

        crate::trading::sort_decision_candidates_for_execution(&mut candidates);
        let ranked = candidates
            .iter()
            .map(|candidate| candidate.decision.symbol.as_str())
            .collect::<Vec<_>>();

        assert_eq!(
            ranked,
            vec!["SOL/USDT", "MEME/USDT", "DOGE/USDT"],
            "ranked actionable list should prioritise highest confidence and strongest signal"
        );
    }

    #[test]
    fn research_query_date_uses_real_utc_calendar_date() {
        assert_eq!(crate::trading::utc_date_from_unix_days(0), "1970-01-01");
        assert_eq!(
            crate::trading::utc_date_from_unix_days(20_578),
            "2026-05-05"
        );
    }

    // -----------------------------------------------------------------------
    // TradeAction display tests
    // -----------------------------------------------------------------------

    #[test]
    fn trade_action_display_strings() {
        assert_eq!(TradeAction::Buy.to_string(), "buy");
        assert_eq!(TradeAction::Sell.to_string(), "sell");
        assert_eq!(TradeAction::Hold.to_string(), "hold");
        assert_eq!(TradeAction::StrongBuy.to_string(), "strong_buy");
        assert_eq!(TradeAction::StrongSell.to_string(), "strong_sell");
        assert_eq!(TradeAction::Cancel.to_string(), "cancel");
    }

    #[test]
    fn trade_action_serialisation_roundtrip() {
        let actions = vec![
            TradeAction::Buy,
            TradeAction::Sell,
            TradeAction::Hold,
            TradeAction::StrongBuy,
            TradeAction::StrongSell,
            TradeAction::Cancel,
        ];
        for action in &actions {
            let json = serde_json::to_string(action).unwrap();
            let restored: TradeAction = serde_json::from_str(&json).unwrap();
            assert_eq!(action, &restored, "roundtrip failed for {action}");
        }
    }

    // -----------------------------------------------------------------------
    // OctobotPortfolio tests
    // -----------------------------------------------------------------------

    #[test]
    fn portfolio_stablecoin_filtering() {
        // Replicate is_stablecoin logic from mod.rs
        fn is_stablecoin(sym: &str) -> bool {
            let lower = sym.to_ascii_lowercase();
            lower.contains("usdt")
                || lower.contains("usdc")
                || lower.contains("busd")
                || lower.contains("dai")
                || lower.contains("usd")
                || lower.contains("eur")
        }
        assert!(is_stablecoin("USDT"));
        assert!(is_stablecoin("USDC"));
        assert!(is_stablecoin("DAI"));
        assert!(is_stablecoin("BUSD"));
        assert!(!is_stablecoin("BTC"));
        assert!(!is_stablecoin("ETH"));
        assert!(!is_stablecoin("SOL"));
    }

    #[test]
    fn portfolio_exposure_calculation() {
        // Replicate the exposure formula from compute_fuzzy_inputs in mod.rs.
        let portfolio = make_portfolio(100.0);
        let total = portfolio.total_value_usd.unwrap_or(0.0);
        let fn_is_stable = |sym: &str| {
            let lower = sym.to_ascii_lowercase();
            lower.contains("usdt") || lower.contains("usd")
        };
        let stable: f64 = portfolio
            .currencies
            .iter()
            .filter(|(sym, _)| fn_is_stable(sym))
            .map(|(_, b)| b.value_usd.unwrap_or(0.0))
            .sum();
        let exposure = ((total - stable) / total).clamp(0.0, 1.0);
        // Portfolio has 80% BTC (non-stable) + 20% USDT (stable).
        assert!(
            (exposure - 0.8).abs() < 0.01,
            "portfolio exposure should be ~0.8, got {exposure:.4}"
        );
    }

    // -----------------------------------------------------------------------
    // Fuzzy input normalisation boundary tests
    // -----------------------------------------------------------------------

    #[test]
    fn fuzzy_inputs_at_extreme_boundaries_do_not_panic() {
        let engine = FuzzyEngine::new();
        let extremes = [
            FuzzyInputs {
                price_trend: -1.0,
                volume_ratio: 0.0,
                ai_consensus: -1.0,
                research_sentiment: -1.0,
                portfolio_exposure: 0.0,
            },
            FuzzyInputs {
                price_trend: 1.0,
                volume_ratio: 2.0,
                ai_consensus: 1.0,
                research_sentiment: 1.0,
                portfolio_exposure: 1.0,
            },
            FuzzyInputs {
                price_trend: 0.0,
                volume_ratio: 1.0,
                ai_consensus: 0.0,
                research_sentiment: 0.0,
                portfolio_exposure: 0.5,
            },
        ];
        for inp in &extremes {
            let out = engine.evaluate(inp);
            assert!(out.signal >= -1.0 && out.signal <= 1.0);
            assert!(out.confidence >= 0.0 && out.confidence <= 1.0);
        }
    }

    // =======================================================================
    // Backtesting integration tests (using wiremock to simulate OctoBot)
    // =======================================================================

    use crate::trading::backtest::{ApproachAssessment, BacktestEngine, BacktestSummary};
    use crate::trading::octobot::{BacktestStartRequest, OctobotClient, OrderPlacementError};
    use std::time::Duration;
    use tempfile::tempdir;
    use wiremock::matchers::{body_string_contains, method, path, path_regex, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn octobot_client_login_probes_ping_without_legacy_account_login() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/ping"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Running since 2026-05-05."))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/accounts/login"))
            .respond_with(ResponseTemplate::new(500).set_body_string("legacy endpoint used"))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), Some("shared-auth-password"), 10.0);
        let result = client.login().await;
        assert!(result.is_ok(), "login should probe /api/ping: {result:?}");
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_open_orders_parses_current_octobot_shape() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orders": [{
                    "id": "order-1",
                    "exchange": "binance",
                    "symbol": "BTC/USDT",
                    "type": "BUY LIMIT",
                    "amount": 0.01,
                    "price": 65000.0,
                    "status": "Real",
                    "time": 1_777_777_777.0
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let orders = client.get_open_orders().await.unwrap();
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].id, "order-1");
        assert_eq!(orders[0].side, "buy");
        assert_eq!(orders[0].order_type, "BUY LIMIT");
        assert_eq!(orders[0].timestamp, Some(1_777_777_777.0));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_place_buy_order_uses_create_order_endpoint() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "created-order-123",
                "symbol": "BTC/USDT",
                "side": "buy",
                "amount": 5.0,
                "price": 65000.0,
                "status": "submitted"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "subject": "trading",
                "action": "create_order"
            })))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client
            .place_buy_order("binance", "BTC/USDT", 5.0)
            .await
            .expect("place buy order");
        assert_eq!(result.order_id, "created-order-123");
        assert_eq!(result.symbol, "BTC/USDT");
        assert_eq!(result.side, "buy");
        assert_eq!(result.amount, 5.0);
        assert_eq!(result.price, Some(65000.0));
        server.verify().await;
    }

    #[tokio::test]
    async fn isolated_execution_replay_enforces_qualification_then_submits_once() {
        use crate::trading::backtest::{ApproachAssessment, BacktestSummary};
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        // Everything, including qualification evidence and the order ledger,
        // belongs to this loopback fixture and temporary directory. This test
        // cannot qualify the deployed model or contact a real venue.
        let config = TradingConfig {
            octobot_base_url: server.uri(),
            live_execution_enabled: true,
            backtesting_enabled: true,
            data_path: storage.path().join("state.json").display().to_string(),
            ..default_config()
        };
        assert!(config.octobot_base_url.starts_with("http://127.0.0.1:"));
        let state = SharedTradingState::new(100, 100);
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "USDT":{"free":1000,"total":1000,"value_usd":1000,
                    "exchanges":{"binance":{"free":1000,"total":1000,"value_usd":1000}}},
                "total_value_usd":1000
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"exchange_name":"binance","exchange_id":"binance-id"})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET")).and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{"name":"binance","exchange_id":"binance-id","enabled":true,"symbols":["BTC/USDT"]}])))
            .mount(&server).await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"last":50000,"timestamp":super::super::now_ts()})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET")).and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance</a>"#))
            .mount(&server).await;
        for route in ["/api/orders", "/api/trades"] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
                .mount(&server)
                .await;
        }
        Mock::given(method("POST")).and(path("/api/orders"))
            .and(query_param("action","create_order"))
            .and(body_string_contains("BTC/USDT")).and(body_string_contains("binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id":"fixture-order-only","symbol":"BTC/USDT","side":"buy","price":50000,"status":"submitted"})))
            .expect(1).mount(&server).await;
        let mut market = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        market.fetched_at = super::super::now_ts();
        let decision = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &make_default_state(),
            &config,
        );
        assert!(matches!(
            decision.action,
            TradeAction::Buy | TradeAction::StrongBuy
        ));
        super::super::execute_if_warranted(&client, &decision, &state, &config, None).await;
        assert_eq!(
            state.0.lock().await.paper_qualification.validated_intents,
            1
        );
        assert!(
            !server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .any(|request| request.method.as_str() == "POST"
                    && request.url.path() == "/api/orders")
        );

        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, &config);
        let policy = super::super::paper_qualification_policy(&config);
        {
            let mut current = state.0.lock().await;
            for index in 0..config.paper_qualification_min_validated_intents {
                current.paper_qualification.observe_intent(
                    SOURCE_SIGNAL,
                    &revision,
                    &format!("fixture:{index}"),
                    (index + 1) * (config.paper_qualification_min_evaluations + 1),
                    super::super::now_ts(),
                    policy,
                );
            }
            assert!(current.paper_qualification.is_qualified(
                &revision,
                super::super::now_ts(),
                policy
            ));
        }
        // Even a fully qualified local paper fixture cannot bypass profitability.
        super::super::execute_if_warranted(&client, &decision, &state, &config, None).await;
        assert_eq!(state.0.lock().await.trade_count, 0);
        assert!(
            !server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .any(|request| request.method.as_str() == "POST"
                    && request.url.path() == "/api/orders")
        );
        {
            let mut current = state.0.lock().await;
            current.last_backtest = Some(BacktestSummary {
                assessment: ApproachAssessment::Viable,
                profitability_pct: Some(config.backtest_profitability_threshold + 1.0),
                total_trades: 20,
                ..BacktestSummary::incomplete("isolated fixture, never production evidence")
            });
        }
        super::super::execute_if_warranted(&client, &decision, &state, &config, None).await;
        assert_eq!(state.0.lock().await.trade_count, 1);
        assert!(storage.path().join("state.json").exists());
        // Durable deduplication survives a process restart and suppresses replay.
        let restarted = SharedTradingState::new(100, 100);
        restarted.restore(&PathBuf::from(&config.data_path)).await;
        assert!(
            restarted.0.lock().await.paper_qualification.is_qualified(
                &revision,
                super::super::now_ts(),
                policy
            ),
            "restart must preserve qualification before testing deduplication"
        );
        // The order after a restart waits for the holdings. That is tested
        // elsewhere; here the intent guard has to stop it alone.
        restarted.0.lock().await.order_hold = Default::default();
        super::super::execute_if_warranted(&client, &decision, &restarted, &config, None).await;
        assert_eq!(restarted.0.lock().await.trade_count, 1);
        assert!(
            restarted
                .0
                .lock()
                .await
                .activity_log
                .iter()
                .any(|entry| entry.message.contains("Duplicate order intent skipped")),
            "replay must reach the durable intent guard rather than stop at an unrelated gate"
        );
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // Operator overrides are attempted once and then cleared (GAIL-G03).
    // -----------------------------------------------------------------------

    fn buy_override(issued_at: f64) -> TradeOverride {
        TradeOverride {
            action: TradeAction::Buy,
            exchange: Some("binance".to_string()),
            symbol: Some("BTC/USDT".to_string()),
            amount_usd: Some(10.0),
            reason: Some("operator test".to_string()),
            issued_at,
            issued_by: "operator".to_string(),
        }
    }

    /// Queue `operator_override` and return the decision `decide()` makes
    /// from it, as the evaluation cycle does.
    async fn override_decision(
        state: &SharedTradingState,
        operator_override: &TradeOverride,
        config: &TradingConfig,
    ) -> TradeDecision {
        let mut current = state.0.lock().await;
        current.pending_override = Some(operator_override.clone());
        let mut market = make_snapshot("binance", "BTC/USDT", 50_000.0, 5.0, 2_000_000.0);
        market.fetched_at = super::super::now_ts();
        let decision = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &current,
            config,
        );
        assert!(decision.override_applied);
        assert_eq!(decision.action, operator_override.action);
        decision
    }

    /// After an attempt the override is gone from memory and from disk, the
    /// outcome is logged, and the next decision uses the normal pipeline.
    async fn assert_override_cleared(state: &SharedTradingState, config: &TradingConfig) {
        let current = state.0.lock().await;
        assert!(
            current.pending_override.is_none(),
            "an attempted override must be cleared whatever the outcome"
        );
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.category == "override" && entry.message.contains("cleared")),
            "the outcome must be logged"
        );
        let mut market = make_snapshot("binance", "BTC/USDT", 50_000.0, 5.0, 2_000_000.0);
        market.fetched_at = super::super::now_ts();
        let next = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &current,
            config,
        );
        assert!(
            !next.override_applied,
            "later cycles must use the decision pipeline again"
        );
        drop(current);
        let persisted: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&config.data_path).unwrap()).unwrap();
        assert!(
            persisted["pending_override"].is_null(),
            "the cleared override must be persisted"
        );
    }

    /// OctoBot routes used by a buy, with `order` answering order creation.
    async fn mount_buy_fixture(
        server: &MockServer,
        order: ResponseTemplate,
        expected_orders: impl Into<wiremock::Times>,
    ) {
        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "USDT":{"free":1000,"total":1000,"value_usd":1000,
                    "exchanges":{"binance":{"free":1000,"total":1000,"value_usd":1000}}},
                "total_value_usd":1000
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"exchange_name":"binance","exchange_id":"binance-id"})),
            )
            .mount(server)
            .await;
        Mock::given(method("GET")).and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{"name":"binance","exchange_id":"binance-id","enabled":true,"symbols":["BTC/USDT"]}])))
            .mount(server).await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"last":50000,"timestamp":super::super::now_ts()})),
            )
            .mount(server)
            .await;
        Mock::given(method("GET")).and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance</a>"#))
            .mount(server).await;
        for route in ["/api/orders", "/api/trades"] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
                .mount(server)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(order)
            .expect(expected_orders)
            .mount(server)
            .await;
    }

    /// Make the local fixture state eligible for live execution: paper
    /// qualified for this build and a viable backtest. Never production data.
    pub(in crate::trading) async fn qualify_fixture_for_live(
        state: &SharedTradingState,
        config: &TradingConfig,
    ) {
        let revision =
            super::super::paper_decision_fingerprint(crate::build_info::revision(), None, config);
        let policy = super::super::paper_qualification_policy(config);
        let mut current = state.0.lock().await;
        for index in 0..config.paper_qualification_min_validated_intents {
            current.paper_qualification.observe_intent(
                SOURCE_SIGNAL,
                &revision,
                &format!("fixture:{index}"),
                (index + 1) * (config.paper_qualification_min_evaluations + 1),
                super::super::now_ts(),
                policy,
            );
        }
        current.last_backtest = Some(BacktestSummary {
            assessment: ApproachAssessment::Viable,
            profitability_pct: Some(config.backtest_profitability_threshold + 1.0),
            total_trades: 20,
            ..BacktestSummary::incomplete("isolated fixture, never production evidence")
        });
    }

    fn override_test_config(server: &MockServer, storage: &tempfile::TempDir) -> TradingConfig {
        TradingConfig {
            octobot_base_url: server.uri(),
            data_path: storage.path().join("state.json").display().to_string(),
            ..default_config()
        }
    }

    #[tokio::test]
    async fn a_decision_the_gate_stopped_is_recorded_and_never_sent() {
        use crate::trading::{ExecutionOutcome, evidence::GateRecord};
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        mount_buy_fixture(
            &server,
            ResponseTemplate::new(200).set_body_json(json!({"id":"fixture-order","symbol":"BTC/USDT","side":"buy","price":50000,"status":"submitted"})),
            1,
        )
        .await;
        let config = TradingConfig {
            live_execution_enabled: true,
            backtesting_enabled: true,
            ..override_test_config(&server, &storage)
        };
        let state = SharedTradingState::new(100, 100);
        qualify_fixture_for_live(&state, &config).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let mut market = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        market.fetched_at = super::super::now_ts();
        let decision = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &make_default_state(),
            &config,
        );

        // Everything is ready for a live order, but the gate said no.
        let stopped = GateRecord {
            blocked: Some("Consensus risk too high (0.80 >= 0.72)".into()),
            percentile: Some(0.8),
        };
        for _ in 0..2 {
            let outcome = super::super::execute_with_gate_record(
                &client, &decision, &state, &config, None, &stopped,
            )
            .await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{outcome:?}"
            );
        }
        {
            let current = state.0.lock().await;
            assert_eq!(current.trade_count, 0);
            assert!(current.in_flight_order_intents.is_empty());
            assert!(current.outcome_ledger.observations.is_empty());
            let qualification = &current.paper_qualification;
            assert_eq!(qualification.validated_by_source["gated_shadow"], 1);
            assert_eq!(qualification.duplicate_intents_rejected, 1);
            let shadows = &current.evidence.shadow_outcomes.observations;
            assert_eq!(shadows.len(), 1);
            assert_eq!(shadows[0].source, "gated_shadow");
            assert_eq!(shadows[0].gate_percentile, Some(0.8));
            assert!(shadows[0].gate_reason.is_some());
            assert!(shadows[0].path.is_some());
        }

        // Paths the gate never judged stay free of it. The gate would stop
        // anything without an advisor score, and this order still goes out.
        let verdict = state.0.lock().await.risk_gate.verdict(
            crate::trading::risk_gate::GateSide::Buy,
            &Default::default(),
            &config.risk_gate,
        );
        assert!(verdict.blocked);
        let outcome =
            super::super::execute_if_warranted(&client, &decision, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Placed { .. }),
            "{outcome:?}"
        );
        let current = state.0.lock().await;
        assert_eq!(current.outcome_ledger.observations[0].source, "signal");
        assert_eq!(current.evidence.live_attempts.len(), 1);
        server.verify().await;
    }

    /// Paper mode checks the venue minimum too: an order the venue would
    /// refuse proves nothing about this build.
    #[tokio::test]
    async fn a_paper_intent_below_the_venue_minimum_does_not_count() {
        use crate::trading::{ExecutionOutcome, venue_order_rules::VenueOrderRules};
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        mount_buy_fixture(&server, ResponseTemplate::new(500), 0).await;
        let mut config = override_test_config(&server, &storage);
        config.venue_order_rules_enabled = false;
        config
            .venue_min_order_cost_usd
            .insert("binance".into(), 1_000_000.0);
        let state = SharedTradingState::new(100, 100);
        let client = OctobotClient::new(&server.uri(), None, 10.0)
            .with_venue_order_rules(VenueOrderRules::from_config(&config));
        let mut market = make_snapshot("binance", "BTC/USDT", 50000.0, 5.0, 2_000_000.0);
        market.fetched_at = super::super::now_ts();
        let decision = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &make_default_state(),
            &config,
        );
        let outcome =
            super::super::execute_if_warranted(&client, &decision, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::RejectedBelowVenueMinimum(_)),
            "{outcome:?}"
        );
        let current = state.0.lock().await;
        assert_eq!(current.paper_qualification.validated_intents, 0);
        assert!(current.evidence.shadow_outcomes.observations.is_empty());
        server.verify().await;
    }

    #[tokio::test]
    async fn hold_override_is_cleared_after_one_attempt() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = override_test_config(&server, &storage);
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let hold = TradeOverride {
            action: TradeAction::Hold,
            ..buy_override(1_000.0)
        };
        let decision = override_decision(&state, &hold, &config).await;

        let outcome = super::super::attempt_operator_override(
            &client, &decision, &hold, &state, &config, None,
        )
        .await;

        assert_eq!(outcome, super::super::OverrideOutcome::Hold);
        assert_override_cleared(&state, &config).await;
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "a hold override never calls OctoBot"
        );
    }

    #[tokio::test]
    async fn cancel_override_is_cleared_after_one_attempt() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = override_test_config(&server, &storage);
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let cancel = TradeOverride {
            action: TradeAction::Cancel,
            ..buy_override(1_000.0)
        };
        let decision = override_decision(&state, &cancel, &config).await;

        let outcome = super::super::attempt_operator_override(
            &client, &decision, &cancel, &state, &config, None,
        )
        .await;

        assert_eq!(outcome, super::super::OverrideOutcome::Cancelled);
        assert_override_cleared(&state, &config).await;
    }

    #[tokio::test]
    async fn paper_mode_override_is_cleared_without_ordering_or_counting_as_evidence() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = override_test_config(&server, &storage);
        assert!(!config.live_execution_enabled);
        mount_buy_fixture(&server, ResponseTemplate::new(500), 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let operator_override = buy_override(1_000.0);
        let decision = override_decision(&state, &operator_override, &config).await;

        let outcome = super::super::attempt_operator_override(
            &client,
            &decision,
            &operator_override,
            &state,
            &config,
            None,
        )
        .await;

        assert_eq!(outcome, super::super::OverrideOutcome::NotFilled);
        assert_override_cleared(&state, &config).await;
        let current = state.0.lock().await;
        assert_eq!(current.trade_count, 0);
        assert_eq!(
            current.paper_qualification.validated_intents, 0,
            "overrides are not paper evidence"
        );
        drop(current);
        server.verify().await;
    }

    #[tokio::test]
    async fn failed_override_order_is_cleared_and_not_resubmitted() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = TradingConfig {
            live_execution_enabled: true,
            backtesting_enabled: true,
            ..override_test_config(&server, &storage)
        };
        mount_buy_fixture(
            &server,
            ResponseTemplate::new(500).set_body_string("exchange unavailable"),
            1..,
        )
        .await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_fixture_for_live(&state, &config).await;
        let operator_override = buy_override(1_000.0);
        let decision = override_decision(&state, &operator_override, &config).await;

        let outcome = super::super::attempt_operator_override(
            &client,
            &decision,
            &operator_override,
            &state,
            &config,
            None,
        )
        .await;

        assert_eq!(outcome, super::super::OverrideOutcome::NotFilled);
        assert_override_cleared(&state, &config).await;
        let current = state.0.lock().await;
        assert_eq!(current.trade_count, 0);
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.category == "override" && entry.level == "error"),
            "a failed order attempt is logged as an error"
        );
        drop(current);
        server.verify().await;
    }

    #[tokio::test]
    async fn filled_override_is_cleared() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = TradingConfig {
            live_execution_enabled: true,
            backtesting_enabled: true,
            ..override_test_config(&server, &storage)
        };
        mount_buy_fixture(
            &server,
            ResponseTemplate::new(200).set_body_json(json!({
                "id": "override-fill",
                "symbol": "BTC/USDT",
                "side": "buy",
                "price": 50000,
                "status": "submitted"
            })),
            1,
        )
        .await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_fixture_for_live(&state, &config).await;
        let operator_override = buy_override(1_000.0);
        let decision = override_decision(&state, &operator_override, &config).await;

        let outcome = super::super::attempt_operator_override(
            &client,
            &decision,
            &operator_override,
            &state,
            &config,
            None,
        )
        .await;

        assert_eq!(outcome, super::super::OverrideOutcome::Filled);
        assert_override_cleared(&state, &config).await;
        assert_eq!(state.0.lock().await.trade_count, 1);
        server.verify().await;
    }

    #[tokio::test]
    async fn override_queued_during_an_attempt_stays_pending() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = override_test_config(&server, &storage);
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let first = TradeOverride {
            action: TradeAction::Hold,
            ..buy_override(1_000.0)
        };
        let decision = override_decision(&state, &first, &config).await;
        // The operator replaces the override after the cycle decided on the
        // first one but before the attempt finished.
        let second = buy_override(2_000.0);
        state.0.lock().await.pending_override = Some(second.clone());

        super::super::attempt_operator_override(&client, &decision, &first, &state, &config, None)
            .await;

        let pending = state.0.lock().await.pending_override.clone();
        assert_eq!(
            pending.map(|pending| pending.issued_at),
            Some(second.issued_at),
            "only the attempted override is cleared"
        );
    }

    #[tokio::test]
    async fn octobot_direct_ack_skips_repeat_baseline_but_ambiguous_reply_stops_submission() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        let attempts = Arc::new(AtomicUsize::new(0));
        let response_count = attempts.clone();
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(move |_: &wiremock::Request| {
                let attempt = response_count.fetch_add(1, Ordering::SeqCst);
                if attempt < 2 {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "id": format!("direct-{attempt}"),
                        "symbol": "BTC/USDT",
                        "side": "buy",
                        "amount": 5.0,
                        "status": "submitted"
                    }))
                } else {
                    ResponseTemplate::new(200).set_body_json(json!({"status": "queued"}))
                }
            })
            .expect(3)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        for expected_id in ["direct-0", "direct-1"] {
            let order = client
                .place_buy_order("binance", "BTC/USDT", 5.0)
                .await
                .expect("direct order acknowledgement");
            assert_eq!(order.order_id, expected_id);
        }
        let error = client
            .place_buy_order("binance", "BTC/USDT", 5.0)
            .await
            .expect_err("ambiguous acknowledgement must retain the intent lease");
        assert!(error.contains("no order acknowledgement"), "{error}");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_direct_rejection_captures_baseline_before_fallback() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let server = MockServer::start().await;
        for endpoint in ["/api/orders", "/api/trades"] {
            Mock::given(method("GET"))
                .and(path(endpoint))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
                .expect(2)
                .mount(&server)
                .await;
        }
        let attempts = Arc::new(AtomicUsize::new(0));
        let response_count = attempts.clone();
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(move |_: &wiremock::Request| {
                if response_count.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(200).set_body_json(json!({"id": "first"}))
                } else {
                    ResponseTemplate::new(404).set_body_string("unsupported")
                }
            })
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "fallback"})))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        client
            .place_buy_order("binance", "BTC/USDT", 5.0)
            .await
            .expect("first direct order");
        let order = client
            .place_buy_order("binance", "BTC/USDT", 5.0)
            .await
            .expect("fallback order");
        assert_eq!(order.order_id, "fallback");
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_server_error_does_not_retry_mutating_order_endpoint() {
        let server = MockServer::start().await;
        for endpoint in ["/api/orders", "/api/trades"] {
            Mock::given(method("GET"))
                .and(path(endpoint))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
                .expect(1)
                .mount(&server)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(ResponseTemplate::new(500).set_body_string("internal error"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "duplicate"})))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let error = client
            .place_buy_order("binance", "BTC/USDT", 5.0)
            .await
            .expect_err("uncertain server error must stop fallback");
        assert!(error.contains("uncertain server error"), "{error}");
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_place_order_reports_attempts_when_all_paths_fail() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(500).set_body_string("not available"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(500).set_body_string("not available"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(4)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(3)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let err = client
            .place_sell_order("binance", "ETH/USDT", 4.0)
            .await
            .expect_err("order placement should fail");
        assert!(err.contains("OctoBot order placement failed"));
        assert!(err.contains("/api/orders"));
        assert!(err.contains("/api/user_command"));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_place_sell_order_retries_with_lower_amount_after_portfolio_negative_rejection()
     {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;

        // First sell attempt at 4.0 gets rejected with OctoBot simulator's
        // precision/portfolio error.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_string_contains("\"amount\":4.0"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "message": "PortfolioNegativeValueError: Trying to update BNB with -0.032 but quantity was -0.032"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;

        // Second sell attempt retries with a reduced amount and succeeds.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_string_contains("\"amount\":3.8"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "sell-order-accepted",
                "symbol": "ETH/USDT",
                "side": "sell",
                "amount": 3.8,
                "status": "submitted"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;

        // A portfolio-negative rejection should trigger an immediate amount retry
        // on the same native endpoint before any fallback mutating endpoints.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(body_string_contains("\"action\":\"create_order\""))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(body_string_contains("\"order_type\":\"market\""))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client
            .place_sell_order("binance", "ETH/USDT", 4.0)
            .await
            .expect("sell order should succeed after reduced-amount retry");
        assert_eq!(result.order_id, "sell-order-accepted");
        assert_eq!(result.side, "sell");
        assert!((result.amount - 3.8).abs() < f64::EPSILON);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_place_sell_order_uses_portfolio_negative_ratio_for_retry_amount() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;

        // Mirror recent production rejection shape:
        // requested quantity 0.0115 vs available 0.0095918.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_string_contains("\"amount\":21.25"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "message": "PortfolioNegativeValueError: Trying to update ETH with -0.0115 but quantity was 0.0095918"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_string_contains("\"amount\":17.63"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "sell-order-adjusted",
                "symbol": "ETH/USDT",
                "side": "sell",
                "amount": 17.63,
                "status": "submitted"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client
            .place_sell_order("binance", "ETH/USDT", 21.25)
            .await
            .expect("sell order should retry with inferred safe amount");
        assert_eq!(result.order_id, "sell-order-adjusted");
        assert_eq!(result.side, "sell");
        assert!((result.amount - 17.63).abs() < f64::EPSILON);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_place_sell_order_stops_fallback_on_non_positive_quantity_rejection() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .and(body_string_contains("\"amount\":0.16"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "message": "Unable to create order for ETH/USDT after trying 1 exchange(s): binance: ValueError: Order quantity became non-positive after market adaptation for ETH/USDT: 0.0000"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;

        // Non-positive quantity after exchange adaptation should fail fast and
        // avoid trying additional mutating endpoints with equivalent payloads.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(body_string_contains("\"action\":\"create_order\""))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(body_string_contains("\"order_type\":\"market\""))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/user_command"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(10)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let err = client
            .place_sell_order("binance", "ETH/USDT", 0.16)
            .await
            .expect_err("non-positive quantity rejection should fail immediately");
        assert!(err.contains("quantity became non-positive after market adaptation"));
        server.verify().await;
    }

    /// The pre-submit baseline reads an order makes until an endpoint has
    /// acknowledged one directly, `orders` times.
    async fn mount_order_baseline(server: &MockServer, orders: u64) {
        for route in ["/api/orders", "/api/trades"] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
                .expect(orders)
                .mount(server)
                .await;
        }
    }

    /// No fallback endpoint may be tried after the create_order reply.
    async fn forbid_fallback_order_endpoints(server: &MockServer) {
        for (matcher_path, body) in [
            ("/api/orders", "\"action\":\"create_order\""),
            ("/api/orders", "\"order_type\":\"market\""),
            ("/api/user_command", "create_order"),
        ] {
            Mock::given(method("POST"))
                .and(path(matcher_path))
                .and(body_string_contains(body))
                .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
                .expect(0)
                .with_priority(10)
                .mount(server)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_orders"))
            .respond_with(ResponseTemplate::new(404).set_body_string("unsupported"))
            .expect(0)
            .with_priority(1)
            .mount(server)
            .await;
    }

    /// OctoBot's refusal of BNB dust below binance's $5 minimum notional
    /// (overlay patch 0050, 4 Dec 2026).
    fn below_exchange_minimum_body() -> serde_json::Value {
        json!({
            "error": "Order of 0.005 BNB/USDT (cost 2.548) is below the minimal order size of binance",
            "reason": "below_exchange_minimum",
            "checked_by": "octobot",
            "exchange": "binance",
            "symbol": "BNB/USDT",
            "side": "sell",
            "order_quantity": 0.005,
            "order_cost": 2.548,
            "min_amount": 0.001,
            "min_cost": 5.0
        })
    }

    #[tokio::test]
    async fn octobot_client_reports_a_venue_minimum_refusal_without_fallbacks() {
        let server = MockServer::start().await;
        mount_order_baseline(&server, 2).await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(ResponseTemplate::new(422).set_body_json(below_exchange_minimum_body()))
            .expect(2)
            .with_priority(1)
            .mount(&server)
            .await;
        forbid_fallback_order_endpoints(&server).await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let err = client
            .place_order("binance", "BNB/USDT", "sell", 2.55)
            .await
            .expect_err("an order below the venue minimum is refused");
        let OrderPlacementError::BelowVenueMinimum(rejection) = &err else {
            panic!("expected a definite venue-minimum refusal, got {err:?}");
        };
        assert_eq!(rejection.min_cost, Some(5.0));
        assert_eq!(rejection.min_amount, Some(0.001));
        assert_eq!(rejection.order_quantity, Some(0.005));
        assert_eq!(rejection.order_cost, Some(2.548));
        assert_eq!(rejection.checked_by.as_deref(), Some("octobot"));
        assert!(
            rejection
                .message
                .contains("below the venue minimum order size")
        );
        assert!(
            rejection
                .message
                .contains("is below the minimal order size of binance")
        );

        // The string API reports the same refusal, again with no fallback.
        let message = client
            .place_sell_order("binance", "BNB/USDT", 2.55)
            .await
            .expect_err("the string API reports the same refusal");
        assert!(message.contains("below the venue minimum order size"));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_never_reads_a_server_error_as_a_venue_minimum_refusal() {
        let server = MockServer::start().await;
        mount_order_baseline(&server, 1).await;
        // Only a 4xx proves that nothing was created, whatever the body says.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(ResponseTemplate::new(500).set_body_json(below_exchange_minimum_body()))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;
        forbid_fallback_order_endpoints(&server).await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let err = client
            .place_order("binance", "BNB/USDT", "sell", 2.55)
            .await
            .expect_err("a server error is not an acknowledgement");
        assert!(
            matches!(&err, OrderPlacementError::Failed(message) if message.contains("uncertain server error")),
            "{err:?}"
        );
        server.verify().await;
    }

    /// These texts may come up after the exchange has filled the order, so with
    /// a server error the order is not sent again, not even a smaller one.
    #[tokio::test]
    async fn octobot_client_never_sends_a_sale_again_after_a_server_error() {
        for text in [
            "PortfolioNegativeValueError: the balance is not enough",
            "Trying to update ETH with -0.0115 but quantity was 0.0095918",
            "Order quantity became non-positive after market adaptation for ETH/USDT: 0.0000",
        ] {
            for status in [500, 503] {
                let server = MockServer::start().await;
                mount_order_baseline(&server, 1).await;
                Mock::given(method("POST"))
                    .respond_with(
                        ResponseTemplate::new(status).set_body_json(json!({ "message": text })),
                    )
                    .expect(1)
                    .mount(&server)
                    .await;

                let client = OctobotClient::new(&server.uri(), None, 10.0);
                let err = client
                    .place_order("binance", "ETH/USDT", "sell", 21.25)
                    .await
                    .expect_err("a server error is not an acknowledgement");
                assert!(
                    matches!(&err, OrderPlacementError::Failed(message) if message.contains("uncertain server error")),
                    "HTTP {status} {text}: {err:?}"
                );
                server.verify().await;
            }
        }
    }

    #[tokio::test]
    async fn octobot_client_accepts_an_order_the_exchange_accepted_but_octobot_could_not_confirm() {
        let server = MockServer::start().await;
        mount_order_baseline(&server, 1).await;
        // OctoBot (overlay patch 0052) after bitget accepted the order and the
        // follow-up fetch got HTTP 403.
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .and(query_param("action", "create_order"))
            .respond_with(ResponseTemplate::new(202).set_body_json(json!({
                "id": "1385293520781557760",
                "order_id": "1385293520781557760",
                "exchange_order_id": "1385293520781557760",
                "octobot_order_id": null,
                "symbol": "SOL/USDT",
                "side": "sell",
                "exchange": "bitget",
                "type": "SELL MARKET",
                "amount": 0.2,
                "price": null,
                "status": "accepted_unconfirmed",
                "confirmed": false,
                "detail": "bitget accepted SOL/USDT order 1385293520781557760 but it could not be fetched: NetworkError 403 Forbidden"
            })))
            .expect(1)
            .with_priority(1)
            .mount(&server)
            .await;
        forbid_fallback_order_endpoints(&server).await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let order = client
            .place_order("bitget", "SOL/USDT", "sell", 28.0)
            .await
            .expect("an order the exchange accepted is acknowledged");
        assert_eq!(order.order_id, "1385293520781557760");
        assert_eq!(order.status, "accepted_unconfirmed");
        assert_eq!(order.side, "sell");
        assert_eq!(order.price, None, "no fill price is known");
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_uses_first_exchange_and_configured_symbols() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            // OctoBot 3 returns the browser page at this URL with HTTP 200;
            // exchange discovery must continue using first_exchange_details.
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string("<!doctype html><html><title>Home - OctoBot</title></html>"),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {
                    "enabled": true,
                    "pairs": ["BTC/USDT", "BTC/USDC"]
                },
                "Ethereum": {
                    "enabled": false,
                    "pairs": ["ETH/USDT"]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        assert_eq!(exchanges[0].name, "binance");
        assert_eq!(
            exchanges[0].symbols,
            vec!["BTC/USDC".to_string(), "BTC/USDT".to_string()]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_metadata_success_clears_stale_exchange_breaker() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {"enabled": true, "pairs": ["BTC/USDT"]}
            })))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        client
            .restore_exchange_circuit(HashMap::from([(
                "binance".to_string(),
                ExchangeCircuitState {
                    consecutive_failures: 5,
                    opened_until: Some(f64::MAX),
                    last_success_at: None,
                    last_error: Some("startup race".to_string()),
                },
            )]))
            .await;

        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        let state = client
            .exchange_circuit_snapshot()
            .await
            .remove("binance")
            .expect("metadata success should retain a reset state");
        assert_eq!(state.consecutive_failures, 0);
        assert!(state.opened_until.is_none());
        assert!(state.last_success_at.is_some());
        assert!(state.last_error.is_none());
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_enriches_configured_symbols_with_exchange_symbols() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {
                    "enabled": true,
                    "pairs": ["BTC/USDT"]
                },
                "Ethereum": {
                    "enabled": true,
                    "pairs": ["ETH/USDT"]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                "ETH/BTC",
                "DOGE/USDT",
                "LINK/USDT",
                "SOL/USDT:USDT",
                "BTC|USDT"
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        assert_eq!(
            exchanges[0].symbols,
            vec![
                "BTC/USDT".to_string(),
                "DOGE/USDT".to_string(),
                "ETH/USDT".to_string(),
                "LINK/USDT".to_string(),
            ]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_ignores_stale_trading_page_symbols_when_exchange_universe_is_available()
    {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {"enabled": true, "pairs": ["BTC/USDT"]}
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!(["BTC/USDT"])))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                   <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=OGLG%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>"#,
            ))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        assert_eq!(exchanges[0].market_status_symbols, vec!["BTC/USDT"]);
        assert_eq!(exchanges[0].symbols, vec!["BTC/USDT"]);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_uses_exchange_symbols_when_config_is_empty() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!(["ETH/USDT", "BTC/USDT", "ETH|USDT", "ETH/USDT"])),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/currency_list"))
            .respond_with(ResponseTemplate::new(404))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        assert_eq!(
            exchanges[0].symbols,
            vec!["BTC/USDT".to_string(), "ETH/USDT".to_string()]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_discovers_multiple_exchanges_from_trading_page() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                  <a href="/symbol_market_status?exchange_id=bitget-id&amp;symbol=MEME%2FUSDT">Bitget : NEUTRAL (Indexing 6 coins)</a>
                  <a href="/symbol_market_status?exchange_id=kucoin-id&amp;symbol=XRP%2FUSDT">Kucoin : NEUTRAL (Indexing 6 coins)</a>
                  <a href="/symbol_market_status?exchange_id=xt-id&amp;symbol=DOGE%2FUSDT">Xt : NEUTRAL (Indexing 6 coins)</a>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Seed": {
                    "enabled": true,
                    "pairs": ["BTC/USDT"]
                }
            })))
            .expect(4)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/api/get_all_symbols/(binance|bitget|kucoin|xt)$",
            ))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("exchange universe unavailable"),
            )
            .expect(4)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();

        assert_eq!(exchanges.len(), 4);
        assert!(exchanges.iter().any(|entry| entry.name == "binance"));
        assert!(exchanges.iter().any(|entry| entry.name == "bitget"));
        assert!(exchanges.iter().any(|entry| entry.name == "kucoin"));
        assert!(exchanges.iter().any(|entry| entry.name == "xt"));
        assert!(
            exchanges.iter().all(|entry| !entry.name.contains(':')),
            "exchange names should be canonicalized without status suffixes"
        );

        let bitget = exchanges
            .iter()
            .find(|entry| entry.name == "bitget")
            .expect("bitget exchange");
        assert!(bitget.symbols.iter().any(|symbol| symbol == "MEME/USDT"));

        let xt = exchanges
            .iter()
            .find(|entry| entry.name == "xt")
            .expect("xt exchange");
        assert!(xt.symbols.iter().any(|symbol| symbol == "DOGE/USDT"));

        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_uses_trading_symbols_as_primary_market_status_source()
    {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=DOGE%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("should not query exchange universe"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        let binance = exchanges
            .iter()
            .find(|entry| entry.name == "binance")
            .expect("binance exchange");

        assert_eq!(binance.symbols.len(), 2);
        assert_eq!(binance.symbols[0], "BTC/USDT");
        assert_eq!(binance.symbols[1], "DOGE/USDT");
        assert_eq!(binance.market_status_symbols, binance.symbols);

        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_exchange_info_falls_back_to_currency_list_symbols() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/currency_list"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC/USDT"},
                {"symbol": "ETH|USDT"},
                {"symbol": "eth"}
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let exchanges = client.get_exchange_info().await.unwrap();
        assert_eq!(exchanges.len(), 1);
        assert_eq!(
            exchanges[0].symbols,
            vec!["BTC/USDT".to_string(), "ETH/USDT".to_string()]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_pair_activation_ready_when_pair_is_in_market_status() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <a href="/symbol_market_status?exchange_id=bitget-id&amp;symbol=DOGE%2FUSDT">Bitget : NEUTRAL (Indexing 6 coins)</a>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not call config"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/set_config_currency"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not set config"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/watched_symbols"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not update watched"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/commands/restart"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not restart"))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let activation = client
            .ensure_trading_pair_active_for_order("bitget", "DOGE/USDT")
            .await
            .expect("pair activation should succeed");
        assert!(activation.ready);
        assert!(!activation.restart_required);
        assert!(!activation.changed);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_pair_activation_adds_config_and_restarts_when_pair_is_missing() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/set_config_currency"))
            .and(body_string_contains("\"action\":\"update\""))
            .and(body_string_contains("\"DOGE/USDT\""))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "message": "Currencies list updated"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/watched_symbols"))
            .and(body_string_contains("\"action\":\"add\""))
            .and(body_string_contains("\"DOGE/USDT\""))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!("DOGE/USDT added to watched markets")),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/commands/restart"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!("Success")))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let activation = client
            .ensure_trading_pair_active_for_order("bitget", "DOGE/USDT")
            .await
            .expect("pair activation should succeed");
        assert!(!activation.ready);
        assert!(activation.restart_required);
        assert!(activation.changed);
        assert!(activation.message.contains("requested OctoBot restart"));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_pair_activation_uses_restart_cooldown_when_still_inactive() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "DOGE": {
                    "enabled": true,
                    "pairs": ["DOGE/USDT"]
                }
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/set_config_currency"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not update config"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/watched_symbols"))
            .and(body_string_contains("\"action\":\"add\""))
            .and(body_string_contains("\"DOGE/USDT\""))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!("DOGE/USDT added to watched markets")),
            )
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/commands/restart"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!("Success")))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let first = client
            .ensure_trading_pair_active_for_order("bitget", "DOGE/USDT")
            .await
            .expect("first activation");
        let second = client
            .ensure_trading_pair_active_for_order("bitget", "DOGE/USDT")
            .await
            .expect("second activation");

        assert!(!first.ready);
        assert!(first.restart_required);
        assert!(!second.ready);
        assert!(second.restart_required);
        assert!(
            second
                .message
                .contains("restart already requested recently")
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_remove_trading_pair_configuration_replaces_config_and_restarts() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {
                    "enabled": true,
                    "pairs": ["BTC/USDT", "DOGE/USDT"]
                },
                "Ethereum": {
                    "enabled": true,
                    "pairs": ["ETH/USDT"]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/set_config_currency"))
            .and(body_string_contains("\"action\":\"replace\""))
            .and(body_string_contains("\"BTC/USDT\""))
            .and(body_string_contains("\"ETH/USDT\""))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "message": "Currencies list updated"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/watched_symbols"))
            .and(body_string_contains("\"action\":\"remove\""))
            .and(body_string_contains("\"DOGE/USDT\""))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!("DOGE/USDT removed from watched markets")),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/commands/restart"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!("Success")))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let activation = client
            .remove_trading_pair_configuration("DOGE/USDT")
            .await
            .expect("remove pair configuration");
        assert!(!activation.ready);
        assert!(activation.restart_required);
        assert!(activation.changed);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_portfolio_parses_exchange_scoped_balances() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "DOGE": {
                    "free": 821.0,
                    "locked": 0.0,
                    "total": 821.0,
                    "value_usd": 68.14,
                    "exchanges": {
                        "bitget": {
                            "free": 821.0,
                            "locked": 0.0,
                            "total": 821.0,
                            "value_usd": 68.14
                        }
                    }
                },
                "USDT": {
                    "free": 100.0,
                    "locked": 0.0,
                    "total": 100.0,
                    "value_usd": 100.0,
                    "exchanges": {
                        "bitget": {
                            "free": 100.0,
                            "locked": 0.0,
                            "total": 100.0,
                            "value_usd": 100.0
                        }
                    }
                },
                "total_value_usd": 168.14
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/portfolio"))
            .respond_with(ResponseTemplate::new(404))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let portfolio = client.get_portfolio().await.unwrap();
        assert_eq!(portfolio.total_value_usd, Some(168.14));
        assert_eq!(portfolio.currencies.len(), 2);
        assert!(portfolio.currencies.contains_key("DOGE"));
        assert!(portfolio.currencies.contains_key("USDT"));
        let bitget = portfolio
            .exchange_currencies
            .get("bitget")
            .expect("bitget exchange balances");
        let doge = bitget.get("DOGE").expect("DOGE balance on bitget");
        assert_eq!(doge.free, 821.0);
        assert_eq!(doge.total, 821.0);
        assert_eq!(doge.value_usd, Some(68.14));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_enriches_balance_only_json_portfolio_from_html() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "DUST": {
                    "free": 0.001,
                    "locked": 0.0,
                    "total": 0.001,
                    "exchanges": {
                        "bitget": {"free": 0.001, "locked": 0.0, "total": 0.001}
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <h2>Portfolio: <span>0.16</span> USDT</h2>
                  <table>
                    <tr>
                      <th>Asset</th><th>Total</th><th>Value in USDT</th><th>Available</th><th>Locked in orders</th>
                    </tr>
                    <tr>
                      <td>DUST</td>
                      <td data-toggle="tooltip" title="Bitget: 0.001">0.001</td>
                      <td data-toggle="tooltip" title="Bitget: 0.16">0.16</td>
                      <td data-toggle="tooltip" title="Bitget: 0.001">0.001</td>
                      <td data-toggle="tooltip" title="Bitget: 0.0">0.0</td>
                    </tr>
                  </table>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let portfolio = client.get_portfolio().await.unwrap();
        assert_eq!(portfolio.total_value_usd, Some(0.16));
        assert_eq!(portfolio.currencies["DUST"].value_usd, Some(0.16));
        assert_eq!(
            portfolio.exchange_currencies["bitget"]["DUST"].value_usd,
            Some(0.16)
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_portfolio_falls_back_to_portfolio_page_when_api_missing() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <h2>Portfolio: <span>9702.66</span> USDT</h2>
                  <table>
                    <tr>
                      <th>Asset</th><th>Total</th><th>Value in USDT</th><th>Available</th><th>Locked in orders</th>
                    </tr>
                    <tr>
                      <td>ETH</td><td>1.25</td><td>2514.50</td><td>1.0</td><td>0.25</td>
                    </tr>
                    <tr>
                      <td>USDT</td><td>100.0</td><td>100.0</td><td>100.0</td><td>0.0</td>
                    </tr>
                  </table>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let portfolio = client.get_portfolio().await.unwrap();
        assert_eq!(portfolio.total_value_usd, Some(9702.66));
        assert_eq!(portfolio.currencies.len(), 2);
        assert!(portfolio.currencies.contains_key("ETH"));
        assert!(portfolio.currencies.contains_key("USDT"));
        let eth = portfolio.currencies.get("ETH").unwrap();
        assert_eq!(eth.total, 1.25);
        assert_eq!(eth.free, 1.0);
        assert_eq!(eth.locked, 0.25);
        assert_eq!(eth.value_usd, Some(2514.50));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_portfolio_uses_html_fallback_when_api_returns_html_body() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(r#"<html><body>OctoBot UI page</body></html>"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <h2>Portfolio: <span>236.26</span> USDT</h2>
                  <table>
                    <tr>
                      <th>Asset</th><th>Total</th><th>Value in USDT</th><th>Available</th><th>Locked in orders</th>
                    </tr>
                    <tr>
                      <td>DOGE</td>
                      <td data-toggle="tooltip" title="Binance: 0.0&#10;Bitget: 2688.2668422">2688.2668422</td>
                      <td>217.848184002414</td>
                      <td data-toggle="tooltip" title="Binance: 0.0&#10;Bitget: 2688.2668422">2688.2668422</td>
                      <td data-toggle="tooltip" title="Binance: 0E-7&#10;Bitget: 0E-7">0E-7</td>
                    </tr>
                  </table>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let portfolio = client.get_portfolio().await.unwrap();
        assert_eq!(portfolio.total_value_usd, Some(236.26));
        let doge = portfolio.currencies.get("DOGE").expect("DOGE balance");
        assert_eq!(doge.total, 2688.2668422);
        assert_eq!(doge.free, 2688.2668422);
        assert_eq!(doge.locked, 0.0);
        let bitget = portfolio
            .exchange_currencies
            .get("bitget")
            .expect("bitget exchange balances");
        let bitget_doge = bitget.get("DOGE").expect("DOGE on bitget");
        assert_eq!(bitget_doge.total, 2688.2668422);
        assert_eq!(bitget_doge.free, 2688.2668422);
        assert_eq!(bitget_doge.locked, 0.0);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_portfolio_parses_multiline_portfolio_table_rows() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <div class="card-header"><h2>Portfolio: <span class="rounded-number">9711.56780793</span> USDT</h2></div>
                  <table class="table table-striped table-responsive-sm" id="holdings-table">
                    <thead>
                      <tr class="text-center">
                        <th scope="col">Asset</th>
                        <th scope="col">Total</th>
                        <th scope="col">Value in USDT</th>
                        <th scope="col">Available</th>
                        <th scope="col">Locked in orders</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr class="symbol-holding text-center">
                        <td class="row mx-0">
                          <div class="col col-md-5 animated px-2 fadeIn img-fluid very-small-size">
                            <img class="card-img-top currency-image" alt="ETH" data-symbol="eth">
                          </div>
                          <div class="d-none d-md-inline col-7 my-auto">
                            <span class="symbol">ETH</span>
                          </div>
                        </td>
                        <td class="align-middle rounded-number">1.5959918</td>
                        <td class="total-value align-middle rounded-number">3164.09124930730</td>
                        <td class="align-middle rounded-number">1.5959918</td>
                        <td class="align-middle rounded-number">0E-7</td>
                      </tr>
                    </tbody>
                  </table>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(0)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let portfolio = client.get_portfolio().await.unwrap();
        assert_eq!(portfolio.total_value_usd, Some(9711.56780793));
        let eth = portfolio.currencies.get("ETH").expect("ETH balance");
        assert_eq!(eth.total, 1.5959918);
        assert_eq!(eth.free, 1.5959918);
        assert_eq!(eth.locked, 0.0);
        assert_eq!(eth.value_usd, Some(3164.09124930730));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_refresh_portfolio_calls_refresh_endpoint() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client.refresh_portfolio().await;
        assert!(
            result.is_ok(),
            "refresh_portfolio should succeed: {result:?}"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_refresh_portfolio_names_only_the_kind_of_error() {
        let body = json!({ "message": "account 4711, signature=abc" });
        let answers = [
            (
                ResponseTemplate::new(500).set_body_json(body),
                10.0,
                "HTTP 500",
            ),
            (
                ResponseTemplate::new(503).set_body_string("<p>signature=abc</p>"),
                10.0,
                "HTTP 503",
            ),
            (
                ResponseTemplate::new(200).set_delay(std::time::Duration::from_secs(20)),
                0.5,
                "timeout",
            ),
        ];
        for (answer, timeout_seconds, kind) in answers {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/api/refresh_portfolio"))
                .respond_with(answer)
                .expect(1)
                .mount(&server)
                .await;
            let client = OctobotClient::new(&server.uri(), None, timeout_seconds);
            assert_eq!(client.refresh_portfolio().await, Err(kind.to_string()));
            server.verify().await;
        }
        let nobody = OctobotClient::new("http://127.0.0.1:9", None, 10.0);
        let error = nobody.refresh_portfolio().await;
        assert_eq!(error, Err("no connection".to_string()));
    }

    #[tokio::test]
    async fn sell_balance_precheck_refreshes_portfolio_when_balance_is_missing() {
        let server = MockServer::start().await;
        let state = SharedTradingState::new(100, 100);
        {
            let mut s = state.0.lock().await;
            s.current_portfolio = Some(OctobotPortfolio::default());
        }

        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "ETH": {
                    "free": 0.75,
                    "locked": 0.0,
                    "total": 0.75,
                    "value_usd": 1880.0
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/historical_portfolio_value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let availability = crate::trading::ensure_sell_balance_available(
            &client,
            &state,
            "binance",
            "ETH",
            "ETH/USDT",
            &TradingConfig {
                strict_exchange_selection: false,
                ..TradingConfig::default()
            },
        )
        .await;

        assert!(
            matches!(
                availability,
                crate::trading::SellBalanceAvailability::Available { .. }
            ),
            "expected sell balance to become available after refresh"
        );
        {
            let s = state.0.lock().await;
            let portfolio = s.current_portfolio.as_ref().expect("updated portfolio");
            let eth = portfolio.currencies.get("ETH").expect("ETH balance");
            assert!(eth.total > 0.0);
        }
        server.verify().await;
    }

    #[test]
    fn execution_exchange_reroutes_sell_to_exchange_with_base_asset_balance() {
        let portfolio = OctobotPortfolio {
            currencies: std::collections::HashMap::from([(
                "DOGE".to_string(),
                CurrencyBalance {
                    free: 821.0,
                    locked: 0.0,
                    total: 821.0,
                    value_usd: Some(68.14),
                },
            )]),
            total_value_usd: Some(68.14),
            exchange_currencies: std::collections::HashMap::from([(
                "bitget".to_string(),
                std::collections::HashMap::from([(
                    "DOGE".to_string(),
                    CurrencyBalance {
                        free: 821.0,
                        locked: 0.0,
                        total: 821.0,
                        value_usd: Some(68.14),
                    },
                )]),
            )]),
            ..OctobotPortfolio::default()
        };
        let exchanges = vec![
            OctobotExchange {
                name: "binance".to_string(),
                enabled: true,
                market_status_symbols: Vec::new(),
                symbols: vec!["DOGE/USDT".to_string()],
            },
            OctobotExchange {
                name: "bitget".to_string(),
                enabled: true,
                market_status_symbols: Vec::new(),
                symbols: vec!["DOGE/USDT".to_string()],
            },
        ];

        let reroute = crate::trading::select_execution_exchange_from_portfolio(
            "binance",
            "DOGE/USDT",
            "sell",
            10.0,
            &portfolio,
            &exchanges,
        )
        .expect("sell should reroute to exchange with DOGE balance");
        assert_eq!(reroute.0, "bitget");
    }

    #[test]
    fn execution_exchange_reroutes_buy_to_exchange_with_quote_balance() {
        let portfolio = OctobotPortfolio {
            currencies: std::collections::HashMap::from([(
                "USDT".to_string(),
                CurrencyBalance {
                    free: 122.0,
                    locked: 0.0,
                    total: 122.0,
                    value_usd: Some(122.0),
                },
            )]),
            total_value_usd: Some(122.0),
            exchange_currencies: std::collections::HashMap::from([
                (
                    "binance".to_string(),
                    std::collections::HashMap::from([(
                        "USDT".to_string(),
                        CurrencyBalance {
                            free: 2.0,
                            locked: 0.0,
                            total: 2.0,
                            value_usd: Some(2.0),
                        },
                    )]),
                ),
                (
                    "bitget".to_string(),
                    std::collections::HashMap::from([(
                        "USDT".to_string(),
                        CurrencyBalance {
                            free: 120.0,
                            locked: 0.0,
                            total: 120.0,
                            value_usd: Some(120.0),
                        },
                    )]),
                ),
            ]),
            ..OctobotPortfolio::default()
        };
        let exchanges = vec![
            OctobotExchange {
                name: "binance".to_string(),
                enabled: true,
                market_status_symbols: Vec::new(),
                symbols: vec!["DOGE/USDT".to_string()],
            },
            OctobotExchange {
                name: "bitget".to_string(),
                enabled: true,
                market_status_symbols: Vec::new(),
                symbols: vec!["DOGE/USDT".to_string()],
            },
        ];

        let reroute = crate::trading::select_execution_exchange_from_portfolio(
            "binance",
            "DOGE/USDT",
            "buy",
            25.0,
            &portfolio,
            &exchanges,
        )
        .expect("buy should reroute to exchange with sufficient USDT");
        assert_eq!(reroute.0, "bitget");
    }

    #[test]
    fn buy_batch_intent_deduplicates_cross_exchange_requests() {
        let decision = |exchange: &str, action: TradeAction| TradeDecision {
            action,
            exchange: exchange.to_string(),
            symbol: "SUI/USDT".to_string(),
            amount_usd: 20.0,
            ..TradeDecision::hold("test")
        };
        let binance =
            crate::trading::decision_batch_intent_key(&decision("binance", TradeAction::Buy));
        let bitget =
            crate::trading::decision_batch_intent_key(&decision("bitget", TradeAction::StrongBuy));
        assert_eq!(binance, bitget);

        let binance_sell =
            crate::trading::decision_batch_intent_key(&decision("binance", TradeAction::Sell));
        let bitget_sell =
            crate::trading::decision_batch_intent_key(&decision("bitget", TradeAction::Sell));
        assert_ne!(binance_sell, bitget_sell);
    }

    #[tokio::test]
    async fn execution_intent_blocks_inflight_and_recent_cross_exchange_buy() {
        let state = SharedTradingState::new(100, 50);
        let mut config = TradingConfig::default();
        config.min_trade_interval_seconds = 120;
        let key = "BUY|SUI/USDT";

        crate::trading::claim_execution_intent(&state, key, &config, false)
            .await
            .expect("first intent should claim");
        assert!(
            crate::trading::claim_execution_intent(&state, key, &config, false)
                .await
                .is_err()
        );
        crate::trading::release_execution_intent(&state, key).await;

        {
            let mut locked = state.0.lock().await;
            locked.record_trade(ExecutedTrade {
                ts: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs_f64(),
                exchange: "bitget".to_string(),
                symbol: "SUI/USDT".to_string(),
                action: TradeAction::Buy,
                amount_usd: 20.0,
                price: Some(1.0),
                order_id: Some("filled-1".to_string()),
                confidence: 0.8,
                rationale: "test".to_string(),
                ai_votes: json!({}),
                fuzzy_confidence: 0.8,
                ai_confidence: 0.8,
                source: TradeRecordSource::Gail,
                regime_overlay: None,
                strategy: None,
            });
        }
        assert!(
            crate::trading::claim_execution_intent(&state, key, &config, false)
                .await
                .is_err(),
            "a recent Bitget fill must block an equivalent rerouted Binance buy"
        );
        crate::trading::claim_execution_intent(&state, key, &config, true)
            .await
            .expect("explicit operator override may repeat a recent fill");
    }

    #[test]
    fn buy_amount_cap_uses_selected_exchange_quote_balance() {
        let portfolio = OctobotPortfolio {
            currencies: std::collections::HashMap::new(),
            total_value_usd: Some(123.5),
            exchange_currencies: std::collections::HashMap::from([(
                "binance".to_string(),
                std::collections::HashMap::from([(
                    "USDT".to_string(),
                    CurrencyBalance {
                        free: 12.345,
                        locked: 0.0,
                        total: 12.345,
                        value_usd: Some(12.345),
                    },
                )]),
            )]),
            ..OctobotPortfolio::default()
        };

        let max_buy =
            crate::trading::max_buy_amount_usd_for_exchange(&portfolio, "binance", "DOGE/USDT")
                .expect("expected buy clamp value");
        let expected =
            ((12.345 * crate::trading::BUY_BALANCE_USD_SAFETY_FACTOR) * 100.0).floor() / 100.0;
        assert!(
            (max_buy - expected).abs() < 1e-9,
            "expected capped buy amount to follow safety factor"
        );
    }

    #[test]
    fn buy_amount_cap_returns_zero_when_exchange_quote_balance_is_empty() {
        let portfolio = OctobotPortfolio {
            currencies: std::collections::HashMap::new(),
            total_value_usd: Some(0.0),
            exchange_currencies: std::collections::HashMap::from([(
                "bitget".to_string(),
                std::collections::HashMap::from([(
                    "USDT".to_string(),
                    CurrencyBalance {
                        free: 0.0,
                        locked: 0.0,
                        total: 0.0,
                        value_usd: Some(0.0),
                    },
                )]),
            )]),
            ..OctobotPortfolio::default()
        };

        let max_buy =
            crate::trading::max_buy_amount_usd_for_exchange(&portfolio, "bitget", "BTC/USDT")
                .expect("expected zero buy clamp for zero free balance");
        assert_eq!(max_buy, 0.0);
    }

    #[test]
    fn buy_amount_cap_is_none_when_selected_exchange_quote_asset_missing() {
        let portfolio = OctobotPortfolio {
            currencies: std::collections::HashMap::new(),
            total_value_usd: Some(42.0),
            exchange_currencies: std::collections::HashMap::from([(
                "kucoin".to_string(),
                std::collections::HashMap::from([(
                    "USDC".to_string(),
                    CurrencyBalance {
                        free: 42.0,
                        locked: 0.0,
                        total: 42.0,
                        value_usd: Some(42.0),
                    },
                )]),
            )]),
            ..OctobotPortfolio::default()
        };

        let max_buy =
            crate::trading::max_buy_amount_usd_for_exchange(&portfolio, "kucoin", "BTC/USDT");
        assert!(
            max_buy.is_none(),
            "missing per-exchange quote balance should not fabricate a buy cap"
        );
    }

    #[tokio::test]
    async fn octobot_client_get_market_snapshot_uses_dashboard_graph_fallback() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .and(query_param("symbol", "BTC/USDT"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/BTC(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/BTC(%7C|\|)USDT/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                // Two days of hourly candles: only the last 24 form the day.
                "candles": {
                    "time": (0..48)
                        .map(|hour| 1_790_000_000.0 + f64::from(hour) * 3_600.0)
                        .collect::<Vec<_>>(),
                    "close": (0..48)
                        .map(|hour| if hour < 24 { 80.0 } else { 100.0 + f64::from(hour - 23) * 0.5 })
                        .collect::<Vec<_>>(),
                    "high": (0..48)
                        .map(|hour| if hour < 24 { 200.0 } else { 113.0 })
                        .collect::<Vec<_>>(),
                    "low": (0..48)
                        .map(|hour| if hour < 24 { 50.0 } else { 99.0 })
                        .collect::<Vec<_>>(),
                    "volume": (0..48)
                        .map(|hour| if hour < 24 { 1_000.0 } else { 1.0 })
                        .collect::<Vec<_>>()
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let snapshot = client
            .get_market_snapshot("binance", "BTC/USDT")
            .await
            .unwrap();
        assert_eq!(snapshot.exchange, "binance");
        assert_eq!(snapshot.symbol, "BTC/USDT");
        assert_eq!(snapshot.price, 112.0);
        // Measured from the close 24h earlier (80), not the first candle.
        assert_eq!(snapshot.price_change_pct_24h, Some(40.0));
        assert_eq!(snapshot.volume_24h, Some(24.0));
        assert_eq!(snapshot.high_24h, Some(113.0));
        assert_eq!(snapshot.low_24h, Some(99.0));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_market_snapshot_uses_exchange_specific_exchange_id() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=DOGE%2FUSDT">Binance</a>
                  <a href="/symbol_market_status?exchange_id=bitget-id&amp;symbol=DOGE%2FUSDT">Bitget</a>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Dogecoin": {
                    "enabled": true,
                    "pairs": ["DOGE/USDT"]
                }
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("should not query exchange universe"),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/bitget"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("should not query exchange universe"),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/DOGE(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/bitget-id/DOGE(%7C|\|)USDT/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "close": [0.08, 0.081],
                    "high": [0.081, 0.082],
                    "low": [0.079, 0.08],
                    "volume": [1200.0, 1400.0]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/DOGE(%7C|\|)USDT/1h/live$",
            ))
            .respond_with(ResponseTemplate::new(500).set_body_string("wrong exchange id"))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "bitget"))
            .and(query_param("symbol", "DOGE/USDT"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let snapshot = client
            .get_market_snapshot("bitget", "DOGE/USDT")
            .await
            .unwrap();
        assert_eq!(snapshot.exchange, "bitget");
        assert_eq!(snapshot.symbol, "DOGE/USDT");
        assert_eq!(snapshot.price, 0.081);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_market_snapshot_uses_legacy_ticker_when_dashboard_has_no_data() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/BTC(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/BTC(%7C|\|)USDT/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "error": "no data for BTC/USDT",
                "candles": {
                    "close": []
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .and(query_param("symbol", "BTC/USDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "last": 110.0,
                "high": 112.0,
                "low": 99.0,
                "baseVolume": 25.0,
                "percentage": 10.0
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let snapshot = client
            .get_market_snapshot("binance", "BTC/USDT")
            .await
            .unwrap();
        assert_eq!(snapshot.exchange, "binance");
        assert_eq!(snapshot.symbol, "BTC/USDT");
        assert_eq!(snapshot.price, 110.0);
        assert_eq!(snapshot.price_change_pct_24h, Some(10.0));
        assert_eq!(snapshot.volume_24h, Some(25.0));
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_market_snapshot_history_reads_dashboard_history_mode() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/BTC(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/BTC(%7C|\|)USDT/1h/history$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "time": ["26-04-19 10:00:00", "26-04-19 11:00:00", "26-04-19 12:00:00"],
                    "close": [100.0, 105.0, 110.0],
                    "high": [101.0, 106.0, 112.0],
                    "low": [99.0, 103.0, 107.0],
                    "volume": [10.0, 11.0, 12.0]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let history = client
            .get_market_snapshot_history("binance", "BTC/USDT", "1h")
            .await
            .unwrap();

        assert_eq!(history.len(), 3);
        assert_eq!(history[0].price, 100.0);
        assert_eq!(history[2].price, 110.0);
        assert_eq!(
            history[2].volume_24h, None,
            "three hourly candles do not span a day"
        );
        assert!(history[0].fetched_at > 1_700_000_000.0);
        assert!(history[2].fetched_at > history[0].fetched_at);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_history_uses_native_venue_contract_without_watched_cache() {
        let server = MockServer::start().await;
        Mock::given(method("GET")).and(path("/api/market/candles"))
            .and(query_param("exchange", "binance")).and(query_param("symbol", "BTC/USDT"))
            .and(query_param("time_frame", "1h"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange":"binance","symbol":"BTC/USDT","time_frame":"1h",
                "timestamp_unit":"seconds","timestamp_semantics":"candle_open",
                "closed_only":true,"simulated":false,
                "candles":{"time":[1700000000,1700003600],"close":[100,105],"high":[101,106],"low":[99,103],"volume":[10,12]}
            }))).expect(1).mount(&server).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let history = client
            .get_market_snapshot_history("binance", "BTC/USDT", "1h")
            .await
            .unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(
            history[0].fetched_at, 1700003600.0,
            "close is known at candle end"
        );
        assert_eq!(history[1].price, 105.0);
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_history_does_not_hide_venue_failure_with_dashboard_fallback() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/market/candles"))
            .respond_with(
                ResponseTemplate::new(503).set_body_string("Venue candle history unavailable"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        assert!(
            client
                .get_market_snapshot_history("binance", "BTC/USDT", "1h")
                .await
                .is_err()
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn bootstrap_keeps_partial_history_retryable_until_every_venue_recovers() {
        let server = MockServer::start().await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let requests = vec![
            ("binance".into(), "BTC/USDT".into(), "1h".into()),
            ("bitget".into(), "BTC/USDT".into(), "1h".into()),
        ];
        for recovered in [false, true] {
            server.reset().await;
            for venue in ["binance", "bitget"] {
                let response = if venue == "bitget" && !recovered {
                    ResponseTemplate::new(503)
                } else {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "exchange":venue,"symbol":"BTC/USDT","time_frame":"1h",
                        "timestamp_unit":"seconds","timestamp_semantics":"candle_open","closed_only":true,"simulated":false,
                        "candles":{"time":[1700000000],"close":[100]}
                    }))
                };
                Mock::given(method("GET"))
                    .and(path("/api/market/candles"))
                    .and(query_param("exchange", venue))
                    .respond_with(response)
                    .expect(1)
                    .mount(&server)
                    .await;
            }
            let batch = super::super::fetch_bootstrap_history(&client, requests.clone()).await;
            assert_eq!(batch.is_complete(), recovered);
            assert_eq!(batch.snapshots.len(), if recovered { 2 } else { 1 });
            assert_eq!(batch.failed_requests.len(), if recovered { 0 } else { 1 });
            server.verify().await;
        }
    }

    #[tokio::test]
    async fn octobot_client_schema_skips_known_missing_optional_watched_symbol_route() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/BTC(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .and(query_param("symbol", "BTC/USDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "last": 110.0,
                "high": 112.0,
                "low": 99.0,
                "baseVolume": 25.0,
                "percentage": 10.0
            })))
            .expect(2)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        client
            .get_market_snapshot("binance", "BTC/USDT")
            .await
            .unwrap();
        client
            .get_market_snapshot("binance", "BTC/USDT")
            .await
            .unwrap();
        let schema = client.api_schema_snapshot().await;
        assert!(
            schema
                .endpoints
                .iter()
                .find_map(|(key, endpoint)| {
                    key.contains("/dashboard/watched_symbol")
                        .then_some(endpoint.degraded)
                })
                .is_some_and(|degraded| degraded)
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_all_market_snapshots_rotates_exchange_symbol_subset_offsets() {
        let server = MockServer::start().await;

        let exchange_symbols = (1..=20)
            .map(|index| format!("S{index:02}/USDT"))
            .collect::<Vec<_>>();

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!(exchange_symbols)))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/S03(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/.*$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .with_priority(10)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/.*/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "close": [1.0, 1.01],
                    "high": [1.01, 1.02],
                    "low": [0.99, 1.0],
                    "volume": [100.0, 120.0]
                }
            })))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let _ = client.get_all_market_snapshots(&[], &[], 2).await;
        let _ = client.get_all_market_snapshots(&[], &[], 2).await;
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_all_market_snapshots_cools_down_unavailable_symbols() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!(["BAD/USDT", "GOOD/USDT"])),
            )
            .expect(2)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/BAD(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/GOOD(%7C|\|)USDT$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/BAD(%7C|\|)USDT/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "error": "No data"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .and(query_param("symbol", "BAD/USDT"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/GOOD(%7C|\|)USDT/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "close": [1.0, 1.05],
                    "high": [1.01, 1.06],
                    "low": [0.99, 1.0],
                    "volume": [100.0, 120.0]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let first = client.get_all_market_snapshots(&[], &[], 1).await;
        assert_eq!(first.len(), 0);
        let second = client.get_all_market_snapshots(&[], &[], 1).await;
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].symbol, "GOOD/USDT");
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_all_market_snapshots_prefers_market_status_symbols_over_exchange_universe()
     {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"
                <html><body>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                  <a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=DOGE%2FUSDT">Binance : NEUTRAL (Indexing 6 coins)</a>
                </body></html>
                "#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("should not query exchange universe"),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/.*$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/.*/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "close": [1.0, 1.05],
                    "high": [1.01, 1.06],
                    "low": [0.99, 1.0],
                    "volume": [100.0, 120.0]
                }
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .respond_with(ResponseTemplate::new(404))
            .expect(2)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let snapshots = client.get_all_market_snapshots(&[], &[], 100).await;
        assert_eq!(snapshots.len(), 2);
        assert!(
            snapshots
                .iter()
                .any(|snapshot| snapshot.symbol == "BTC/USDT")
        );
        assert!(
            snapshots
                .iter()
                .any(|snapshot| snapshot.symbol == "DOGE/USDT")
        );
        assert!(
            snapshots
                .iter()
                .all(|snapshot| snapshot.symbol == "BTC/USDT" || snapshot.symbol == "DOGE/USDT")
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_all_market_snapshots_caps_to_hard_limit_with_sliding_window() {
        let server = MockServer::start().await;

        let symbols = (1..=30)
            .map(|index| format!("S{index:02}/USDT"))
            .collect::<Vec<_>>();
        let trading_html = {
            let rows = symbols
                .iter()
                .map(|symbol| {
                    let encoded = symbol.replace('/', "%2F");
                    format!(
                        "<a href=\"/symbol_market_status?exchange_id=binance-id&amp;symbol={encoded}\">Binance : NEUTRAL (Indexing 30 coins)</a>"
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            format!("<html><body>{rows}</body></html>")
        };

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(trading_html))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("exchange universe unavailable"),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/.*$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/.*/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candles": {
                    "close": [1.0, 1.05],
                    "high": [1.01, 1.06],
                    "low": [0.99, 1.0],
                    "volume": [100.0, 120.0]
                }
            })))
            .expect(40)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .respond_with(ResponseTemplate::new(404))
            .expect(8)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let first = client.get_all_market_snapshots(&[], &[], 100).await;
        let second = client.get_all_market_snapshots(&[], &[], 100).await;

        assert_eq!(
            first.len(),
            crate::trading::octobot::OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT
        );
        assert_eq!(
            second.len(),
            crate::trading::octobot::OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT
        );

        let first_symbols = first
            .iter()
            .map(|snapshot| snapshot.symbol.clone())
            .collect::<std::collections::HashSet<_>>();
        let second_symbols = second
            .iter()
            .map(|snapshot| snapshot.symbol.clone())
            .collect::<std::collections::HashSet<_>>();
        let combined = first_symbols
            .union(&second_symbols)
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            combined.len(),
            symbols.len(),
            "sliding window should traverse full symbol universe across cycles while each cycle remains hard-capped"
        );

        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_get_all_market_snapshots_limits_unknown_symbol_probes_per_exchange() {
        let server = MockServer::start().await;

        let exchange_symbols = (1..=20)
            .map(|index| format!("S{index:02}/USDT"))
            .collect::<Vec<_>>();

        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!(exchange_symbols)))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/dashboard/watched_symbol/.*$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_id": "binance-id",
                "time_frame": "1h"
            })))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/dashboard/currency_price_graph_update/binance-id/.*/1h/live$",
            ))
            .and(query_param("display_orders", "false"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "error": "No data"
            })))
            .expect(8)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .and(query_param("exchange", "binance"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let snapshots = client.get_all_market_snapshots(&[], &[], 100).await;
        assert!(snapshots.is_empty());
        server.verify().await;
    }

    #[tokio::test]
    async fn octobot_client_logs_update_schema_hints() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/logs"))
            .respond_with(ResponseTemplate::new(404))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/logs"))
            .and(query_param("format", "json"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "Time\tLevel\tSource\tMessage\n\
                 2026-05-06 06:06:00\tWARNING\tAIToolsTeamManagerAgentProducer\t3 validation errors for ManagerToolCall tool_name Field required arguments Field required agent_name Extra inputs\n\
                 2026-05-06 06:04:10\tWARNING\tAIIndexTradingModeConsumer\tMissingMinimalExchangeTradeVolume {'cost': {'min': 5.0, 'max': 9000000.0}}\n",
            ))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let logs = client.get_recent_logs(10).await.unwrap();
        assert_eq!(logs.len(), 2);
        let schema = client.api_schema_snapshot().await;
        assert!(
            schema
                .semantic_hints
                .contains_key("manager_tool_call_shape")
        );
        assert_eq!(schema.numeric_hints.get("micro_trade_min_usd"), Some(&5.0));
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // Helper: build an OctoBot-format backtest report response body.
    // -----------------------------------------------------------------------
    fn octobot_report_body(profit_pct: f64, market_pct: f64, trades: usize) -> serde_json::Value {
        serde_json::json!({
            "report": {
                "bot_report": {
                    "profitability": { "binance": profit_pct },
                    "market_average_profitability": { "binance": market_pct },
                    "reference_market": "USDT",
                    "trading_mode": "GailStrategyMode",
                    "starting_portfolio": { "binance": { "USDT": 1000.0 } },
                    "end_portfolio": {
                        "binance": {
                            "USDT": 1000.0 * (1.0 + profit_pct / 100.0)
                        }
                    }
                },
                "symbol_report": [],
                "chart_identifiers": [
                    {
                        "symbol": "BTC/USDT",
                        "exchange_id": "binance",
                        "exchange_name": "binance",
                        "time_frames": ["1h"]
                    }
                ],
                "errors_count": 0
            },
            "trades": serde_json::Value::Array(
                (0..trades).map(|i| serde_json::json!({
                    "id": i.to_string(),
                    "symbol": "BTC/USDT",
                    "side": if i % 2 == 0 { "buy" } else { "sell" },
                    "amount": 0.001
                })).collect()
            )
        })
    }

    // -----------------------------------------------------------------------
    // OctoBot client: start_backtest sends correct POST
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_client_start_request_format() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let req = BacktestStartRequest {
            files: vec!["user/backtesting/collector/binance_BTC_USDT_1h.data".to_string()],
            start_timestamp: Some(1_700_000_000_000),
            end_timestamp: Some(1_702_678_400_000),
            enable_logs: false,
        };
        let result = client.start_backtest(&req).await;
        assert!(
            result.is_ok(),
            "start_backtest should succeed: {:?}",
            result
        );
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // OctoBot client: get_backtest_report parses a full report
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_client_get_report_parses_profitability() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(12.34, 5.0, 8)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let report = client.get_backtest_report().await;
        assert!(
            report.is_ok(),
            "get_backtest_report should succeed: {:?}",
            report
        );
        let report = report.unwrap();
        assert!(report.is_some(), "report should be present (non-empty)");
        let report = report.unwrap();
        assert!(
            (report.best_profitability().unwrap() - 12.34).abs() < 0.01,
            "profitability should be 12.34, got {:?}",
            report.best_profitability()
        );
        assert_eq!(report.total_trades, 8);
        assert!(report.symbols.contains(&"BTC/USDT".to_string()));
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // OctoBot client: get_backtest_report returns None on empty body
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_client_empty_report_returns_none() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client.get_backtest_report().await;
        assert!(result.is_ok());
        assert!(result.unwrap().is_none(), "empty object should return None");
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_html_report_response_returns_none() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string("<!doctype html><html><body>backtesting page</body></html>"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client.get_backtest_report().await;
        assert!(
            result.is_ok(),
            "html backtest response should be treated as pending: {result:?}"
        );
        assert!(result.unwrap().is_none());
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_none_portfolio_report_error_returns_none() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(500)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        "AttributeError: 'NoneType' object has no attribute 'portfolio'",
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let result = client.get_backtest_report().await;
        assert!(
            result.is_ok(),
            "known OctoBot NoneType portfolio error should be treated as pending: {result:?}"
        );
        assert!(result.unwrap().is_none());
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // OctoBot client: get_backtest_run_id
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_client_get_run_id() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 42 })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let run_id = client.get_backtest_run_id().await;
        assert_eq!(run_id.unwrap(), Some(42));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_get_run_id_accepts_raw_numeric_body() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(ResponseTemplate::new(200).set_body_json(42))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let run_id = client.get_backtest_run_id().await;
        assert_eq!(run_id.unwrap(), Some(42));
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // OctoBot client: list_backtest_data_files
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_client_list_data_files() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                "user/backtesting/collector/binance_BTC_USDT_1h.data",
                "user/backtesting/collector/binance_ETH_USDT_1h.data"
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(files.len(), 2);
        assert!(files[0].contains("BTC_USDT"));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_accepts_wrapped_json() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data_files": [
                    "user/backtesting/collector/binance_BTC_USDT_1h.data",
                    "user/backtesting/collector/binance_ETH_USDT_1h.data"
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.iter().any(|file| file.contains("BTC_USDT")));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_parses_html_backtesting_page() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"<input type="checkbox" class="dataFileCheckbox" data-file="user/backtesting/collector/binance_BTC_USDT_1h.data">"#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(
            files,
            vec!["user/backtesting/collector/binance_BTC_USDT_1h.data"]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_accepts_plain_collector_filenames() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"<input type="checkbox" class="dataFileCheckbox" data-file="ExchangeHistoryDataCollector_1779190560.6877387.data">"#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(
            files,
            vec!["ExchangeHistoryDataCollector_1779190560.6877387.data"]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_ignores_non_backtesting_data_assets() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"
                        <script src="https://cdn.datatables.net/2.0.8/css/dataTables.data"></script>
                        <td>user/backtesting/collector/binance_BTC_USDT_1h.data</td>
                        "#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(
            files,
            vec!["user/backtesting/collector/binance_BTC_USDT_1h.data"]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_ignores_partial_dot_data_tokens_from_cdn_hosts() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"
                        <link rel="stylesheet" href="https://cdn.datatables.net/2.0.8/css/dataTables.dataTables.min.css">
                        <td>ExchangeHistoryDataCollector_1779194074.4955919.data</td>
                        "#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(
            files,
            vec!["ExchangeHistoryDataCollector_1779194074.4955919.data"]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_list_data_files_prefers_data_collector_page_when_available() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string("<html><body>No explicit list endpoint</body></html>"),
            )
            .expect(0)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/data_collector"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"<td>user/backtesting/collector/binance_ETH_USDT_1h.data</td>"#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let files = client.list_backtest_data_files().await.unwrap();
        assert_eq!(
            files,
            vec!["user/backtesting/collector/binance_ETH_USDT_1h.data"]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_client_start_data_collector_request_format() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/data_collector"))
            .and(query_param("action_type", "start_collector"))
            .and(body_string_contains("\"exchange\":\"binance\""))
            .and(body_string_contains("\"symbols\":[\"BTC/USDT\"]"))
            .and(body_string_contains("\"time_frames\":[\"1h\"]"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json("Historical data collection started."),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let started = client
            .start_data_collector(
                "binance",
                &["BTC/USDT".to_string()],
                &["1h".to_string()],
                Some(1_700_000_000_000),
                Some(1_700_086_400_000),
            )
            .await;
        assert!(
            started.is_ok(),
            "start_data_collector should succeed: {started:?}"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_uses_cached_catalog_when_discovery_fails() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(500).set_body_string("not available"))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains("binance_BTC_USDT_1h.data"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 77 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(6.0, 2.0, 9)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        std::fs::write(
            &catalog_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "files": ["user/backtesting/collector/binance_BTC_USDT_1h.data"],
                "updated_at": 1_700_000_000.0
            }))
            .expect("catalog json"),
        )
        .expect("write catalog");

        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: false,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(77));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_skips_discovery_when_catalog_is_fresh() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(500).set_body_string("should not be called"))
            .expect(0)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains("binance_BTC_USDT_1h.data"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 123 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(3.0, 1.0, 5)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        let updated_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_secs_f64();
        std::fs::write(
            &catalog_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "files": ["user/backtesting/collector/binance_BTC_USDT_1h.data"],
                "updated_at": updated_at
            }))
            .expect("catalog json"),
        )
        .expect("write catalog");

        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_data_catalog_refresh_seconds: 3_600,
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: false,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(123));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_starts_collector_when_no_files_available() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string("<html><body>No data files yet</body></html>"),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/data_collector"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string("<html><body>collector page</body></html>"),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/data_collector"))
            .and(query_param("action_type", "start_collector"))
            .and(body_string_contains("\"symbols\":[\"BTC/USDT\"]"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json("Historical data collection started."),
            )
            .expect(1)
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: true,
            backtest_data_collection_exchange: "binance".to_string(),
            backtest_data_collection_time_frames: vec!["1h".to_string()],
            backtest_data_collection_cooldown_seconds: 300,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Incomplete);
        assert!(
            summary
                .notes
                .contains("started OctoBot historical data collection"),
            "summary notes should mention collector start: {}",
            summary.notes
        );
        let persisted_catalog = std::fs::read_to_string(catalog_path).expect("catalog persisted");
        assert!(
            persisted_catalog.contains("last_collection_requested_at"),
            "catalog should include collection request timestamp"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_uses_generic_collector_files_without_retriggering_collection()
     {
        let server = MockServer::start().await;
        let fresh_collector_file = format!(
            "ExchangeHistoryDataCollector_{}.data",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("unix epoch")
                .as_secs_f64()
                + 60.0
        );

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(format!(r#"<td>{fresh_collector_file}</td>"#)),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/data_collector"))
            .and(query_param("action_type", "start_collector"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json("Historical data collection started."),
            )
            .expect(0)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains(fresh_collector_file.clone()))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 88 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(4.0, 2.0, 6)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: true,
            backtest_data_collection_exchange: "binance".to_string(),
            backtest_data_collection_time_frames: vec!["1h".to_string()],
            backtest_data_collection_cooldown_seconds: 300,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(88));
        assert!(
            !summary
                .notes
                .contains("started OctoBot historical data collection"),
            "collector should not be retriggered when generic collector files are available: {}",
            summary.notes
        );
        let persisted_catalog = std::fs::read_to_string(catalog_path).expect("catalog persisted");
        assert!(
            persisted_catalog.contains(fresh_collector_file.as_str()),
            "catalog should persist discovered generic collector file names"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_refreshes_stale_discovered_files_without_blocking() {
        let server = MockServer::start().await;
        let stale_collector_file = "ExchangeHistoryDataCollector_1700000000.0.data";

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(format!(r#"<td>{stale_collector_file}</td>"#)),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/data_collector"))
            .and(query_param("action_type", "start_collector"))
            .and(body_string_contains("\"symbols\":[\"BTC/USDT\"]"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json("Historical data collection started."),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains(stale_collector_file))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 93 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(4.2, 2.0, 6)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: true,
            backtest_data_collection_exchange: "binance".to_string(),
            backtest_data_collection_time_frames: vec!["1h".to_string()],
            backtest_data_collection_cooldown_seconds: 300,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(93));
        let persisted_catalog = std::fs::read_to_string(catalog_path).expect("catalog persisted");
        assert!(
            persisted_catalog.contains(stale_collector_file),
            "catalog should persist stale discovered files"
        );
        assert!(
            persisted_catalog.contains("last_collection_requested_at"),
            "catalog should record stale-data collection refresh timestamp"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_refreshes_stale_cached_files_without_blocking() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(500).set_body_string("not available"))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/data_collector"))
            .and(query_param("action_type", "start_collector"))
            .and(body_string_contains("\"symbols\":[\"BTC/USDT\"]"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json("Historical data collection started."),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains(
                "user/backtesting/collector/binance_BTC_USDT_1h_1710000000_1710100000.data",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 91 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(4.5, 2.0, 7)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        std::fs::write(
            &catalog_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "files": ["user/backtesting/collector/binance_BTC_USDT_1h_1710000000_1710100000.data"],
                "updated_at": 1_700_000_000.0
            }))
            .expect("catalog json"),
        )
        .expect("write catalog");

        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: true,
            backtest_data_collection_exchange: "binance".to_string(),
            backtest_data_collection_time_frames: vec!["1h".to_string()],
            backtest_data_collection_cooldown_seconds: 300,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(91));
        let persisted_catalog = std::fs::read_to_string(catalog_path).expect("catalog persisted");
        assert!(
            persisted_catalog.contains("last_collection_requested_at"),
            "catalog should record stale-data collection refresh timestamp"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_run_with_config_retries_other_subsets_after_missing_timeframe_error() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/data_collector"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html; charset=utf-8")
                    .set_body_string(
                        r#"
                        <td>ExchangeHistoryDataCollector_1779200000.0.data</td>
                        <td>ExchangeHistoryDataCollector_1779190000.0.data</td>
                        "#,
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_data_files"))
            .respond_with(ResponseTemplate::new(500).set_body_string("unused"))
            .expect(0)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains(
                "ExchangeHistoryDataCollector_1779200000.0.data",
            ))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("Missing time frame in data file: 1h"),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .and(body_string_contains(
                "ExchangeHistoryDataCollector_1779190000.0.data",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 92 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(5.0, 2.0, 8)),
            )
            .mount(&server)
            .await;

        let temp = tempdir().expect("tempdir");
        let catalog_path = temp.path().join("backtest_data_catalog.json");
        let mut config = TradingConfig {
            data_path: temp
                .path()
                .join("trading_state.json")
                .to_string_lossy()
                .to_string(),
            backtest_data_catalog_path: catalog_path.to_string_lossy().to_string(),
            backtest_symbols: vec!["BTC/USDT".to_string()],
            backtest_data_collection_enabled: false,
            ..TradingConfig::default()
        };
        config.normalize();

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 1.0, Duration::from_millis(1), 5);
        let summary = engine.run_with_config(&config).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(92));
        assert_eq!(summary.profitability_pct, Some(5.0));
        assert!(
            summary.notes.contains("successful_subsets=1/2"),
            "summary should aggregate subset retries: {}",
            summary.notes
        );
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // BacktestEngine: full run with mock OctoBot — profitable approach
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_engine_full_run_profitable_approach() {
        let server = MockServer::start().await;

        // 1. Start backtest → 200 OK
        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        // 2. Run ID
        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 7 })),
            )
            .mount(&server)
            .await;

        // 3. Report (returns immediately — no polling delay needed in test)
        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(8.5, 3.2, 15)),
            )
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        // Use 1 ms poll interval and 5 max polls so the test is fast.
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);

        let req = BacktestStartRequest::default();
        let summary = engine.run(&req).await;

        assert_eq!(
            summary.assessment,
            ApproachAssessment::Viable,
            "8.5% return should be viable (threshold=0.0): notes={}",
            summary.notes
        );
        assert!(summary.profitability_pct.unwrap() > 0.0);
        assert_eq!(summary.beats_market, Some(true));
        assert_eq!(summary.total_trades, 15);
        assert_eq!(summary.run_id, Some(7));
        assert!(!summary.notes.is_empty());
    }

    // -----------------------------------------------------------------------
    // BacktestEngine: unprofitable approach is correctly assessed
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_engine_full_run_unprofitable_approach() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": null })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(-15.0, 4.0, 5)),
            )
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let req = BacktestStartRequest::default();
        let summary = engine.run(&req).await;

        assert_eq!(
            summary.assessment,
            ApproachAssessment::Unprofitable,
            "−15% return should be unprofitable"
        );
        assert!(summary.profitability_pct.unwrap() < 0.0);
        assert_eq!(summary.run_id, None, "null run_id should be None");
    }

    // -----------------------------------------------------------------------
    // BacktestEngine: OctoBot returns an error on start
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_engine_start_failure_returns_incomplete() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(500).set_body_string("\"Internal server error\""))
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let req = BacktestStartRequest::default();
        let summary = engine.run(&req).await;

        assert_eq!(summary.assessment, ApproachAssessment::Incomplete);
        assert!(summary.notes.contains("start failed"));
        server.verify().await;
    }

    #[tokio::test]
    async fn backtest_engine_already_running_reuses_existing_run() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(
                ResponseTemplate::new(500).set_body_string("\"A backtesting is already running\""),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 123 })),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(octobot_report_body(7.0, 2.0, 9)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 5);
        let req = BacktestStartRequest::default();
        let summary = engine.run(&req).await;

        assert_eq!(summary.assessment, ApproachAssessment::Viable);
        assert_eq!(summary.run_id, Some(123));
        assert!(summary.notes.contains("Profitable"));
        server.verify().await;
    }

    // -----------------------------------------------------------------------
    // BacktestEngine: times out when OctoBot keeps returning empty report
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_engine_times_out_when_no_report_ready() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 1 })),
            )
            .mount(&server)
            .await;

        // Always return empty report (still running).
        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        // 3 polls with 1 ms interval → quick timeout.
        let engine = BacktestEngine::with_poll_params(client, 0.0, Duration::from_millis(1), 3);
        let req = BacktestStartRequest::default();
        let summary = engine.run(&req).await;

        assert_eq!(summary.assessment, ApproachAssessment::Incomplete);
        assert!(summary.notes.contains("timed out"));
    }

    // -----------------------------------------------------------------------
    // BacktestSummary: stored in SharedTradingState via record_backtest
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_summary_stored_in_state() {
        let state = SharedTradingState::new(100, 50);

        let summary = BacktestSummary::incomplete("unit test");
        {
            let mut s = state.0.lock().await;
            s.record_backtest(summary.clone());
        }

        let s = state.0.lock().await;
        assert!(s.last_backtest.is_some());
        assert_eq!(s.backtest_history.len(), 1);
        assert_eq!(
            s.last_backtest.as_ref().unwrap().assessment,
            ApproachAssessment::Incomplete
        );
    }

    // -----------------------------------------------------------------------
    // BacktestSummary: ring buffer enforces max 20 entries
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn backtest_history_ring_enforces_size() {
        let state = SharedTradingState::new(100, 50);
        {
            let mut s = state.0.lock().await;
            for i in 0..25u64 {
                s.record_backtest(BacktestSummary::incomplete(format!("run {i}")));
            }
        }
        let s = state.0.lock().await;
        assert!(
            s.backtest_history.len() <= 20,
            "backtest history should be capped at 20, got {}",
            s.backtest_history.len()
        );
    }

    // -----------------------------------------------------------------------
    // status_snapshot reflects last backtest assessment
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn status_snapshot_includes_backtest_assessment() {
        let state = SharedTradingState::new(100, 50);
        {
            let mut s = state.0.lock().await;
            s.record_backtest(BacktestSummary::incomplete("test snapshot"));
        }
        let s = state.0.lock().await;
        let snapshot = s.status_snapshot(true);
        assert_eq!(
            snapshot.last_backtest_assessment.as_deref(),
            Some("incomplete")
        );
        assert!(snapshot.last_backtest_at.is_some());
    }

    #[test]
    fn advisor_round_deadline_preserves_provider_completion_margin() {
        let mut config = TradingConfig {
            advisor_timeout_seconds: 700.0,
            advisor_round_timeout_seconds: 45.0,
            ..TradingConfig::default()
        };
        config.normalize();
        assert_eq!(config.advisor_round_timeout_seconds, 730.0);
        assert!(config.advisor_round_timeout_seconds > config.advisor_timeout_seconds);
    }

    // -----------------------------------------------------------------------
    // A sample BTC/USDT trending-up approach proves viable via backtest
    //
    // This test proves the end-to-end capability: given a mock OctoBot that
    // returns a profitable backtest result for a trend-following strategy, the
    // engine correctly classifies the approach as Viable and the result is
    // surfaced in the trading state.
    // -----------------------------------------------------------------------
    #[tokio::test]
    async fn sample_btc_trending_approach_proves_viable() {
        let server = MockServer::start().await;

        // Simulate OctoBot running a 30-day BTC/USDT trend-following backtest
        // that returned +9.2% vs +4.8% market average — a clear alpha of ~4.4%.
        let report = octobot_report_body(9.2, 4.8, 22);

        Mock::given(method("POST"))
            .and(path("/backtesting"))
            .and(query_param("action_type", "start_backtesting"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"Backtesting started\""))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting_run_id"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "backtesting_id": 99 })),
            )
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/backtesting"))
            .and(query_param("update_type", "backtesting_report"))
            .respond_with(ResponseTemplate::new(200).set_body_json(report))
            .mount(&server)
            .await;

        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let engine = BacktestEngine::with_poll_params(
            client,
            0.0, // threshold: any positive return is viable
            Duration::from_millis(1),
            5,
        );

        // Build a request representing a 30-day lookback for BTC/USDT.
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        let req = BacktestStartRequest {
            files: vec![], // let OctoBot choose data
            start_timestamp: Some(now_ms - 30 * 86_400_000),
            end_timestamp: Some(now_ms),
            enable_logs: false,
        };

        let summary = engine.run(&req).await;

        // --- Prove the approach is viable ---
        assert_eq!(
            summary.assessment,
            ApproachAssessment::Viable,
            "BTC trend-following over 30 days returned +9.2% — should be viable"
        );
        assert!(
            summary.profitability_pct.unwrap() > 0.0,
            "Profitability must be positive: {:?}",
            summary.profitability_pct
        );
        assert_eq!(
            summary.beats_market,
            Some(true),
            "Strategy should beat market (+9.2% vs +4.8%)"
        );
        assert_eq!(
            summary.total_trades, 22,
            "Should record all 22 simulated trades"
        );
        assert!(summary.symbols.contains(&"BTC/USDT".to_string()));
        assert_eq!(summary.run_id, Some(99));
        assert!(
            !summary.notes.is_empty(),
            "Notes should describe the result"
        );

        // --- Persist to state and verify surfaced correctly ---
        let state = SharedTradingState::new(100, 50);
        {
            let mut s = state.0.lock().await;
            s.record_backtest(summary);
        }
        let s = state.0.lock().await;
        let snap = s.status_snapshot(true);
        assert_eq!(snap.last_backtest_assessment.as_deref(), Some("viable"));
        assert!(snap.last_backtest_at.is_some());

        server.verify().await;
    }

    // =======================================================================
    // Market coverage regressions from the 1 Dec 2026 production logs:
    // discovery universe, venue 24h statistics and quote-currency volume.
    // =======================================================================

    use crate::trading::venue_tickers::{VenueTicker, VenueTickerBook, VenueTickerClient};

    const DEC_1_NOW: f64 = 1_796_159_708.0;

    fn listed_exchange(name: &str, symbols: &[&str]) -> OctobotExchange {
        OctobotExchange {
            name: name.to_string(),
            enabled: true,
            market_status_symbols: Vec::new(),
            symbols: symbols.iter().map(|symbol| symbol.to_string()).collect(),
        }
    }

    fn quote_volume_ticker(quote_volume: f64, observed_at: f64) -> VenueTicker {
        VenueTicker {
            last_price: 1.0,
            price_change_pct_24h: Some(1.0),
            base_volume_24h: Some(quote_volume),
            quote_volume_24h: Some(quote_volume),
            high_24h: Some(1.1),
            low_24h: Some(0.9),
            observed_at,
        }
    }

    fn ticker_book(entries: &[(&str, f64)]) -> std::sync::Arc<VenueTickerBook> {
        std::sync::Arc::new(VenueTickerBook::from_entries(
            DEC_1_NOW,
            entries.iter().map(|(symbol, volume)| {
                (
                    symbol.to_string(),
                    quote_volume_ticker(*volume, DEC_1_NOW - 2.0),
                )
            }),
        ))
    }

    /// Regression: discovery scored an alphabetical "T" window (TMFB, TAO,
    /// THETA...) plus dust holdings. It must instead pick the most liquid
    /// unheld spot pairs, behind the stablecoin, leveraged-token, derivative
    /// and stale-listing filters.
    #[test]
    fn discovery_universe_ranks_unheld_listed_pairs_by_quote_volume() {
        let exchanges = vec![
            listed_exchange(
                "binance",
                &[
                    "BTC/USDT",
                    "LINK/USDT",
                    "TAO/USDT",
                    "TMFB/USDT",
                    "TUSD/USDT",
                    "BTC3L/USDT",
                    "ETHUP/USDT",
                    "ETHDOWN/USDT",
                    "JUP/USDT",
                    "SYRUP/USDT",
                    "LINK/BTC",
                    "SOL/USDT:USDT",
                    "STALE/USDT",
                    "WLD/USDT",
                    "AVAX/USDT",
                ],
            ),
            listed_exchange(
                "bitget",
                &[
                    "LINK/USDT",
                    "AVAX/USDT",
                    "PEPE/USDT",
                    "ANKR/USDT",
                    "UNPRICED/USDT",
                ],
            ),
            OctobotExchange {
                enabled: false,
                ..listed_exchange("kucoin", &["DOGE/USDT"])
            },
        ];
        // STALE has the most volume but the venue stopped updating it a day
        // ago, as it does for a delisted pair.
        let binance = {
            let mut entries = [
                ("BTC/USDT", 1.49e9),
                ("LINK/USDT", 9.0e7),
                ("TAO/USDT", 3.0e7),
                ("TMFB/USDT", 2.0e4),
                ("TUSD/USDT", 5.0e8),
                ("BTC3L/USDT", 1.0e8),
                ("ETHUP/USDT", 1.0e8),
                ("ETHDOWN/USDT", 1.0e8),
                ("JUP/USDT", 4.0e7),
                ("SYRUP/USDT", 3.5e7),
                ("WLD/USDT", 6.0e7),
                ("AVAX/USDT", 5.0e7),
            ]
            .into_iter()
            .map(|(symbol, volume)| {
                (
                    symbol.to_string(),
                    quote_volume_ticker(volume, DEC_1_NOW - 2.0),
                )
            })
            .collect::<Vec<_>>();
            entries.push((
                "STALE/USDT".to_string(),
                quote_volume_ticker(9.0e9, DEC_1_NOW - 86_400.0),
            ));
            std::sync::Arc::new(VenueTickerBook::from_entries(DEC_1_NOW, entries))
        };
        let bitget = ticker_book(&[
            ("LINK/USDT", 2.0e7),
            ("AVAX/USDT", 8.0e7),
            ("PEPE/USDT", 7.0e7),
            ("ANKR/USDT", 5.0e7),
        ]);
        let books = HashMap::from([
            ("binance".to_string(), binance),
            ("bitget".to_string(), bitget),
        ]);
        let portfolio = make_portfolio_with_balances(
            &[
                ("BTC", 0.0001, 0.0001, Some(6.0)),
                ("ANKR", 10.0, 10.0, Some(0.1)),
                ("USDT", 26.7, 26.7, Some(26.7)),
            ],
            Some(224.0),
        );

        let (ranked, _) = crate::trading::rank_discovery_universe(
            &exchanges,
            &books,
            &portfolio,
            &[],
            6,
            DEC_1_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &AssetExclusions::default(),
                max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            },
        );
        let picked = ranked
            .iter()
            .map(|(exchange, symbol, _)| format!("{exchange}:{symbol}"))
            .collect::<Vec<_>>();
        assert_eq!(
            picked,
            vec![
                "binance:LINK/USDT",
                "bitget:AVAX/USDT",
                "bitget:PEPE/USDT",
                "binance:WLD/USDT",
                "binance:JUP/USDT",
                "binance:SYRUP/USDT",
            ],
            "held BTC/ANKR, TUSD, leveraged tokens, LINK/BTC, the derivative, the stale \
             listing and the lower-volume duplicate venues are all excluded"
        );

        let (restricted, _) = crate::trading::rank_discovery_universe(
            &exchanges,
            &books,
            &portfolio,
            &["TAO/USDT".to_string()],
            6,
            DEC_1_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &AssetExclusions::default(),
                max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            },
        );
        assert_eq!(
            restricted.len(),
            1,
            "target_currencies still restricts the universe"
        );
        assert_eq!(restricted[0].1, "TAO/USDT");
    }

    #[test]
    fn leveraged_token_filter_keeps_ordinary_up_tokens() {
        let listed = [
            "ETHUP", "ETHDOWN", "JUP", "SYRUP", "BTC3L", "ETH5S", "XRPBULL",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<std::collections::HashSet<_>>();
        for leveraged in ["ETHUP", "ETHDOWN", "BTC3L", "ETH5S", "XRPBULL", "ADABEAR"] {
            assert!(
                crate::trading::is_leveraged_token(leveraged, &listed),
                "{leveraged} is a leveraged token"
            );
        }
        for spot in [
            "JUP", "SYRUP", "SETUP", "C98", "1000SATS", "BEAR", "UP", "A8",
        ] {
            assert!(
                !crate::trading::is_leveraged_token(spot, &listed),
                "{spot} is a spot token"
            );
        }
    }

    /// Regression: 13 of 20 "non-portfolio" scorecards were dust holdings.
    /// Unheld markets take the pool first; dust only fills spare slots.
    #[test]
    fn discovery_pool_prefers_unheld_markets_over_dust_top_ups() {
        let portfolio = make_portfolio_with_balances(
            &[
                ("MEME", 1_000.0, 1_000.0, Some(0.3)),
                ("USDT", 26.7, 26.7, Some(26.7)),
            ],
            Some(27.0),
        );
        let mut meme = make_snapshot("bitget", "MEME/USDT", 0.0003, 9.0, 1.2e10);
        meme.microstructure.quote_volume_24h = Some(3.6e6);
        let link = make_snapshot("binance", "LINK/USDT", 12.0, 1.0, 7.5e6);
        let tusd = make_snapshot("binance", "TUSD/USDT", 1.0, 0.01, 5.0e8);
        let snapshots = vec![meme, link, tusd];

        let one = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            1,
            12.0,
            &HashMap::new(),
            &AssetExclusions::default(),
        );
        assert_eq!(
            one.iter().map(|s| s.symbol.as_str()).collect::<Vec<_>>(),
            vec!["LINK/USDT"],
            "a bigger mover that is held dust must not displace an unheld market"
        );
        let three = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            3,
            12.0,
            &HashMap::new(),
            &AssetExclusions::default(),
        );
        assert_eq!(
            three.iter().map(|s| s.symbol.as_str()).collect::<Vec<_>>(),
            vec!["LINK/USDT", "MEME/USDT"],
            "dust stays reviewable for a top-up; a stablecoin base never enters"
        );
    }

    async fn mount_octobot_universe(server: &MockServer, symbols: serde_json::Value) {
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "exchange_name": "binance",
                "exchange_id": "binance-id"
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_config_currency"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "Bitcoin": {"enabled": true, "pairs": ["BTC/USDT"]}
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/get_all_symbols/binance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(symbols))
            .mount(server)
            .await;
        for (symbol, price) in [
            ("BTC/USDT", 60_280.0),
            ("LINK/USDT", 12.0),
            ("AAVE/USDT", 150.0),
            ("ZZZ/USDT", 0.5),
        ] {
            Mock::given(method("GET"))
                .and(path("/api/market/ticker"))
                .and(query_param("symbol", symbol))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "symbol": symbol, "last": price, "timestamp": DEC_1_NOW * 1_000.0
                })))
                .mount(server)
                .await;
        }
    }

    /// End to end against mocked OctoBot and venue APIs: the discovery sample
    /// is the venue's most liquid unheld pairs, fetched from OctoBot as
    /// explicit targets, not the next alphabetical window.
    #[tokio::test]
    async fn discovery_fetches_the_most_liquid_unheld_pairs_from_octobot() {
        let server = MockServer::start().await;
        mount_octobot_universe(
            &server,
            json!(["AAVE/USDT", "BTC/USDT", "LINK/USDT", "ZZZ/USDT"]),
        )
        .await;
        let close_time = (crate::trading::now_ts() * 1_000.0) as u64;
        Mock::given(method("GET"))
            .and(path("/api/v3/ticker/24hr"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTCUSDT", "lastPrice": "60280", "openPrice": "58750",
                 "quoteVolume": "1492503389", "closeTime": close_time},
                {"symbol": "LINKUSDT", "lastPrice": "12", "openPrice": "11.5",
                 "quoteVolume": "90000000", "closeTime": close_time},
                {"symbol": "AAVEUSDT", "lastPrice": "150", "openPrice": "149",
                 "quoteVolume": "70000000", "closeTime": close_time},
                {"symbol": "ZZZUSDT", "lastPrice": "0.5", "openPrice": "0.5",
                 "quoteVolume": "1000", "closeTime": close_time}
            ])))
            .expect(1)
            .mount(&server)
            .await;
        let octobot = OctobotClient::new(&server.uri(), None, 5.0);
        let venue = VenueTickerClient::new(
            true,
            &HashMap::from([("binance".to_string(), server.uri())]),
            120.0,
            5.0,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        let config = TradingConfig {
            token_discovery_snapshot_limit: 2,
            ..default_config()
        };
        let portfolio = make_portfolio(224.0); // holds BTC

        let (snapshots, source, _) = crate::trading::fetch_discovery_snapshots(
            &config,
            &octobot,
            &venue,
            &portfolio,
            &[],
            &[],
            &AssetExclusions::default(),
        )
        .await;
        let mut symbols = snapshots
            .iter()
            .map(|snapshot| snapshot.symbol.as_str())
            .collect::<Vec<_>>();
        symbols.sort();
        assert_eq!(
            source,
            crate::trading::DiscoveryUniverseSource::VenueQuoteVolume
        );
        assert_eq!(symbols, vec!["AAVE/USDT", "LINK/USDT"]);

        // The same snapshots then receive the venue's 24h statistics.
        let mut enriched = snapshots.clone();
        let summary = venue.enrich_snapshots(&mut enriched).await;
        assert_eq!(summary.filled, 2);
        let link = enriched
            .iter()
            .find(|snapshot| snapshot.symbol == "LINK/USDT")
            .unwrap();
        assert_eq!(link.quote_volume_24h(), Some(90_000_000.0));
        assert!(link.price_change_pct_24h.is_some_and(|change| change > 4.0));
    }

    /// An excluded market and one the venue no longer trades are neither
    /// observed nor bought; the same coin on another venue is untouched.
    #[tokio::test]
    async fn excluded_and_unlisted_markets_are_left_alone() {
        let server = MockServer::start().await;
        mount_octobot_universe(
            &server,
            json!(["AAVE/USDT", "GONE/USDT", "LINK/USDT", "THIN/USDT"]),
        )
        .await;
        let close_time = (crate::trading::now_ts() * 1_000.0) as u64;
        let row = |symbol: &str| {
            json!({"symbol": symbol, "lastPrice": "1", "openPrice": "1",
                   "quoteVolume": "1000000", "closeTime": close_time})
        };
        Mock::given(method("GET"))
            .and(path("/api/v3/ticker/24hr"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                row("AAVEUSDT"),
                row("LINKUSDT"),
                row("THINUSDT")
            ])))
            .mount(&server)
            .await;
        for symbol in ["GONE/USDT", "THIN/USDT"] {
            Mock::given(method("GET"))
                .and(path("/api/market/ticker"))
                .and(query_param("symbol", symbol))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({"symbol": symbol, "last": 1.0})),
                )
                .expect(0)
                .mount(&server)
                .await;
        }
        let venue = VenueTickerClient::new(
            true,
            &HashMap::from([("binance".to_string(), server.uri())]),
            120.0,
            5.0,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        let mut config = TradingConfig {
            excluded_markets: vec![
                " Binance/thin/usdt ".into(),
                "binance/THIN/USDT".into(),
                "THIN".into(),
            ],
            ..default_config()
        };
        config.normalize();
        assert_eq!(config.excluded_markets, vec!["binance/THIN/USDT"]);
        let octobot = OctobotClient::new(&server.uri(), None, 5.0)
            .with_market_screen(&config.excluded_markets, Some(venue));

        let targets = ["AAVE/USDT", "GONE/USDT", "LINK/USDT", "THIN/USDT"]
            .map(|symbol| ("binance".to_string(), symbol.to_string()));
        for snapshots in [
            octobot.get_all_market_snapshots(&[], &[], 100).await,
            octobot.get_market_snapshots_for_targets(&targets).await,
        ] {
            let mut symbols = snapshots
                .iter()
                .map(|snapshot| snapshot.symbol.as_str())
                .collect::<Vec<_>>();
            symbols.sort();
            assert_eq!(symbols, vec!["AAVE/USDT", "LINK/USDT"]);
        }
        let skip = |exchange, symbol| octobot.market_skip_reason(exchange, symbol);
        assert!(skip("binance", "THIN/USDT").await.is_some());
        assert!(skip("binance", "GONE/USDT").await.is_some());
        assert!(skip("binance", "AAVE/USDT").await.is_none());
        // Bitget keeps THIN, and an unavailable ticker book excludes nothing.
        assert!(skip("bitget", "THIN/USDT").await.is_none());
        server.verify().await;
    }

    #[tokio::test]
    async fn discovery_falls_back_to_the_rolling_scan_without_venue_tickers() {
        let server = MockServer::start().await;
        mount_octobot_universe(&server, json!(["AAVE/USDT", "LINK/USDT"])).await;
        let octobot = OctobotClient::new(&server.uri(), None, 5.0);
        let config = TradingConfig {
            token_discovery_snapshot_limit: 10,
            ..default_config()
        };
        let (snapshots, source, _) = crate::trading::fetch_discovery_snapshots(
            &config,
            &octobot,
            &VenueTickerClient::disabled(),
            &OctobotPortfolio::default(),
            &[],
            &[],
            &AssetExclusions::default(),
        )
        .await;
        assert_eq!(source, crate::trading::DiscoveryUniverseSource::RollingScan);
        assert!(
            !snapshots.is_empty(),
            "the OctoBot scan still supplies markets"
        );
        assert!(
            snapshots
                .iter()
                .all(|snapshot| snapshot.price_change_pct_24h.is_none()),
            "without a venue ticker the 24h change stays explicitly missing"
        );
    }

    /// Regression: liquidity scores read base units, so SHIB (85.5 billion)
    /// outranked BTC (4,868).
    #[test]
    fn market_scores_compare_liquidity_in_quote_currency() {
        let mut btc = make_snapshot("bitget", "BTC/USDT", 60_280.0, 3.7, 4_868.0);
        btc.microstructure.quote_volume_24h = None;
        let shib = make_snapshot("bitget", "SHIB/USDT", 0.000_003_7, 3.7, 85.5e9);
        assert!(
            crate::trading::normalized_snapshot_liquidity(&btc)
                > crate::trading::normalized_snapshot_liquidity(&shib)
        );
        assert!(crate::trading::market_score(&btc) > crate::trading::market_score(&shib));
        assert!(
            crate::trading::market_evidence_score(&btc, None, 0.0)
                > crate::trading::market_evidence_score(&shib, None, 0.0)
        );
    }

    #[test]
    fn elm_net_edge_volume_feature_is_quote_volume_under_a_new_schema() {
        let schema = crate::trading::quant_net_edge_feature_schema();
        assert_eq!(schema.id, "gail-quant-net-edge:v2");
        assert_eq!(schema.version, 2);
        let index = schema
            .names
            .iter()
            .position(|name| name == "log_volume_24h")
            .unwrap();
        assert_eq!(schema.units[index], "log_usd");
        let btc = make_snapshot("bitget", "BTC/USDT", 60_280.0, 3.7, 4_868.0);
        let (features, _) = crate::trading::quant_net_edge_features(&btc, None);
        assert!((features[index] - (4_868.0_f64 * 60_280.0).ln_1p()).abs() < 1e-9);
        assert_eq!(features[index + 1], 0.0, "volume is present");
    }

    /// Every live advisory from 8 to 24 Dec 2026 had zero research matches,
    /// yet the merged Refiner context still held its header lines, so the
    /// context was not empty and the missing evidence scored as bearish.
    #[test]
    fn research_with_no_matches_is_neutral_not_bearish() {
        let consensus = AiConsensus::uncertain();
        let portfolio = make_portfolio(186.0);
        let config = default_config();
        let snapshot = make_snapshot("bitget", "ETH/USDT", 2_950.0, 1.0, 9_000_000.0);
        let sentiment = |research: &crate::trading::refiner::ResearchContext| {
            crate::trading::compute_fuzzy_inputs(
                Some(&snapshot),
                None,
                &consensus,
                research,
                &portfolio,
                None,
                &config,
            )
            .research_sentiment
        };
        let header_only = crate::trading::refiner::ResearchContext {
            query: "cryptocurrency market sentiment ETH bitget".to_string(),
            context: "Preferred sites: bloomberg.com\n\
                      Time relevance policy: newest timestamped evidence ranks above older or undated matches.\n\
                      Reference date (UTC): 2026-12-24\n\
                      Timestamp coverage: 0/0 matches carried parseable dates.\n\n"
                .to_string(),
            matches: Vec::new(),
            source: "refiner/crypto".to_string(),
        };
        assert!(
            !header_only.is_empty(),
            "the header makes the context non-empty"
        );
        assert_eq!(sentiment(&header_only), 0.0);
        assert_eq!(
            sentiment(&crate::trading::refiner::ResearchContext::empty("crypto")),
            0.0
        );

        // Relevance is not tone: neither a [0, 1] score nor Refiner's
        // unbounded BM25 score (about 26 for the Fear & Greed reading) moves
        // the input. Before, 26 read as +10, clamped to maximally bullish.
        for score in [0.9, 26.06] {
            let matched = crate::trading::refiner::ResearchContext {
                matches: vec![crate::trading::refiner::RagMatch {
                    id: "fear-greed-latest".to_string(),
                    score,
                    content: "Crypto Fear & Greed Index for 2026-12-29: 12 of 100 (Extreme Fear)."
                        .to_string(),
                    source: Some("https://alternative.me/crypto/fear-and-greed-index/".to_string()),
                    citation: None,
                    published_at_unix: Some(1_798_502_400),
                }],
                ..header_only.clone()
            };
            assert_eq!(sentiment(&matched), 0.0, "score {score}");
        }
    }

    /// The fuzzy volume input means relative volume (1.0 = usual). Absolute
    /// volume over a constant made SHIB always "high" and BTC always "none".
    #[test]
    fn fuzzy_volume_input_is_relative_volume_not_absolute_volume() {
        let consensus = AiConsensus::uncertain();
        let research = crate::trading::refiner::ResearchContext::empty("crypto");
        let portfolio = make_portfolio(224.0);
        let config = default_config();
        let inputs = |snapshot: &MarketSnapshot| {
            crate::trading::compute_fuzzy_inputs(
                Some(snapshot),
                None,
                &consensus,
                &research,
                &portfolio,
                None,
                &config,
            )
        };
        let btc = make_snapshot("bitget", "BTC/USDT", 60_280.0, 3.7, 4_868.0);
        let shib = make_snapshot("bitget", "SHIB/USDT", 0.000_003_7, 1.6, 85.5e9);
        assert_eq!(inputs(&btc).volume_ratio, 1.0);
        assert_eq!(inputs(&shib).volume_ratio, 1.0);
        let surging = MarketSnapshot {
            volume_change_pct: Some(50.0),
            ..btc.clone()
        };
        assert!((inputs(&surging).volume_ratio - 1.5).abs() < 1e-9);
    }
    // =======================================================================
    // Tokenized stocks and ETFs, from the 2 Dec 2026 production logs: the
    // first venue-ranked discovery review put Bitget's RSOXL, RAMD, RANT, RMU,
    // RAVGO and RNVDA (tokenized stocks, RSOXL a 3x ETF) at the top with
    // $5.7-21.8 billion of reported 24h volume, and quant-shadow targets had
    // included Binance's TQQQB and the stablecoins TUSD and RLUSD.
    // =======================================================================

    use crate::trading::venue_assets::fixtures::{
        DEC_2_NOW, binance_products_payload, binance_tickers_payload, bitget_symbols_payload,
        bitget_tickers_payload,
    };
    use crate::trading::venue_assets::{
        AssetExclusionReason, ExclusionCounts, parse_binance_products, parse_bitget_symbols,
    };
    use crate::trading::venue_tickers::{parse_binance_tickers, parse_bitget_tickers};

    /// The six top-ranked discovery candidates of 2 Dec, by reported volume.
    const DEC_2_TOP_STOCKS: [&str; 6] = [
        "RNVDA/USDT",
        "RMU/USDT",
        "RANT/USDT",
        "RAMD/USDT",
        "RAVGO/USDT",
        "RSOXL/USDT",
    ];

    fn dec_2_exclusions(denylist: &[&str]) -> AssetExclusions {
        let denylist = denylist
            .iter()
            .map(|asset| asset.to_string())
            .collect::<Vec<_>>();
        let mut exclusions = AssetExclusions::from_denylist(&denylist);
        exclusions.add_venue_book(
            "bitget",
            &parse_bitget_symbols(&bitget_symbols_payload(), DEC_2_NOW).unwrap(),
        );
        exclusions.add_venue_book(
            "binance",
            &parse_binance_products(&binance_products_payload(), DEC_2_NOW).unwrap(),
        );
        exclusions
    }

    fn dec_2_books() -> HashMap<String, std::sync::Arc<VenueTickerBook>> {
        HashMap::from([
            (
                "bitget".to_string(),
                std::sync::Arc::new(
                    parse_bitget_tickers(&bitget_tickers_payload(), DEC_2_NOW).unwrap(),
                ),
            ),
            (
                "binance".to_string(),
                std::sync::Arc::new(
                    parse_binance_tickers(&binance_tickers_payload(), DEC_2_NOW).unwrap(),
                ),
            ),
        ])
    }

    /// OctoBot's (ccxt's) upper-case view of the same listings.
    fn dec_2_exchanges() -> Vec<OctobotExchange> {
        vec![
            listed_exchange(
                "bitget",
                &[
                    "RSOXL/USDT",
                    "RAMD/USDT",
                    "RANT/USDT",
                    "RMU/USDT",
                    "RAVGO/USDT",
                    "RNVDA/USDT",
                    "PRESPCX/USDT",
                    "PI/USDT",
                    "USDGO/USDT",
                    "RSR/USDT",
                    "BTC/USDT",
                    "ETH/USDT",
                ],
            ),
            listed_exchange(
                "binance",
                &[
                    "NVDAB/USDT",
                    "SOXLB/USDT",
                    "TQQQB/USDT",
                    "BTC/USDT",
                    "BNB/USDT",
                    "ARB/USDT",
                    "FRAX/USDT",
                ],
            ),
        ]
    }

    fn ranked_labels(ranked: &[(String, String, f64)]) -> Vec<String> {
        ranked
            .iter()
            .map(|(exchange, symbol, _)| format!("{exchange}:{symbol}"))
            .collect()
    }

    #[test]
    fn discovery_never_ranks_tokenized_stocks_from_real_venue_payloads() {
        let portfolio =
            make_portfolio_with_balances(&[("USDT", 50.0, 50.0, Some(50.0))], Some(50.0));
        let exchanges = dec_2_exchanges();
        let books = dec_2_books();

        // Without either defence the six tokenized stocks take the top six
        // slots, exactly as in production.
        let (unfiltered, _) = crate::trading::rank_discovery_universe(
            &exchanges,
            &books,
            &portfolio,
            &[],
            20,
            DEC_2_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &AssetExclusions::default(),
                max_quote_volume_btc_multiple: 0.0,
            },
        );
        let unfiltered = ranked_labels(&unfiltered);
        assert_eq!(
            unfiltered[..6],
            DEC_2_TOP_STOCKS.map(|symbol| format!("bitget:{symbol}")),
            "the fixture reproduces the 2 Dec ranking"
        );

        // With venue metadata and the volume bound only crypto remains.
        let (ranked, filter) = crate::trading::rank_discovery_universe(
            &exchanges,
            &books,
            &portfolio,
            &[],
            20,
            DEC_2_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &dec_2_exclusions(&[]),
                max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            },
        );
        assert_eq!(
            ranked_labels(&ranked),
            vec![
                "binance:BTC/USDT",
                "bitget:ETH/USDT",
                "binance:BNB/USDT",
                "binance:ARB/USDT",
                "bitget:PI/USDT",
                "binance:FRAX/USDT",
                "bitget:RSR/USDT",
            ],
            "Bitget's rStocks and pre-IPO token, Binance's bStocks and the USDGO \
             stablecoin are out; PI (area-flagged crypto), RSR, BNB and ARB stay"
        );
        assert_eq!(
            filter.excluded,
            ExclusionCounts {
                tokenized_equity: 10,
                ..Default::default()
            }
        );
        assert_eq!(filter.implausible_volume, 0);

        // The volume bound alone rejects Bitget's six (22-84x BTC) ...
        let (volume_only, filter) = crate::trading::rank_discovery_universe(
            &exchanges,
            &books,
            &portfolio,
            &[],
            20,
            DEC_2_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &AssetExclusions::default(),
                max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            },
        );
        let volume_only = ranked_labels(&volume_only);
        assert_eq!(filter.implausible_volume, 6);
        assert!(
            DEC_2_TOP_STOCKS
                .iter()
                .all(|symbol| !volume_only.contains(&format!("bitget:{symbol}")))
        );
        // ... but Binance's stocks report plausible volume, so only the venue
        // metadata keeps them out.
        assert!(volume_only.contains(&"binance:NVDAB/USDT".to_string()));
    }

    #[test]
    fn discovery_skips_a_venue_whose_listing_metadata_never_loaded() {
        let mut exclusions = AssetExclusions::default();
        exclusions.add_venue_book(
            "binance",
            &parse_binance_products(&binance_products_payload(), DEC_2_NOW).unwrap(),
        );
        exclusions.mark_venue_unavailable("bitget");
        let (ranked, filter) = crate::trading::rank_discovery_universe(
            &dec_2_exchanges(),
            &dec_2_books(),
            &OctobotPortfolio::default(),
            &[],
            20,
            DEC_2_NOW,
            crate::trading::DiscoveryUniverseRules {
                exclusions: &exclusions,
                max_quote_volume_btc_multiple: DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            },
        );
        assert!(
            ranked.iter().all(|(exchange, _, _)| exchange == "binance"),
            "{:?}",
            ranked_labels(&ranked)
        );
        assert_eq!(filter.excluded.venue_metadata_unavailable, 12);
        assert_eq!(filter.excluded.tokenized_equity, 3);
    }

    #[test]
    fn discovery_candidates_drop_excluded_rolling_scan_rows_and_dust() {
        // A rolling-scan fallback or a held dust balance reaches candidate
        // selection without the ranking filter.
        let portfolio = make_portfolio_with_balances(
            &[
                ("RNVDA", 0.001, 0.001, Some(0.15)),
                ("USDT", 50.0, 50.0, Some(50.0)),
            ],
            Some(50.15),
        );
        let snapshots = vec![
            make_snapshot("bitget", "RNVDA/USDT", 156.46, 2.7, 1.4e8),
            make_snapshot("bitget", "RSOXL/USDT", 43.55, 7.7, 1.3e8),
            make_snapshot("binance", "TQQQB/USDT", 52.39, 2.9, 1.3e5),
            make_snapshot("binance", "FRAX/USDT", 0.19, -1.8, 4.0e5),
            make_snapshot("bitget", "ETH/USDT", 1_663.0, 0.1, 1.2e5),
        ];
        let selected = crate::trading::select_non_portfolio_candidates_with_evidence(
            &snapshots,
            &portfolio,
            20,
            12.0,
            &HashMap::new(),
            &dec_2_exclusions(&["frax"]),
        );
        assert_eq!(
            selected
                .iter()
                .map(|snapshot| snapshot.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["ETH/USDT"]
        );
        assert_eq!(
            crate::trading::count_unbuyable_markets(&snapshots, &dec_2_exclusions(&["frax"])),
            ExclusionCounts {
                denylisted: 1,
                tokenized_equity: 3,
                ..Default::default()
            }
        );
    }

    #[test]
    fn evaluation_universe_drops_markets_gail_must_not_buy() {
        let mut snapshots = vec![
            make_snapshot("bitget", "RNVDA/USDT", 156.46, 2.7, 1.4e8),
            make_snapshot("binance", "TQQQB/USDT", 52.39, 2.9, 1.3e5),
            make_snapshot("binance", "ETH3L/USDT", 1.0, 5.0, 1.0e6),
            make_snapshot("binance", "FRAX/USDT", 0.19, -1.8, 4.0e5),
            make_snapshot("kraken", "SOL/USDT", 72.0, 1.0, 1.0e5),
            make_snapshot("bitget", "ETH/USDT", 1_663.0, 0.1, 1.2e5),
            make_snapshot("binance", "BTC/USDT", 59_756.0, -0.3, 2.3e4),
        ];
        let mut exclusions = dec_2_exclusions(&["FRAX"]);
        exclusions.mark_venue_unavailable("kraken");
        let counts = crate::trading::exclude_unbuyable_markets(&mut snapshots, &exclusions);
        assert_eq!(
            counts,
            ExclusionCounts {
                denylisted: 1,
                tokenized_equity: 2,
                leveraged_token: 1,
                venue_metadata_unavailable: 1,
            }
        );
        assert_eq!(
            snapshots
                .iter()
                .map(|snapshot| format!("{}:{}", snapshot.exchange, snapshot.symbol))
                .collect::<Vec<_>>(),
            vec!["bitget:ETH/USDT", "binance:BTC/USDT"]
        );
    }

    fn operator_buy_or_sell(exchange: &str, symbol: &str, action: TradeAction) -> TradeDecision {
        let market = make_snapshot(exchange, symbol, 100.0, 5.0, 2_000_000.0);
        let mut decision = DecisionEngine::new(0.4).decide(
            &FuzzyEngine::new().evaluate(&bullish_inputs()),
            &make_strong_bullish_consensus(),
            Some(&market),
            &make_default_state(),
            &default_config(),
        );
        decision.action = action;
        decision.exchange = exchange.to_string();
        decision.symbol = symbol.to_string();
        decision.amount_usd = 5.0;
        // An operator override skips the advisory freshness and edge gates,
        // so this reaches the asset gate whatever the signal economics.
        decision.override_applied = true;
        decision
    }

    async fn octobot_requests(server: &MockServer) -> usize {
        server.received_requests().await.unwrap_or_default().len()
    }

    async fn blocked_buy_logged(state: &SharedTradingState, needle: &str) -> bool {
        state
            .0
            .lock()
            .await
            .activity_log
            .iter()
            .any(|entry| entry.category == "execute" && entry.message.contains(needle))
    }

    #[tokio::test]
    async fn no_path_buys_an_excluded_asset_but_a_held_one_can_be_sold() {
        // OctoBot has no routes: the gate must refuse before any request.
        let server = MockServer::start().await;
        let client = OctobotClient::new(&server.uri(), None, 5.0);
        let config = TradingConfig {
            octobot_base_url: server.uri(),
            ..default_config()
        };
        let state = SharedTradingState::new(100, 100);
        let mut exclusions = dec_2_exclusions(&["FRAX"]);
        exclusions.mark_venue_unavailable("kraken");
        state.0.lock().await.asset_exclusions = Some(std::sync::Arc::new(exclusions));

        for (exchange, symbol, reason) in [
            (
                "bitget",
                "RNVDA/USDT",
                AssetExclusionReason::TokenizedEquity,
            ),
            (
                "bitget",
                "RSOXL/USDT",
                AssetExclusionReason::TokenizedEquity,
            ),
            (
                "binance",
                "TQQQB/USDT",
                AssetExclusionReason::TokenizedEquity,
            ),
            (
                "binance",
                "ETH3L/USDT",
                AssetExclusionReason::LeveragedToken,
            ),
            ("binance", "FRAX/USDT", AssetExclusionReason::Denylisted),
            (
                "kraken",
                "BTC/USDT",
                AssetExclusionReason::VenueMetadataUnavailable,
            ),
        ] {
            for action in [TradeAction::Buy, TradeAction::StrongBuy] {
                let outcome = super::super::execute_if_warranted(
                    &client,
                    &operator_buy_or_sell(exchange, symbol, action),
                    &state,
                    &config,
                    None,
                )
                .await;
                assert_eq!(outcome, crate::trading::ExecutionOutcome::NotExecuted);
            }
            assert!(
                blocked_buy_logged(
                    &state,
                    &format!("Buy of {symbol} on {exchange} blocked: {reason}")
                )
                .await,
                "{symbol} on {exchange}"
            );
        }
        assert_eq!(
            octobot_requests(&server).await,
            0,
            "no excluded buy reached OctoBot, not even for a balance check"
        );

        // Control: a crypto buy passes the gate and goes on to OctoBot.
        let _ = super::super::execute_if_warranted(
            &client,
            &operator_buy_or_sell("binance", "BTC/USDT", TradeAction::Buy),
            &state,
            &config,
            None,
        )
        .await;
        assert!(!blocked_buy_logged(&state, "Buy of BTC/USDT on binance blocked").await);
        let after_crypto_buy = octobot_requests(&server).await;
        assert!(after_crypto_buy > 0, "the crypto buy went on to OctoBot");

        // A held tokenized stock may still be sold.
        let _ = super::super::execute_if_warranted(
            &client,
            &operator_buy_or_sell("bitget", "RNVDA/USDT", TradeAction::Sell),
            &state,
            &config,
            None,
        )
        .await;
        assert!(
            octobot_requests(&server).await > after_crypto_buy,
            "the sell went on to OctoBot's balance checks"
        );
        assert!(
            !state
                .0
                .lock()
                .await
                .activity_log
                .iter()
                .any(|entry| entry.message.contains("Sell") && entry.message.contains("blocked:")),
        );
    }

    #[tokio::test]
    async fn execution_gate_applies_the_denylist_before_venue_metadata_is_installed() {
        let server = MockServer::start().await;
        let client = OctobotClient::new(&server.uri(), None, 5.0);
        let mut config = TradingConfig {
            octobot_base_url: server.uri(),
            excluded_base_assets: vec![" rnvda ".to_string()],
            ..default_config()
        };
        config.normalize();
        let state = SharedTradingState::new(100, 100);
        assert!(state.0.lock().await.asset_exclusions.is_none());
        for (symbol, reason) in [
            ("RNVDA/USDT", AssetExclusionReason::Denylisted),
            ("BTC3L/USDT", AssetExclusionReason::LeveragedToken),
        ] {
            let outcome = super::super::execute_if_warranted(
                &client,
                &operator_buy_or_sell("bitget", symbol, TradeAction::Buy),
                &state,
                &config,
                None,
            )
            .await;
            assert_eq!(outcome, crate::trading::ExecutionOutcome::NotExecuted);
            assert!(
                blocked_buy_logged(
                    &state,
                    &format!("Buy of {symbol} on bitget blocked: {reason}")
                )
                .await
            );
        }
        assert_eq!(octobot_requests(&server).await, 0);
    }

    #[test]
    fn exclusion_and_volume_bound_settings_are_validated() {
        let defaults = TradingConfig::default();
        assert!(defaults.excluded_base_assets.is_empty());
        assert_eq!(
            defaults.venue_max_quote_volume_btc_multiple,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE
        );
        assert_eq!(
            defaults
                .venue_asset_metadata_endpoints
                .get("bitget")
                .map(String::as_str),
            Some("https://api.bitget.com")
        );
        assert_eq!(
            defaults
                .venue_asset_metadata_endpoints
                .get("binance")
                .map(String::as_str),
            Some("https://www.binance.com")
        );

        let mut cfg = TradingConfig {
            excluded_base_assets: vec![
                " rnvda ".to_string(),
                "RNVDA".to_string(),
                "RSOXL/USDT".to_string(),
                String::new(),
                "tqqqb".to_string(),
            ],
            venue_max_quote_volume_btc_multiple: f64::NAN,
            ..TradingConfig::default()
        };
        cfg.normalize();
        assert_eq!(cfg.excluded_base_assets, vec!["RNVDA", "TQQQB"]);
        assert_eq!(
            cfg.venue_max_quote_volume_btc_multiple,
            DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE
        );
        for (configured, normalised) in [
            (0.5, 1.0),
            (0.0, 0.0),
            (-3.0, 0.0),
            (3.0, 3.0),
            (5_000.0, 1_000.0),
            (f64::INFINITY, DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE),
        ] {
            let mut cfg = TradingConfig {
                venue_max_quote_volume_btc_multiple: configured,
                ..TradingConfig::default()
            };
            cfg.normalize();
            assert_eq!(
                cfg.venue_max_quote_volume_btc_multiple, normalised,
                "{configured}"
            );
        }

        // The shipped gail.yaml documents the keys with the code defaults.
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/gail.yaml"))
            .expect("gail.yaml");
        let document: serde_yaml::Value = serde_yaml::from_str(&raw).unwrap();
        let mut section = serde_yaml::Mapping::new();
        for key in [
            "excluded_base_assets",
            "venue_max_quote_volume_btc_multiple",
            "venue_asset_metadata_endpoints",
        ] {
            let value = document["trading"][key].clone();
            assert!(!value.is_null(), "gail.yaml documents trading.{key}");
            section.insert(key.into(), value);
        }
        let mut shipped: TradingConfig =
            serde_yaml::from_value(serde_yaml::Value::Mapping(section)).unwrap();
        shipped.normalize();
        assert_eq!(shipped.excluded_base_assets, defaults.excluded_base_assets);
        assert_eq!(
            shipped.venue_max_quote_volume_btc_multiple,
            defaults.venue_max_quote_volume_btc_multiple
        );
        assert_eq!(
            shipped.venue_asset_metadata_endpoints,
            defaults.venue_asset_metadata_endpoints
        );
    }

    #[test]
    fn venue_minimum_order_settings_default_to_the_bitget_floor_and_are_documented() {
        let defaults = TradingConfig::default();
        assert!(defaults.venue_order_rules_enabled);
        assert_eq!(
            defaults.venue_min_order_cost_usd,
            HashMap::from([("bitget".to_string(), 10.0)]),
            "Bitget only: Binance publishes the minimum it enforces"
        );

        let mut cfg = TradingConfig {
            venue_min_order_cost_usd: HashMap::from([
                ("BitGet".to_string(), 12.0),
                ("binance".to_string(), -1.0),
                ("okx".to_string(), f64::NAN),
            ]),
            ..TradingConfig::default()
        };
        cfg.normalize();
        assert_eq!(
            cfg.venue_min_order_cost_usd,
            HashMap::from([("bitget".to_string(), 12.0)])
        );

        // The shipped gail.yaml documents both keys with the code defaults.
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/gail.yaml"))
            .expect("gail.yaml");
        let document: serde_yaml::Value = serde_yaml::from_str(&raw).unwrap();
        let mut section = serde_yaml::Mapping::new();
        for key in ["venue_order_rules_enabled", "venue_min_order_cost_usd"] {
            let value = document["trading"][key].clone();
            assert!(!value.is_null(), "gail.yaml documents trading.{key}");
            section.insert(key.into(), value);
        }
        let mut shipped: TradingConfig =
            serde_yaml::from_value(serde_yaml::Value::Mapping(section)).unwrap();
        shipped.normalize();
        assert_eq!(
            shipped.venue_order_rules_enabled,
            defaults.venue_order_rules_enabled
        );
        assert_eq!(
            shipped.venue_min_order_cost_usd,
            defaults.venue_min_order_cost_usd
        );
    }
}
