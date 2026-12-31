//! A fresh look at the coin a slow review chose, before anything is ordered.
//!
//! A discovery or pruning review asks the advisors about many coins, one round
//! each, and takes longer than advice stays valid. Its choice is therefore only
//! a candidate. The execution loop looks at that one coin again: new holdings,
//! price and history, every check of the review, the advisors once more, and
//! the advisor gates. The order follows at once, so the age of the advice
//! counts from the end of this round. When the fresh look does not support the
//! trade, it is dropped and the reason is logged.
//!
//! Only the execution loop calls this, one choice at a time, and no new review
//! starts meanwhile: two reviews can never act on one coin together.

use super::*;

/// A choice that its fresh round still supports.
pub(super) struct ConfirmedChoice {
    pub decision: TradeDecision,
    pub gate: GateRecord,
}

/// The price of the chosen market, if it was fetched since `started_at`. Every
/// price is asked for again here; one kept from the review must never pass.
fn price_since<'a>(
    started_at: f64,
    snapshots: &'a [MarketSnapshot],
    choice: &TradeDecision,
) -> Option<&'a MarketSnapshot> {
    snapshots.iter().find(|snapshot| {
        snapshot.exchange.eq_ignore_ascii_case(&choice.exchange)
            && snapshot.symbol.eq_ignore_ascii_case(&choice.symbol)
            && snapshot.fetched_at >= started_at
    })
}

/// Ask everything about `choice` again. Any doubt is an `Err` with the reason.
pub(super) async fn confirm(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    choice: &TradeDecision,
) -> Result<ConfirmedChoice, String> {
    let MaintenanceServices {
        octobot,
        venue_tickers,
        venue_assets,
        venue_candles,
        refiner,
        fuzzy_engine,
        advisor,
        decision_engine,
        market_data_lake,
    } = services;
    let side = trade_action_side(&choice.action).ok_or("the review chose no trade")?;
    let started_at = now_ts();

    // The review may have read holdings that are minutes old.
    let portfolio = octobot
        .get_portfolio()
        .await
        .map_err(|error| format!("holdings unavailable: {error}"))?;
    state.0.lock().await.current_portfolio = Some(portfolio.clone());

    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;
    let sampled = octobot
        .get_all_market_snapshots(
            &target_exchanges,
            &target_currencies,
            config.token_discovery_snapshot_limit,
        )
        .await;
    let chosen = octobot
        .get_market_snapshots_for_targets(&[(choice.exchange.clone(), choice.symbol.clone())])
        .await;
    let (mut snapshots, _stale, observation_screen) = screen_market_observations(
        state,
        venue_tickers,
        filter_fresh_market_snapshots(
            merge_market_snapshots(sampled, chosen),
            config.market_snapshot_ttl_seconds,
        ),
    )
    .await;
    log_stale_observations(state, "Review confirmation", &observation_screen).await;
    enrich_with_venue_statistics(venue_tickers, &mut snapshots).await;
    let snapshot = price_since(started_at, &snapshots, choice)
        .cloned()
        .ok_or("no current price")?;
    let historical_features =
        persisted_market_history(state, market_data_lake, &snapshots, "Review confirmation").await;

    if side == "buy" {
        let exclusions = refresh_asset_exclusions(config, state, venue_assets).await;
        let floor = effective_micro_trade_floor_usd(state, config).await;
        if !is_discovery_candidate(
            &snapshot,
            &portfolio,
            floor,
            &listed_base_assets(&snapshots),
            &exclusions,
        ) {
            return Err("discovery may not buy it any more: held or excluded".to_string());
        }
        if let Some(reason) =
            regime_overlay::buy_block_reason(config, state, venue_candles, choice).await
        {
            return Err(reason);
        }
    } else {
        let overlay_managed = regime_overlay::overlay_managed_assets(config, state).await;
        let still_held = !select_portfolio_pruning_candidates(
            std::slice::from_ref(&snapshot),
            &portfolio,
            config.portfolio_pruning_min_holding_usd,
            1,
            config.portfolio_pruning_include_dust,
            &overlay_managed,
        )
        .is_empty();
        if !still_held {
            return Err(
                "pruning may not sell it any more: not held, too small, or left to the trend overlay"
                    .to_string(),
            );
        }
    }

    let EvaluatedSymbol {
        mut decision,
        scorecard,
        gate,
    } = evaluate_symbol_candidate(
        config,
        state,
        refiner,
        fuzzy_engine,
        advisor,
        decision_engine,
        &portfolio,
        &snapshot,
        snapshot_in_portfolio(&snapshot, &portfolio),
        historical_features.get(&market_feature_key(&snapshot.exchange, &snapshot.symbol)),
        Some(&compute_market_regime_contagion(&snapshots)),
    )
    .await;
    if trade_action_side(&decision.action) != Some(side) {
        return Err(format!(
            "the fresh round says {}: {}",
            decision.action, decision.rationale
        ));
    }
    let (score, minimum) = if side == "buy" {
        (
            scorecard.composite_score,
            config.token_discovery_min_composite_score,
        )
    } else {
        (
            -scorecard.composite_score,
            config.portfolio_pruning_min_composite_score,
        )
    };
    if score < minimum {
        return Err(format!("its fresh score {score:.3} is below {minimum:.3}"));
    }
    if side == "sell" {
        decision.amount_usd = held_value_usd(&portfolio, &snapshots, &decision)
            .ok_or("the value of the holding is unknown")?
            .max(0.01);
    }
    state
        .log(
            "info",
            "maintenance",
            format!(
                "Fresh round supports the {side} of {}/{} (score {score:.3})",
                decision.exchange, decision.symbol
            ),
            json!({
                "scorecard": scorecard,
                "review_choice_age_seconds": now_ts() - choice.created_at,
                "review_price": choice.reference_price,
                "price": snapshot.price,
                "round_seconds": now_ts() - started_at,
                "gate_reason": gate.blocked,
            }),
        )
        .await;
    Ok(ConfirmedChoice { decision, gate })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_price_fetched_since_the_start_of_the_check_is_current() {
        let mut choice = TradeDecision::hold("chosen by a review");
        choice.exchange = "binance".to_string();
        choice.symbol = "QUIET/USDT".to_string();
        let price = |exchange: &str, symbol: &str, fetched_at: f64| MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price: 10.0,
            fetched_at,
            ..MarketSnapshot::default()
        };
        let found = |snapshot: MarketSnapshot| price_since(100.0, &[snapshot], &choice).is_some();
        assert!(found(price("Binance", "quiet/usdt", 100.0)));
        assert!(!found(price("binance", "QUIET/USDT", 99.9)));
        assert!(!found(price("bitget", "QUIET/USDT", 101.0)));
        assert!(!found(price("binance", "TOP/USDT", 101.0)));
    }
}
