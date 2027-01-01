//! Bridge glue for the book-level regime overlay.
//!
//! The rule, the persisted state and the order staging are pure and live in
//! [`super::quantitative::regime`]. This module connects them to the bridge:
//!
//! * a background task refreshes daily bars for every held asset and BTC from
//!   the venues' public candle APIs and records signals and switches, so the
//!   evaluation loop never waits on candle downloads;
//! * the pruning review turns `off` holdings into staged sells and assets that
//!   turned back `on` into staged re-entries ([`plan_decisions`]);
//! * the serial execution owner runs those through `execute_if_warranted` and
//!   books the result ([`execute`]);
//! * discovery and execution refuse buys of `off` assets;
//! * assets the owner excluded ([`effective_overlay`]) get no overlay order;
//! * `/v1/trading/status` and `/metrics` report the overlay.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use futures::{StreamExt, stream};
use serde_json::{Value, json};
use tokio::{sync::watch, task::JoinHandle};
use tracing::info;

use super::config::TradingConfig;
use super::decision::{RegimeOverlayIntent, TradeDecision};
use super::octobot::{
    CurrencyBalance, MarketSnapshot, OctobotClient, OctobotPortfolio, VenueMinimumRejection,
};
use super::quantitative::regime::{
    DAY_SECONDS, OverlayAction, OverlayActionKind, OverlayHolding, OverlayLimits, RegimeEvaluation,
    RegimeOverlayConfig, RegimeOverlayState, RegimeSignal, RegimeSwitch, evaluate_regime,
    normalise_excluded_assets,
};
use super::state::{SharedTradingState, TradeAction, TradingState};
use super::venue_candles::VenueCandleClient;
use super::{
    ExecutionOutcome, MAX_EXECUTIONS_PER_EVALUATION, execute_if_warranted, is_stablecoin, now_ts,
    symbol_base_asset,
};

/// Reference asset always tracked, held or not.
const REFERENCE_ASSET: &str = "BTC";

/// How often the refresh task wakes to see whether a refresh is due.
const REFRESH_POLL_SECONDS: u64 = 60;

/// Upper bound on one refresh, whatever the venues do.
const REFRESH_DEADLINE_SECONDS: u64 = 300;

/// Candle requests in flight at once during a refresh.
const REFRESH_PARALLEL_REQUESTS: usize = 4;

/// An asset that is not held and has no exit record is forgotten after this.
const UNTRACKED_RETENTION_SECONDS: f64 = 2.0 * DAY_SECONDS;

/// Holdings as the overlay sees them: non-stable assets, priced at the
/// portfolio's valuation, on the exchange holding most. Without a valuation
/// the price is 0: the asset is held, but nothing of it can be sold.
pub(super) fn overlay_holdings(portfolio: &OctobotPortfolio) -> Vec<OverlayHolding> {
    let mut holdings = portfolio
        .currencies
        .iter()
        .filter(|(asset, _)| !is_stablecoin(asset))
        .filter_map(|(asset, balance)| {
            let quantity = balance.total;
            if !(quantity.is_finite() && quantity > 0.0) {
                return None;
            }
            let value = balance
                .value_usd
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(0.0);
            let exchange = portfolio
                .exchange_currencies
                .iter()
                .filter_map(|(exchange, balances)| {
                    balances
                        .iter()
                        .find(|(held, _)| held.eq_ignore_ascii_case(asset))
                        .map(|(_, balance)| (exchange, balance.total))
                })
                .filter(|(_, total)| total.is_finite() && *total > 0.0)
                .max_by(|left, right| left.1.total_cmp(&right.1))
                .map(|(exchange, _)| exchange.clone())
                .unwrap_or_default();
            Some(OverlayHolding {
                asset: asset.trim().to_ascii_uppercase(),
                exchange,
                quantity,
                price: value / quantity,
            })
        })
        .collect::<Vec<_>>();
    holdings.sort_by(|left, right| left.asset.cmp(&right.asset));
    holdings
}

/// Free USDT that the overlay's `{asset}/USDT` re-entries can spend: the free
/// USDT on every venue, since execution routes a buy to a venue holding free
/// quote. Only USDT counts, as
/// every re-entry is quoted in it. `None` without a snapshot.
pub(super) fn reentry_cash_usd(portfolio: &OctobotPortfolio) -> Option<f64> {
    let free_usdt = |balances: &std::collections::HashMap<String, CurrencyBalance>| {
        balances
            .iter()
            .filter(|(asset, _)| asset.trim().eq_ignore_ascii_case("USDT"))
            .map(|(_, balance)| balance.free)
            .filter(|free| free.is_finite() && *free > 0.0)
            .sum::<f64>()
    };
    if portfolio.exchange_currencies.is_empty() {
        return Some(free_usdt(&portfolio.currencies));
    }
    Some(
        portfolio
            .exchange_currencies
            .values()
            .map(free_usdt)
            .sum::<f64>(),
    )
}

/// Order limits from the effective (runtime-overridable) trade caps, with
/// the re-entry cash from the latest portfolio snapshot.
pub(super) fn overlay_limits(state: &TradingState, config: &TradingConfig) -> OverlayLimits {
    let overrides = state.config_overrides.as_ref();
    let min_order_usd = overrides
        .and_then(|overrides| overrides.micro_trade_min_usd)
        .unwrap_or(config.micro_trade_min_usd)
        .max(0.01);
    let entry_order_max_usd = overrides
        .and_then(|overrides| overrides.micro_trade_max_usd)
        .unwrap_or(config.micro_trade_max_usd)
        .max(min_order_usd);
    OverlayLimits {
        min_order_usd,
        exit_order_max_usd: config.quantitative.regime_overlay.exit_order_max_usd,
        entry_order_max_usd,
        reentry_cash_usd: state.current_portfolio.as_ref().and_then(reentry_cash_usd),
    }
}

/// The runtime `regime_overlay_excluded_assets` override, when the owner set
/// one.
fn excluded_assets_override(state: &TradingState) -> Option<&Vec<String>> {
    state
        .config_overrides
        .as_ref()
        .and_then(|overrides| overrides.regime_overlay_excluded_assets.as_ref())
}

/// The overlay configuration in force: `trading.quantitative.regime_overlay`
/// with the runtime `regime_overlay_excluded_assets` override, while it is
/// set, in place of `excluded_assets`. Nothing else differs, so `mode` and
/// every other setting read from the static configuration agree with it.
pub(super) fn effective_overlay<'a>(
    state: &TradingState,
    config: &'a TradingConfig,
) -> Cow<'a, RegimeOverlayConfig> {
    let overlay = &config.quantitative.regime_overlay;
    let effective = match excluded_assets_override(state) {
        // The API validates the override; a hand-edited state file is only
        // normalised, and an invalid entry is ignored.
        Some(entries) => Cow::Owned(RegimeOverlayConfig {
            excluded_assets: normalise_excluded_assets(entries).0,
            ..overlay.clone()
        }),
        None => Cow::Borrowed(overlay),
    };
    // The BGB fee float is a cost of trading, not a position: the overlay
    // never exits or re-enters it.
    match super::bgb_float::protected_asset(config) {
        Some(asset)
            if !effective
                .excluded_assets
                .iter()
                .any(|excluded| excluded.eq_ignore_ascii_case(asset)) =>
        {
            let mut owned = effective.into_owned();
            owned.excluded_assets.push(asset.to_ascii_uppercase());
            Cow::Owned(owned)
        }
        _ => effective,
    }
}

/// Why the overlay leaves an excluded asset alone, for status and logs.
fn exclusion_reason(state: &TradingState) -> &'static str {
    if excluded_assets_override(state).is_some() {
        "excluded by the runtime override regime_overlay_excluded_assets: the overlay places no \
         exit or re-entry order for it"
    } else {
        "excluded by trading.quantitative.regime_overlay.excluded_assets: the overlay places no \
         exit or re-entry order for it"
    }
}

fn current_holdings(state: &TradingState) -> Vec<OverlayHolding> {
    state
        .current_portfolio
        .as_ref()
        .map(overlay_holdings)
        .unwrap_or_default()
}

/// Whether the overlay has an exit or re-entry to stage now, ignoring assets
/// in their no-progress retry delay. Reads state only.
pub(super) async fn actions_pending(config: &TradingConfig, state: &SharedTradingState) -> bool {
    let overlay = &config.quantitative.regime_overlay;
    if !overlay.enabled {
        return false;
    }
    let current = state.0.lock().await;
    let limits = overlay_limits(&current, config);
    let overlay = effective_overlay(&current, config);
    !current
        .regime_overlay
        .plan_actions_at(&current_holdings(&current), &overlay, &limits, now_ts())
        .is_empty()
}

/// Assets whose exit the overlay owns: `off` and not excluded. Signal-based
/// pruning skips them, so a slow advisory round is not spent on a holding the
/// rule is already selling. An excluded holding is not the overlay's, so
/// pruning treats it as it would with the overlay off.
pub(super) async fn overlay_managed_assets(
    config: &TradingConfig,
    state: &SharedTradingState,
) -> HashSet<String> {
    if !config.quantitative.regime_overlay.enabled {
        return HashSet::new();
    }
    let current = state.0.lock().await;
    let overlay = effective_overlay(&current, config);
    current
        .regime_overlay
        .assets
        .iter()
        .filter(|(asset, entry)| entry.signal() == RegimeSignal::Off && !overlay.excludes(asset))
        .map(|(asset, _)| asset.clone())
        .collect()
}

/// Assets the overlay has `off`, excluded ones included: their buys are
/// blocked, so discovery leaves them out of its advisory round.
pub(super) async fn overlay_off_assets(
    config: &TradingConfig,
    state: &SharedTradingState,
) -> HashSet<String> {
    if !config.quantitative.regime_overlay.enabled {
        return HashSet::new();
    }
    let current = state.0.lock().await;
    current
        .regime_overlay
        .assets
        .iter()
        .filter(|(_, entry)| entry.signal() == RegimeSignal::Off)
        .map(|(asset, _)| asset.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Background refresh
// ---------------------------------------------------------------------------

/// Start the refresh task when the overlay is enabled. It stops on shutdown.
pub(super) fn spawn_refresh_loop(
    config: Arc<TradingConfig>,
    state: SharedTradingState,
    candles: VenueCandleClient,
    data_path: PathBuf,
    mut shutdown: watch::Receiver<()>,
) -> Option<JoinHandle<()>> {
    let overlay = &config.quantitative.regime_overlay;
    if !overlay.enabled {
        return None;
    }
    info!(
        mode = %overlay.mode,
        rule = %overlay.rule_label(),
        data_refresh_seconds = overlay.data_refresh_seconds,
        "trading: regime overlay enabled"
    );
    Some(tokio::spawn(async move {
        let mut poll = tokio::time::interval(Duration::from_secs(REFRESH_POLL_SECONDS));
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                _ = poll.tick() => {},
            }
            if !refresh_due(&config, &state).await {
                continue;
            }
            let refresh = tokio::time::timeout(
                Duration::from_secs(REFRESH_DEADLINE_SECONDS),
                refresh(&config, &state, &candles),
            );
            let result = tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                result = refresh => result,
            };
            if result.is_err() {
                let mut current = state.0.lock().await;
                current.regime_overlay.last_refresh_at = Some(now_ts());
                current.regime_overlay.last_refresh_error = Some(format!(
                    "refresh exceeded {REFRESH_DEADLINE_SECONDS} s; signals were not updated"
                ));
                current.log_warn(
                    "regime_overlay",
                    format!("Daily-bar refresh exceeded {REFRESH_DEADLINE_SECONDS} s"),
                );
            }
            state.persist(&data_path).await;
        }
    }))
}

/// A refresh is due when the refresh interval has passed or a holding worth
/// trading has never been evaluated (start-up, or a new position).
async fn refresh_due(config: &TradingConfig, state: &SharedTradingState) -> bool {
    let overlay = &config.quantitative.regime_overlay;
    let current = state.0.lock().await;
    let now = now_ts();
    let interval_elapsed = current
        .regime_overlay
        .last_refresh_at
        .is_none_or(|at| now - at >= overlay.data_refresh_seconds as f64);
    if interval_elapsed {
        return true;
    }
    let limits = overlay_limits(&current, config);
    current_holdings(&current).iter().any(|holding| {
        holding.value_usd() + f64::EPSILON >= limits.min_order_usd
            && !current.regime_overlay.assets.contains_key(&holding.asset)
    })
}

/// What one refresh did, for logs and tests.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(super) struct RefreshSummary {
    pub assets: usize,
    pub on: usize,
    pub off: usize,
    pub unknown: usize,
    pub switches: Vec<String>,
    pub fetch_errors: Vec<String>,
}

/// Download daily bars for held assets, BTC and assets being exited or
/// re-entered, evaluate the rule and record signals, switches and exit
/// records. Network work happens before the state lock is taken.
pub(super) async fn refresh(
    config: &TradingConfig,
    state: &SharedTradingState,
    candles: &VenueCandleClient,
) -> RefreshSummary {
    let overlay = &config.quantitative.regime_overlay;
    let (holdings, limits, tracked) = {
        let current = state.0.lock().await;
        let tracked = current
            .regime_overlay
            .assets
            .iter()
            .filter_map(|(asset, entry)| {
                let record = entry.exit.as_ref()?;
                let exchange = Some(record.exchange.clone())
                    .filter(|exchange| !exchange.is_empty())
                    .or_else(|| entry.data_exchange.clone());
                Some((asset.clone(), exchange))
            })
            .collect::<Vec<_>>();
        (
            current_holdings(&current),
            overlay_limits(&current, config),
            tracked,
        )
    };
    let mut targets: BTreeMap<String, Option<String>> = BTreeMap::new();
    targets.insert(REFERENCE_ASSET.to_string(), None);
    for holding in &holdings {
        if holding.value_usd() + f64::EPSILON >= limits.min_order_usd {
            targets.insert(
                holding.asset.clone(),
                Some(holding.exchange.clone()).filter(|exchange| !exchange.is_empty()),
            );
        }
    }
    for (asset, exchange) in tracked {
        targets.entry(asset).or_insert(exchange);
    }
    let bars_wanted = overlay.bars_to_fetch();
    let results = stream::iter(targets.clone())
        .map(|(asset, exchange)| {
            let candles = candles.clone();
            async move {
                let result = candles
                    .daily_bars_any_venue(exchange.as_deref(), &asset, bars_wanted)
                    .await;
                (asset, result)
            }
        })
        .buffer_unordered(REFRESH_PARALLEL_REQUESTS)
        .collect::<Vec<_>>()
        .await;

    let now = now_ts();
    let mut summary = RefreshSummary {
        assets: results.len(),
        ..RefreshSummary::default()
    };
    let mut current = state.0.lock().await;
    for (asset, result) in results {
        let (evaluation, exchange, error) = match result {
            Ok(series) => (
                evaluate_regime(
                    &series.bars,
                    now,
                    &overlay.rule,
                    overlay.lookback_days,
                    &overlay.cadence,
                ),
                Some(series.exchange.clone()),
                None,
            ),
            Err(error) => {
                summary.fetch_errors.push(format!("{asset}: {error}"));
                (
                    RegimeEvaluation::unknown(format!("daily bars unavailable: {error}")),
                    None,
                    Some(error),
                )
            }
        };
        match evaluation.signal {
            RegimeSignal::On => summary.on += 1,
            RegimeSignal::Off => summary.off += 1,
            RegimeSignal::Unknown => summary.unknown += 1,
        }
        if let Some(switch) = current
            .regime_overlay
            .apply_evaluation(&asset, exchange, evaluation, error, now)
        {
            summary
                .switches
                .push(log_switch(&mut current, &switch, config));
        }
    }
    let effective = effective_overlay(&current, config);
    let events = current
        .regime_overlay
        .sync_exit_records(&holdings, &effective, &limits, now);
    for event in events {
        info!("trading: regime overlay {event}");
        current.log(
            "info",
            "regime_overlay",
            format!("Regime overlay {event}"),
            json!({ "mode": overlay.mode.as_str() }),
        );
    }
    let mut keep = targets.into_keys().collect::<Vec<_>>();
    keep.push(REFERENCE_ASSET.to_string());
    current
        .regime_overlay
        .prune_untracked(&keep, now, UNTRACKED_RETENTION_SECONDS);
    current.regime_overlay.last_refresh_at = Some(now);
    current.regime_overlay.last_refresh_error =
        (!summary.fetch_errors.is_empty()).then(|| summary.fetch_errors.join("; "));
    // Quiet refreshes stay out of the activity log; status shows them.
    if !summary.switches.is_empty() || !summary.fetch_errors.is_empty() {
        current.log(
            if summary.fetch_errors.is_empty() {
                "info"
            } else {
                "warn"
            },
            "regime_overlay",
            format!(
                "Regime overlay refreshed {} assets: {} on, {} off, {} unknown",
                summary.assets, summary.on, summary.off, summary.unknown
            ),
            json!(summary),
        );
    }
    summary
}

/// Log a switch (or first observation) and return a one-line summary.
fn log_switch(state: &mut TradingState, switch: &RegimeSwitch, config: &TradingConfig) -> String {
    let overlay = &config.quantitative.regime_overlay;
    let marker = if switch.from == RegimeSignal::Unknown {
        "REGIME_OBSERVED"
    } else {
        "REGIME_SWITCH"
    };
    let line = format!(
        "{} {} -> {}",
        switch.asset,
        switch.from.as_str(),
        switch.to.as_str()
    );
    info!(
        asset = %switch.asset,
        from = switch.from.as_str(),
        to = switch.to.as_str(),
        close = ?switch.evaluation.close,
        sma = ?switch.evaluation.sma,
        trailing_return = ?switch.evaluation.trailing_return,
        bar_close = ?switch.evaluation.as_of,
        mode = %overlay.mode,
        "trading: {marker}"
    );
    state.log(
        "info",
        "regime_overlay",
        format!("{marker} {line}: {}", switch.evaluation.reason),
        json!({
            "asset": switch.asset,
            "from": switch.from,
            "to": switch.to,
            "rule": overlay.rule_label(),
            "mode": overlay.mode.as_str(),
            "evaluation": switch.evaluation,
        }),
    );
    line
}

// ---------------------------------------------------------------------------
// Planning (pruning review) and discovery gate
// ---------------------------------------------------------------------------

/// Staged overlay orders as executable decisions, priced from fresh market
/// snapshots. Exits come first. An action without a fresh snapshot is skipped
/// and retried on the next review.
pub(super) async fn plan_decisions(
    config: &TradingConfig,
    state: &SharedTradingState,
    octobot: &OctobotClient,
    portfolio: &OctobotPortfolio,
) -> Vec<TradeDecision> {
    let overlay = &config.quantitative.regime_overlay;
    if !overlay.enabled {
        return Vec::new();
    }
    let holdings = overlay_holdings(portfolio);
    let reentry_cash = reentry_cash_usd(portfolio);
    // Left out rather than refused at the order, so that it has no retry delay.
    let may_go_out = |action: &OverlayAction| {
        action.kind != OverlayActionKind::Reentry
            || portfolio.gaps.purchase_block(&action.asset).is_none()
    };
    let draft = {
        let mut current = state.0.lock().await;
        let limits = OverlayLimits {
            reentry_cash_usd: reentry_cash,
            ..overlay_limits(&current, config)
        };
        let effective = effective_overlay(&current, config);
        let now = now_ts();
        // Record pre-exit sleeves for holdings that turned `off` since the
        // last refresh, so every planned exit is booked against a record, and
        // drop the records of assets the owner has since excluded.
        for event in current
            .regime_overlay
            .sync_exit_records(&holdings, &effective, &limits, now)
        {
            current.log(
                "info",
                "regime_overlay",
                format!("Regime overlay {event}"),
                json!({ "mode": overlay.mode.as_str() }),
            );
        }
        let mut draft = current
            .regime_overlay
            .plan_actions_at(&holdings, &effective, &limits, now);
        draft.retain(may_go_out);
        draft
    };
    if draft.is_empty() {
        return Vec::new();
    }
    let mut skipped = Vec::new();
    let mut skipped_assets = Vec::new();
    let targets = draft
        .iter()
        .filter(|action| {
            let routable = !action.exchange.trim().is_empty();
            if !routable {
                skipped.push(format!("{}: no exchange holds or traded it", action.asset));
                skipped_assets.push(action.asset.clone());
            }
            routable
        })
        .map(|action| (action.exchange.clone(), action.symbol.clone()))
        .collect::<Vec<_>>();
    let snapshots = octobot.get_market_snapshots_for_targets(&targets).await;
    let now = now_ts();
    {
        // Execution checks these prices against each pair's staleness limit.
        let mut current = state.0.lock().await;
        for snapshot in &snapshots {
            current
                .observations
                .observe_payload(snapshot, snapshot.fetched_at.min(now));
        }
    }
    let fresh = |action: &OverlayAction| -> Option<MarketSnapshot> {
        snapshots
            .iter()
            .filter(|snapshot| {
                snapshot.exchange.eq_ignore_ascii_case(&action.exchange)
                    && snapshot.symbol.eq_ignore_ascii_case(&action.symbol)
                    && snapshot.price.is_finite()
                    && snapshot.price > 0.0
                    && (now - snapshot.fetched_at).abs() <= config.market_snapshot_ttl_seconds
            })
            .max_by(|left, right| left.fetched_at.total_cmp(&right.fetched_at))
            .cloned()
    };
    // Size the orders again at the fresh price.
    let mut repriced = holdings.clone();
    for action in &draft {
        let Some(snapshot) = fresh(action) else {
            continue;
        };
        match repriced
            .iter_mut()
            .find(|holding| holding.asset == action.asset)
        {
            Some(holding) => holding.price = snapshot.price,
            None => repriced.push(OverlayHolding {
                asset: action.asset.clone(),
                exchange: snapshot.exchange.clone(),
                quantity: 0.0,
                price: snapshot.price,
            }),
        }
    }
    let (actions, intents) = {
        let current = state.0.lock().await;
        let limits = OverlayLimits {
            reentry_cash_usd: reentry_cash,
            ..overlay_limits(&current, config)
        };
        let effective = effective_overlay(&current, config);
        let mut actions =
            current
                .regime_overlay
                .plan_actions_at(&repriced, &effective, &limits, now_ts());
        actions.retain(may_go_out);
        let intents = actions
            .iter()
            .map(|action| {
                let evaluation = current
                    .regime_overlay
                    .assets
                    .get(&action.asset)
                    .map(|entry| entry.evaluation.clone())
                    .unwrap_or_default();
                RegimeOverlayIntent {
                    kind: action.kind,
                    mode: overlay.mode.as_str().to_string(),
                    rule: overlay.rule_label(),
                    asset: action.asset.clone(),
                    stage: action.stage,
                    remaining_usd: action.remaining_usd,
                    signal_as_of: evaluation.as_of,
                    close: evaluation.close,
                    sma: evaluation.sma,
                    trailing_return: evaluation.trailing_return,
                }
            })
            .collect::<Vec<_>>();
        (actions, intents)
    };
    let mut decisions = Vec::new();
    for (action, intent) in actions.iter().zip(intents) {
        if decisions.len() >= MAX_EXECUTIONS_PER_EVALUATION {
            break;
        }
        if action.exchange.trim().is_empty() {
            continue;
        }
        let Some(snapshot) = fresh(action) else {
            skipped.push(format!(
                "{}: no fresh {} market snapshot on {}",
                action.asset, action.symbol, action.exchange
            ));
            skipped_assets.push(action.asset.clone());
            continue;
        };
        decisions.push(TradeDecision {
            holdings: portfolio.gaps.mark(),
            trend_prices: repriced
                .iter()
                .map(|holding| (holding.asset.clone(), holding.price))
                .collect(),
            ..overlay_decision(action, &snapshot, intent)
        });
    }
    if !skipped_assets.is_empty() {
        // An unplannable order counts as no progress, so the asset waits for
        // its retry delay instead of being re-planned every tick.
        let mut current = state.0.lock().await;
        let now = now_ts();
        for asset in &skipped_assets {
            current.regime_overlay.record_attempt(asset, false, now);
        }
    }
    state
        .log(
            if skipped.is_empty() { "info" } else { "warn" },
            "regime_overlay",
            format!(
                "Regime overlay planned {} staged order(s) ({} mode); execution checks remain pending",
                decisions.len(),
                overlay.mode
            ),
            json!({
                "actions": actions,
                "skipped": skipped,
                "rule": overlay.rule_label(),
            }),
        )
        .await;
    decisions
}

/// What the re-entry order `decision` would buy if it were planned on
/// `portfolio`, at the prices it was planned on; 0 if it would not be. With
/// unchanged holdings this is its planned size.
pub(super) fn reentry_usd_now(
    state: &TradingState,
    config: &TradingConfig,
    decision: &TradeDecision,
    portfolio: &OctobotPortfolio,
    asset: &str,
) -> f64 {
    let mut holdings = overlay_holdings(portfolio);
    if !holdings.iter().any(|holding| holding.asset == asset) {
        holdings.push(OverlayHolding {
            asset: asset.to_string(),
            exchange: decision.exchange.clone(),
            quantity: 0.0,
            price: 0.0,
        });
    }
    for holding in &mut holdings {
        if let Some(price) = decision.trend_prices.get(&holding.asset) {
            holding.price = *price;
        }
    }
    let limits = OverlayLimits {
        reentry_cash_usd: reentry_cash_usd(portfolio),
        ..overlay_limits(state, config)
    };
    state
        .regime_overlay
        .plan_actions(&holdings, &effective_overlay(state, config), &limits)
        .iter()
        .find(|action| action.kind == OverlayActionKind::Reentry && action.asset == asset)
        .map_or(0.0, |action| action.amount_usd)
}

fn overlay_decision(
    action: &OverlayAction,
    snapshot: &MarketSnapshot,
    intent: RegimeOverlayIntent,
) -> TradeDecision {
    let (trade_action, signal) = match action.kind {
        OverlayActionKind::Exit => (TradeAction::Sell, -1.0),
        OverlayActionKind::Reentry => (TradeAction::Buy, 1.0),
    };
    TradeDecision {
        action: trade_action,
        exchange: snapshot.exchange.clone(),
        symbol: action.symbol.clone(),
        amount_usd: action.amount_usd,
        confidence: 1.0,
        rationale: format!("Regime overlay {}: {}", action.kind.as_str(), action.reason),
        blended_signal: signal,
        created_at: now_ts(),
        market_fetched_at: Some(snapshot.fetched_at),
        reference_price: Some(snapshot.price),
        sized_at: (action.kind == OverlayActionKind::Exit).then_some(action.price),
        market_regime: "regime_overlay".to_string(),
        regime_overlay: Some(intent),
        ..TradeDecision::hold("")
    }
}

/// Why a planned buy must not go ahead, if the overlay says its asset is
/// `off`. Used by discovery and the primary evaluation before execution, so a
/// coin the overlay has never tracked is checked before Gail buys it (and
/// would otherwise sell it again at the next refresh). A stored evaluation is
/// reused while it is younger than the refresh interval; otherwise the
/// asset's bars are fetched (cached) and evaluated, and the result is
/// recorded. `unknown` never blocks.
pub(super) async fn buy_block_reason(
    config: &TradingConfig,
    state: &SharedTradingState,
    candles: &VenueCandleClient,
    decision: &TradeDecision,
) -> Option<String> {
    let overlay = &config.quantitative.regime_overlay;
    if !overlay.enabled || !matches!(decision.action, TradeAction::Buy | TradeAction::StrongBuy) {
        return None;
    }
    let asset = symbol_base_asset(&decision.symbol)?.to_ascii_uppercase();
    let now = now_ts();
    let stored = {
        let current = state.0.lock().await;
        current
            .regime_overlay
            .assets
            .get(&asset)
            .filter(|entry| {
                entry
                    .evaluated_at
                    .is_some_and(|at| now - at < overlay.data_refresh_seconds as f64)
            })
            .map(|entry| entry.evaluation.clone())
    };
    let evaluation = match stored {
        Some(evaluation) => evaluation,
        None => {
            let (evaluation, exchange, error) = match candles
                .daily_bars_any_venue(Some(&decision.exchange), &asset, overlay.bars_to_fetch())
                .await
            {
                Ok(series) => (
                    evaluate_regime(
                        &series.bars,
                        now_ts(),
                        &overlay.rule,
                        overlay.lookback_days,
                        &overlay.cadence,
                    ),
                    Some(series.exchange.clone()),
                    None,
                ),
                Err(error) => (
                    RegimeEvaluation::unknown(format!("daily bars unavailable: {error}")),
                    None,
                    Some(error),
                ),
            };
            let mut current = state.0.lock().await;
            if let Some(switch) = current.regime_overlay.apply_evaluation(
                &asset,
                exchange,
                evaluation.clone(),
                error,
                now_ts(),
            ) {
                log_switch(&mut current, &switch, config);
            }
            evaluation
        }
    };
    (evaluation.signal == RegimeSignal::Off).then(|| {
        format!(
            "{asset} is off under the regime overlay ({}): {}",
            overlay.rule_label(),
            evaluation.reason
        )
    })
}

/// Execution-time check for every decision. Returns why it must not run:
/// a non-overlay buy of an `off` asset, or an overlay order whose asset was
/// excluded, or whose signal changed (or whose overlay was disabled), since
/// it was planned. Operator overrides are never blocked; a buy of an `off`
/// asset is logged instead.
pub(super) async fn execution_block_reason(
    config: &TradingConfig,
    state: &SharedTradingState,
    decision: &TradeDecision,
    side: &str,
) -> Option<String> {
    let overlay = &config.quantitative.regime_overlay;
    let intent = decision.regime_overlay.as_ref();
    if !overlay.enabled {
        return intent.map(|_| "regime overlay is disabled; overlay order dropped".to_string());
    }
    let asset = symbol_base_asset(&decision.symbol)?.to_ascii_uppercase();
    let (signal, excluded) = {
        let current = state.0.lock().await;
        (
            current.regime_overlay.signal_for(&asset),
            effective_overlay(&current, config).excludes(&asset),
        )
    };
    if let Some(intent) = intent
        && excluded
    {
        return Some(format!(
            "overlay {} of {asset} dropped: {asset} is excluded from the regime overlay",
            intent.kind.as_str()
        ));
    }
    match intent.map(|intent| intent.kind) {
        Some(OverlayActionKind::Exit) => (signal != RegimeSignal::Off).then(|| {
            format!(
                "overlay exit of {asset} dropped: regime is now {}",
                signal.as_str()
            )
        }),
        Some(OverlayActionKind::Reentry) => (signal != RegimeSignal::On).then(|| {
            format!(
                "overlay re-entry of {asset} dropped: regime is now {}",
                signal.as_str()
            )
        }),
        None if side == "buy" && signal == RegimeSignal::Off => {
            if decision.override_applied {
                state
                    .log_warn(
                        "regime_overlay",
                        format!(
                            "Operator override buys {asset} although the regime overlay has it off"
                        ),
                    )
                    .await;
                None
            } else {
                Some(format!(
                    "buy of {asset} blocked: regime overlay has it off ({})",
                    overlay.rule_label()
                ))
            }
        }
        None => None,
    }
}

// ---------------------------------------------------------------------------
// Execution bookkeeping
// ---------------------------------------------------------------------------

/// Paper-qualification key for an overlay order that passed every read-only
/// execution gate on `exchange` (the venue after routing). There is one key
/// per kind, venue, pair and stage, so each staged order is a distinct intent.
/// A replay of the same stage within the intent lease, such as a live-mode
/// retry held back by a closed gate, is a duplicate. The `regime_` prefix
/// keeps these keys apart from signal intents (`BUY|…`, `SELL|…`).
pub(super) fn paper_intent_key(
    intent: &RegimeOverlayIntent,
    exchange: &str,
    symbol: &str,
) -> Option<String> {
    let exchange = exchange.trim().to_ascii_uppercase();
    let symbol = symbol.trim().to_ascii_uppercase();
    if exchange.is_empty() || symbol.is_empty() {
        return None;
    }
    Some(format!(
        "regime_{}|{exchange}|{symbol}|{}",
        intent.kind.as_str(),
        intent.stage
    ))
}

/// Run an overlay decision through the normal execution path and book it.
pub(super) async fn execute(
    octobot: &OctobotClient,
    decision: &TradeDecision,
    state: &SharedTradingState,
    config: &TradingConfig,
    elm_model_fingerprint: Option<&str>,
) -> ExecutionOutcome {
    let outcome =
        execute_if_warranted(octobot, decision, state, config, elm_model_fingerprint).await;
    let Some(intent) = decision.regime_overlay.as_ref() else {
        return outcome;
    };
    let live_mode = config.quantitative.regime_overlay.is_live();
    let progressed = match &outcome {
        ExecutionOutcome::Placed { .. } => true,
        ExecutionOutcome::Paper { .. } => !live_mode,
        ExecutionOutcome::NotExecuted
        | ExecutionOutcome::Uncertain
        | ExecutionOutcome::RejectedBelowVenueMinimum(_) => false,
        // No attempt was made, so there is no retry delay either.
        ExecutionOutcome::Held => return outcome,
    };
    {
        let mut current = state.0.lock().await;
        current
            .regime_overlay
            .record_attempt(&intent.asset, progressed, now_ts());
        if !progressed && matches!(outcome, ExecutionOutcome::Paper { .. }) {
            // Live mode, but a global live gate held the order back: nothing
            // moved, so only the paper intent is counted.
            current.regime_overlay.record_gated_paper_intent();
        }
        if let ExecutionOutcome::RejectedBelowVenueMinimum(rejection) = &outcome {
            record_venue_minimum_rejection(&mut current, decision, intent, rejection);
        }
    }
    if !progressed {
        state.persist(&PathBuf::from(&config.data_path)).await;
        return outcome;
    }
    let (amount_usd, price, paper, order_id) = match &outcome {
        ExecutionOutcome::Paper { amount_usd, price } => (*amount_usd, *price, true, None),
        ExecutionOutcome::Placed {
            amount_usd,
            price,
            order_id,
        } => (*amount_usd, *price, false, Some(order_id.clone())),
        _ => return outcome,
    };
    let price = price.or(decision.reference_price).unwrap_or(0.0);
    let marker = match intent.kind {
        OverlayActionKind::Exit => "REGIME_OVERLAY_EXIT",
        OverlayActionKind::Reentry => "REGIME_OVERLAY_REENTRY",
    };
    let venue = if paper { "paper" } else { "live" };
    info!(
        asset = %intent.asset,
        exchange = %decision.exchange,
        amount_usd,
        price,
        stage = intent.stage,
        venue,
        "trading: {marker}"
    );
    {
        let mut current = state.0.lock().await;
        current.regime_overlay.record_execution(
            &intent.asset,
            intent.kind,
            amount_usd,
            price,
            paper,
            now_ts(),
        );
        current.log(
            "info",
            "regime_overlay",
            format!(
                "{marker} {} {} {} ${amount_usd:.2} ({venue}, stage {})",
                decision.exchange, decision.symbol, decision.action, intent.stage
            ),
            json!({
                "intent": intent,
                "amount_usd": amount_usd,
                "price": price,
                "paper": paper,
                "order_id": order_id,
            }),
        );
    }
    state.persist(&PathBuf::from(&config.data_path)).await;
    outcome
}

/// Hold back an overlay order the venue refused as below its minimal order
/// size, or that Gail's venue order rules held before OctoBot was called: the
/// same order is not planned again until it reaches the minimum or the regime
/// switches. Its intent lease is already released and nothing was created,
/// so the exit or re-entry record is unchanged. Gail's own hold is expected
/// and is logged at info; a refusal from OctoBot or the venue at warn.
fn record_venue_minimum_rejection(
    current: &mut TradingState,
    decision: &TradeDecision,
    intent: &RegimeOverlayIntent,
    rejection: &VenueMinimumRejection,
) {
    current.regime_overlay.record_venue_minimum_rejection(
        &intent.asset,
        intent.kind,
        decision.amount_usd,
        rejection.min_cost,
        rejection.min_amount,
        rejection.checked_by.as_deref(),
        now_ts(),
    );
    // The block keeps the larger of this refusal's minimum and any earlier one.
    let (min_cost, min_amount) = current
        .regime_overlay
        .assets
        .get(&intent.asset.trim().to_ascii_uppercase())
        .and_then(|entry| entry.venue_minimum.as_ref())
        .map_or((rejection.min_cost, rejection.min_amount), |block| {
            (block.min_cost_usd, block.min_amount)
        });
    info!(
        asset = %intent.asset,
        exchange = %decision.exchange,
        kind = intent.kind.as_str(),
        amount_usd = decision.amount_usd,
        min_cost = ?min_cost,
        min_amount = ?min_amount,
        checked_by = ?rejection.checked_by,
        stage = intent.stage,
        "trading: REGIME_OVERLAY_BELOW_VENUE_MINIMUM"
    );
    let minimum = match (min_cost, min_amount) {
        (Some(cost), Some(amount)) => format!("${cost:.2} or {amount} units"),
        (Some(cost), None) => format!("${cost:.2}"),
        (None, Some(amount)) => format!("{amount} units"),
        (None, None) => "unknown".to_string(),
    };
    let held_by_gail = rejection.checked_by.as_deref() == Some("gail");
    current.log(
        if held_by_gail { "info" } else { "warn" },
        "regime_overlay",
        format!(
            "REGIME_OVERLAY_BELOW_VENUE_MINIMUM {} {} {} ${:.2} (stage {}): below the venue minimum ({minimum}); held back until it reaches the minimum or the regime switches",
            decision.exchange,
            decision.symbol,
            intent.kind.as_str(),
            decision.amount_usd,
            intent.stage
        ),
        json!({
            "intent": intent,
            "amount_usd": decision.amount_usd,
            "min_cost": min_cost,
            "min_amount": min_amount,
            "order_cost": rejection.order_cost,
            "order_quantity": rejection.order_quantity,
            "checked_by": rejection.checked_by,
            "detail": rejection.message,
        }),
    );
}

// ---------------------------------------------------------------------------
// Status and metrics
// ---------------------------------------------------------------------------

/// `regime_overlay` section of `/v1/trading/status`.
pub fn status_json(state: &TradingState, config: &TradingConfig) -> Value {
    let overlay = effective_overlay(state, config);
    let overlay = overlay.as_ref();
    let holdings = current_holdings(state);
    let limits = overlay_limits(state, config);
    let actions = state
        .regime_overlay
        .plan_actions(&holdings, overlay, &limits);
    let venue_minimum_held = state
        .regime_overlay
        .venue_minimum_held_actions(&holdings, overlay, &limits);
    let held = holdings
        .iter()
        .map(|holding| (holding.asset.clone(), holding))
        .collect::<BTreeMap<_, _>>();
    let excluded_reason = exclusion_reason(state);
    let assets = state
        .regime_overlay
        .assets
        .iter()
        .map(|(asset, entry)| {
            let holding = held.get(asset);
            let pending = actions.iter().find(|action| &action.asset == asset);
            let excluded = overlay.excludes(asset);
            json!({
                "asset": asset,
                "symbol": entry.symbol,
                // `excluded` wins: the overlay acts on nothing else for it.
                "state": if excluded { "excluded" } else { entry.signal().as_str() },
                "signal": entry.signal().as_str(),
                "excluded": excluded,
                "excluded_reason": excluded.then_some(excluded_reason),
                "held": holding.is_some(),
                "holding_usd": holding.map(|holding| holding.value_usd()),
                "holding_exchange": holding.map(|holding| holding.exchange.clone()),
                "price": entry.evaluation.close,
                "sma": entry.evaluation.sma,
                "trailing_return": entry.evaluation.trailing_return,
                "signal_bar_close_at": entry.evaluation.as_of,
                "completed_bars": entry.evaluation.completed_bars,
                "reason": entry.evaluation.reason,
                "data_exchange": entry.data_exchange,
                "data_error": entry.data_error,
                "evaluated_at": entry.evaluated_at,
                "last_switch_at": entry.last_switch_at,
                "exit_record": entry.exit,
                "venue_minimum": entry.venue_minimum,
                "venue_minimum_held_usd": venue_minimum_held
                    .iter()
                    .find(|action| &action.asset == asset)
                    .map(|action| action.remaining_usd),
                "pending": pending.map(|action| json!({
                    "kind": action.kind,
                    "next_order_usd": action.amount_usd,
                    "remaining_usd": action.remaining_usd,
                    "stage": action.stage,
                    "exchange": action.exchange,
                    "retry_after": state.regime_overlay.retry_after(asset),
                })),
            })
        })
        .collect::<Vec<_>>();
    let pending_usd = |kind: OverlayActionKind| {
        actions
            .iter()
            .filter(|action| action.kind == kind)
            .map(|action| action.remaining_usd)
            .sum::<f64>()
    };
    json!({
        "enabled": overlay.enabled,
        "mode": overlay.mode.as_str(),
        "rule": overlay.rule.as_str(),
        "lookback_days": overlay.lookback_days,
        "cadence": overlay.cadence.as_str(),
        "exit_order_max_usd": overlay.exit_order_max_usd,
        "reentry": overlay.reentry.as_str(),
        "data_refresh_seconds": overlay.data_refresh_seconds,
        "live_exits_exempt_from_backtest_gate": overlay.exits_exempt_from_backtest_gate(),
        "paper_intents_qualify": overlay.paper_intents_qualify,
        "excluded_assets": overlay.excluded_assets,
        "excluded_assets_source": if excluded_assets_override(state).is_some() {
            "runtime_override"
        } else {
            "config"
        },
        "excluded_holdings_usd": holdings
            .iter()
            .filter(|holding| overlay.excludes(&holding.asset))
            .map(OverlayHolding::value_usd)
            .sum::<f64>(),
        "config_errors": overlay.config_errors,
        "min_order_usd": limits.min_order_usd,
        "entry_order_max_usd": limits.entry_order_max_usd,
        "reentry_cash_usd": limits.reentry_cash_usd,
        "reentry_scale": state.regime_overlay.reentry_scale(&holdings, overlay, &limits),
        "last_refresh_at": state.regime_overlay.last_refresh_at,
        "last_refresh_error": state.regime_overlay.last_refresh_error,
        "switches_total": state.regime_overlay.switches_total,
        "exit_orders_total": state.regime_overlay.exit_orders_total,
        "reentry_orders_total": state.regime_overlay.reentry_orders_total,
        "paper_intents_total": state.regime_overlay.paper_intents_total,
        "pending_exit_usd": pending_usd(OverlayActionKind::Exit),
        "pending_reentry_usd": pending_usd(OverlayActionKind::Reentry),
        "pending_orders": actions.len(),
        "venue_minimum_rejections_total": state.regime_overlay.venue_minimum_rejections_total,
        "venue_minimum_held_orders": venue_minimum_held.len(),
        "venue_minimum_held_usd": venue_minimum_held
            .iter()
            .map(|action| action.remaining_usd)
            .sum::<f64>(),
        "assets": assets,
    })
}

fn metric_label(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .take(32)
        .collect()
}

/// Prometheus lines for the overlay. Alert on, for example,
/// `gail_trading_regime_overlay_last_refresh_timestamp_seconds` falling more
/// than a few refresh intervals behind while the overlay is enabled.
pub fn prometheus_metrics(state: &TradingState, config: &TradingConfig) -> String {
    let overlay = effective_overlay(state, config);
    let overlay = overlay.as_ref();
    let overlay_state: &RegimeOverlayState = &state.regime_overlay;
    let mut out = String::new();
    out.push_str("# HELP gail_trading_regime_overlay_enabled Regime overlay enabled (1) or not (0), by mode.\n# TYPE gail_trading_regime_overlay_enabled gauge\n");
    out.push_str(&format!(
        "gail_trading_regime_overlay_enabled{{mode=\"{}\"}} {}\n",
        metric_label(overlay.mode.as_str()),
        u8::from(overlay.enabled)
    ));
    if !overlay.enabled && overlay_state.assets.is_empty() {
        return out;
    }
    out.push_str("# HELP gail_trading_regime_overlay_asset_state Regime per asset: 1 on, 0 off, -1 unknown.\n# TYPE gail_trading_regime_overlay_asset_state gauge\n");
    for (asset, entry) in overlay_state.assets.iter().take(64) {
        let value = match entry.signal() {
            RegimeSignal::On => 1,
            RegimeSignal::Off => 0,
            RegimeSignal::Unknown => -1,
        };
        out.push_str(&format!(
            "gail_trading_regime_overlay_asset_state{{asset=\"{}\"}} {value}\n",
            metric_label(asset)
        ));
    }
    let holdings = current_holdings(state);
    let limits = overlay_limits(state, config);
    let actions = overlay_state.plan_actions(&holdings, overlay, &limits);
    out.push_str("# HELP gail_trading_regime_overlay_pending_usd Holding value still to exit, or amount still to restore.\n# TYPE gail_trading_regime_overlay_pending_usd gauge\n");
    for kind in [OverlayActionKind::Exit, OverlayActionKind::Reentry] {
        let value = actions
            .iter()
            .filter(|action| action.kind == kind)
            .map(|action| action.remaining_usd)
            .sum::<f64>();
        out.push_str(&format!(
            "gail_trading_regime_overlay_pending_usd{{kind=\"{}\"}} {value}\n",
            kind.as_str()
        ));
    }
    let held = overlay_state.venue_minimum_held_actions(&holdings, overlay, &limits);
    out.push_str("# HELP gail_trading_regime_overlay_venue_minimum_held_usd Value of overlay orders held back because the venue refused them as below its minimal order size.\n# TYPE gail_trading_regime_overlay_venue_minimum_held_usd gauge\n");
    for kind in [OverlayActionKind::Exit, OverlayActionKind::Reentry] {
        let value = held
            .iter()
            .filter(|action| action.kind == kind)
            .map(|action| action.remaining_usd)
            .sum::<f64>();
        out.push_str(&format!(
            "gail_trading_regime_overlay_venue_minimum_held_usd{{kind=\"{}\"}} {value}\n",
            kind.as_str()
        ));
    }
    for (name, kind, help, value) in [
        (
            "gail_trading_regime_overlay_switches_total",
            "counter",
            "Regime switches between on and off across tracked assets.",
            overlay_state.switches_total as f64,
        ),
        (
            "gail_trading_regime_overlay_exit_orders_total",
            "counter",
            "Overlay exit orders placed live or accepted as paper intents.",
            overlay_state.exit_orders_total as f64,
        ),
        (
            "gail_trading_regime_overlay_reentry_orders_total",
            "counter",
            "Overlay re-entry orders placed live or accepted as paper intents.",
            overlay_state.reentry_orders_total as f64,
        ),
        (
            "gail_trading_regime_overlay_paper_intents_total",
            "counter",
            "Overlay orders recorded as paper intents.",
            overlay_state.paper_intents_total as f64,
        ),
        (
            "gail_trading_regime_overlay_venue_minimum_rejections_total",
            "counter",
            "Overlay orders the venue refused as below its minimal order size.",
            overlay_state.venue_minimum_rejections_total as f64,
        ),
        (
            "gail_trading_regime_overlay_last_refresh_timestamp_seconds",
            "gauge",
            "Unix time of the last daily-bar refresh; 0 if none.",
            overlay_state.last_refresh_at.unwrap_or(0.0),
        ),
        (
            "gail_trading_regime_overlay_excluded_assets",
            "gauge",
            "Assets the overlay leaves alone (excluded_assets or its runtime override).",
            overlay.excluded_assets.len() as f64,
        ),
    ] {
        out.push_str(&format!(
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::trading::backtest::{ApproachAssessment, BacktestSummary};
    use crate::trading::economics::TradeEconomics;
    use crate::trading::evidence::SOURCE_OVERLAY;
    use crate::trading::octobot::CurrencyBalance;
    use crate::trading::quantitative::regime::{RegimeOverlayConfig, RegimeOverlayMode};
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // Every fixture below is a loopback mock and a temporary directory. No
    // test can reach a real venue, OctoBot or the deployed state.

    fn overlay_config(
        server: &MockServer,
        storage: &tempfile::TempDir,
        mode: RegimeOverlayMode,
    ) -> TradingConfig {
        let mut config = TradingConfig {
            enabled: true,
            octobot_base_url: server.uri(),
            data_path: storage.path().join("state.json").display().to_string(),
            live_execution_enabled: true,
            backtesting_enabled: true,
            ..TradingConfig::default()
        };
        config.quantitative.regime_overlay = RegimeOverlayConfig {
            enabled: true,
            mode,
            ..RegimeOverlayConfig::default()
        };
        config.normalize();
        config
    }

    /// OctoBot holding 0.002 BTC ($100) and 1000 USDT on binance, BTC at 50,000.
    async fn mount_octobot(server: &MockServer, expected_orders: u64) {
        mount_octobot_book(server, expected_orders, &["BTC"]).await;
    }

    /// OctoBot holding 0.002 of each of `assets` ($100 each) and 1000 USDT on
    /// binance. The ticker prices every pair at 50,000; only BTC/USDT has an
    /// activated market, so only a BTC order can be placed live.
    async fn mount_octobot_book(server: &MockServer, expected_orders: u64, assets: &[&str]) {
        mount_octobot_book_replying(
            server,
            expected_orders,
            assets,
            (0.002, 100.0),
            ResponseTemplate::new(200).set_body_json(json!({
                "id":"fixture-order","symbol":"BTC/USDT","side":"sell","price":50000,"status":"submitted"
            })),
        )
        .await;
    }

    /// [`mount_octobot_book`] holding `(quantity, value_usd)` of each asset,
    /// whose order endpoint answers `order_reply`.
    async fn mount_octobot_book_replying(
        server: &MockServer,
        expected_orders: u64,
        assets: &[&str],
        (quantity, value_usd): (f64, f64),
        order_reply: ResponseTemplate,
    ) {
        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .mount(server)
            .await;
        let mut portfolio = serde_json::Map::new();
        for asset in assets {
            portfolio.insert(
                asset.to_string(),
                json!({"free":quantity,"total":quantity,"value_usd":value_usd,
                    "exchanges":{"binance":{"free":quantity,"total":quantity,"value_usd":value_usd}}}),
            );
        }
        portfolio.insert(
            "USDT".into(),
            json!({"free":1000,"total":1000,"value_usd":1000,
                "exchanges":{"binance":{"free":1000,"total":1000,"value_usd":1000}}}),
        );
        portfolio.insert(
            "total_value_usd".into(),
            json!(1000.0 + value_usd * assets.len() as f64),
        );
        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(Value::Object(portfolio)))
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
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"name":"binance","exchange_id":"binance-id","enabled":true,
                    "symbols": assets.iter().map(|asset| format!("{asset}/USDT")).collect::<Vec<_>>()}
            ])))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"last":50000,"timestamp":now_ts()})),
            )
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol=BTC%2FUSDT">Binance</a>"#,
            ))
            .mount(server)
            .await;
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
            .respond_with(order_reply)
            .expect(expected_orders)
            .mount(server)
            .await;
    }

    async fn order_posts(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| {
                request.method.as_str() == "POST" && request.url.path() == "/api/orders"
            })
            .count()
    }

    /// The build fingerprint `execute_if_warranted` qualifies for `config`
    /// (no ELM model in these fixtures).
    fn paper_revision(config: &TradingConfig) -> String {
        super::super::paper_decision_fingerprint(crate::build_info::revision(), None, config)
    }

    /// Paper-qualify the fixture build so only the gates under test remain.
    async fn qualify_paper(state: &SharedTradingState, config: &TradingConfig) {
        let revision = paper_revision(config);
        let policy = super::super::paper_qualification_policy(config);
        let mut current = state.0.lock().await;
        for index in 0..config.paper_qualification_min_validated_intents {
            current.paper_qualification.observe_intent(
                SOURCE_OVERLAY,
                &revision,
                &format!("fixture:{index}"),
                (index + 1) * (config.paper_qualification_min_evaluations + 1),
                now_ts(),
                policy,
            );
        }
    }

    fn evaluation(signal: RegimeSignal) -> RegimeEvaluation {
        RegimeEvaluation {
            signal,
            close: Some(50_000.0),
            sma: Some(if signal == RegimeSignal::Off {
                55_000.0
            } else {
                45_000.0
            }),
            as_of: Some(now_ts() - 3_600.0),
            completed_bars: 60,
            reason: "fixture".to_string(),
            ..RegimeEvaluation::default()
        }
    }

    async fn set_signal(state: &SharedTradingState, asset: &str, signal: RegimeSignal) {
        state.0.lock().await.regime_overlay.apply_evaluation(
            asset,
            Some("binance".into()),
            evaluation(signal),
            None,
            now_ts(),
        );
    }

    /// `asset` was sold from `sleeve_usd` worth of it and is on again, so what
    /// is missing now is to be bought back.
    async fn sold_and_on_again(
        state: &SharedTradingState,
        config: &TradingConfig,
        (asset, exchange, price): (&str, &str, f64),
        sleeve_usd: f64,
    ) {
        set_signal(state, asset, RegimeSignal::Off).await;
        {
            let mut current = state.0.lock().await;
            let limits = overlay_limits(&current, config);
            let sleeve = OverlayHolding {
                asset: asset.into(),
                exchange: exchange.into(),
                quantity: sleeve_usd / price,
                price,
            };
            current.regime_overlay.sync_exit_records(
                &[sleeve],
                &config.quantitative.regime_overlay,
                &limits,
                now_ts(),
            );
        }
        set_signal(state, asset, RegimeSignal::On).await;
    }

    /// $25 more than the $100 of BTC in the fixture book.
    const BTC_SLEEVE: ((&str, &str, f64), f64) = (("BTC", "binance", 50_000.0), 125.0);

    /// Turn `assets` off and record their pre-exit sleeves from the fixture
    /// book, as the pruning review does before it plans exits.
    async fn start_exits(state: &SharedTradingState, config: &TradingConfig, assets: &[&str]) {
        for asset in assets {
            set_signal(state, asset, RegimeSignal::Off).await;
        }
        let mut current = state.0.lock().await;
        let limits = overlay_limits(&current, config);
        current.regime_overlay.sync_exit_records(
            &overlay_holdings(&book_portfolio(assets)),
            &config.quantitative.regime_overlay,
            &limits,
            now_ts(),
        );
    }

    fn btc_portfolio() -> OctobotPortfolio {
        book_portfolio(&["BTC"])
    }

    /// The portfolio `mount_octobot_book` serves, as Gail parses it.
    fn book_portfolio(assets: &[&str]) -> OctobotPortfolio {
        let balance = CurrencyBalance {
            free: 0.002,
            locked: 0.0,
            total: 0.002,
            value_usd: Some(100.0),
        };
        let balances = assets
            .iter()
            .map(|asset| (asset.to_string(), balance.clone()))
            .collect::<HashMap<_, _>>();
        OctobotPortfolio {
            currencies: balances.clone(),
            total_value_usd: Some(100.0 * assets.len() as f64),
            exchange_currencies: HashMap::from([("binance".to_string(), balances)]),
            ..OctobotPortfolio::default()
        }
    }

    fn overlay_order(kind: OverlayActionKind, mode: RegimeOverlayMode) -> TradeDecision {
        staged_overlay_order("BTC", kind, mode, 1)
    }

    /// A planned $25 overlay order for `asset` at `stage`, priced at 50,000
    /// from a fresh binance snapshot.
    fn staged_overlay_order(
        asset: &str,
        kind: OverlayActionKind,
        mode: RegimeOverlayMode,
        stage: u32,
    ) -> TradeDecision {
        let symbol = format!("{asset}/USDT");
        let snapshot = MarketSnapshot {
            exchange: "binance".into(),
            symbol: symbol.clone(),
            price: 50_000.0,
            fetched_at: now_ts(),
            ..MarketSnapshot::default()
        };
        let action = OverlayAction {
            asset: asset.into(),
            exchange: "binance".into(),
            symbol,
            kind,
            amount_usd: 25.0,
            price: 50_000.0,
            remaining_usd: 100.0,
            stage,
            reason: "fixture".into(),
        };
        let intent = RegimeOverlayIntent {
            kind,
            mode: mode.as_str().to_string(),
            rule: "close_above_sma(50, daily)".into(),
            asset: asset.into(),
            stage,
            remaining_usd: 100.0,
            signal_as_of: None,
            close: None,
            sma: None,
            trailing_return: None,
        };
        overlay_decision(&action, &snapshot, intent)
    }

    /// A per-trade signal decision that clears the net-edge gate.
    fn signal_order(action: TradeAction) -> TradeDecision {
        let now = now_ts();
        TradeDecision {
            action,
            exchange: "binance".into(),
            symbol: "BTC/USDT".into(),
            amount_usd: 25.0,
            confidence: 0.9,
            created_at: now,
            market_fetched_at: Some(now),
            reference_price: Some(50_000.0),
            economics: TradeEconomics {
                expected_gross_edge_bps: 300.0,
                estimated_round_trip_cost_bps: 44.0,
                expected_net_edge_bps: 256.0,
                required_net_edge_bps: 15.0,
                calibration_multiplier: 1.0,
            },
            ..TradeDecision::hold("")
        }
    }

    #[tokio::test]
    async fn paper_mode_overlay_exit_stays_a_paper_intent_even_with_live_permission() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let mut config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        // Every global live gate passes: only the overlay's paper mode is left.
        config.backtesting_enabled = false;
        mount_octobot(&server, 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        {
            let mut current = state.0.lock().await;
            let limits = overlay_limits(&current, &config);
            current.regime_overlay.sync_exit_records(
                &overlay_holdings(&btc_portfolio()),
                &config.quantitative.regime_overlay,
                &limits,
                now_ts(),
            );
        }
        let intents_before = state.0.lock().await.paper_qualification.validated_intents;

        let decision = overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Paper);
        let outcome = execute(&client, &decision, &state, &config, None).await;

        assert!(
            matches!(outcome, ExecutionOutcome::Paper { amount_usd, .. } if amount_usd == 25.0)
        );
        assert_eq!(order_posts(&server).await, 0, "paper mode never orders");
        let current = state.0.lock().await;
        assert_eq!(current.trade_count, 0);
        assert_eq!(
            current.paper_qualification.validated_intents,
            intents_before + 1,
            "a gated overlay paper intent is qualification evidence by default"
        );
        assert_eq!(current.regime_overlay.paper_intents_total, 1);
        let record = current.regime_overlay.assets["BTC"].exit.as_ref().unwrap();
        assert!((record.exited_quantity - 25.0 / 50_000.0).abs() < 1e-12);
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.category == "regime_overlay"
                    && entry.message.contains("REGIME_OVERLAY_EXIT"))
        );
        drop(current);
        server.verify().await;
    }

    /// Five held assets, all `off`; BTC last because it is the only pair the
    /// fixture venue can place live.
    const OFF_BOOK: [&str; 5] = ["ADA", "ETH", "SOL", "XRP", "BTC"];

    #[tokio::test]
    async fn gated_overlay_paper_exits_alone_paper_qualify_the_build() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        assert!(config.quantitative.regime_overlay.paper_intents_qualify);
        mount_octobot_book(&server, 0, &OFF_BOOK).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        // A long-running bridge whose signal path has held on every
        // evaluation of this build, so no signal intent was ever observed.
        state.0.lock().await.evaluation_count = 35_000;
        start_exits(&state, &config, &OFF_BOOK).await;
        let revision = paper_revision(&config);
        let policy = super::super::paper_qualification_policy(&config);

        for (index, asset) in OFF_BOOK.iter().enumerate() {
            if index == OFF_BOOK.len() - 1 {
                // The build completes its evaluation quota before the last exit.
                state.0.lock().await.evaluation_count += config.paper_qualification_min_evaluations;
            }
            let exit =
                staged_overlay_order(asset, OverlayActionKind::Exit, RegimeOverlayMode::Paper, 1);
            let outcome = execute(&client, &exit, &state, &config, None).await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{asset}: {outcome:?}"
            );
            let current = state.0.lock().await;
            assert_eq!(current.paper_qualification.build_revision, revision);
            assert_eq!(
                current.paper_qualification.validated_intents,
                index as u64 + 1
            );
            assert_eq!(
                current
                    .paper_qualification
                    .is_qualified(&revision, now_ts(), policy),
                index == OFF_BOOK.len() - 1,
                "qualified only with {} intents and {} evaluations",
                config.paper_qualification_min_validated_intents,
                config.paper_qualification_min_evaluations
            );
        }

        assert_eq!(order_posts(&server).await, 0, "paper mode never orders");
        let current = state.0.lock().await;
        assert_eq!(current.paper_qualification.observed_evaluations, 100);
        assert_eq!(current.paper_qualification.duplicate_intents_rejected, 0);
        assert!(current.paper_qualification.qualified_at.is_some());
        assert_eq!(current.regime_overlay.paper_intents_total, 5);
        assert!(current.activity_log.iter().any(|entry| {
            entry.category == "paper"
                && entry.context["source"] == "regime_overlay"
                && entry.context["intent_key"] == "regime_exit|BINANCE|SOL/USDT|1"
        }));
        assert!(current.activity_log.iter().any(|entry| {
            entry.category == "regime_overlay"
                && entry.message.contains("recorded as a paper intent")
                && entry.context["paper_qualification"]["counted"] == true
        }));
        drop(current);
        server.verify().await;
    }

    #[tokio::test]
    async fn overlay_orders_that_fail_a_gate_or_cannot_be_priced_never_count() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        // The book holds BTC only, so an ETH exit has nothing to sell.
        mount_octobot(&server, 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        start_exits(&state, &config, &["BTC"]).await;
        set_signal(&state, "ETH", RegimeSignal::Off).await;

        let exit = || overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Paper);
        let mut unpriced = exit();
        unpriced.reference_price = None;
        let mut stale_snapshot = exit();
        stale_snapshot.market_fetched_at =
            Some(now_ts() - config.market_snapshot_ttl_seconds - 60.0);
        let mut expired_plan = exit();
        expired_plan.created_at = now_ts() - config.advisory_ttl_seconds - 60.0;
        let mut below_minimum = exit();
        below_minimum.amount_usd = config.micro_trade_min_usd / 2.0;
        let cases = [
            (
                "no balance",
                staged_overlay_order("ETH", OverlayActionKind::Exit, RegimeOverlayMode::Paper, 1),
            ),
            ("no reference price", unpriced),
            ("stale snapshot", stale_snapshot),
            ("expired plan", expired_plan),
            ("below the minimum order", below_minimum),
        ];
        for (label, decision) in cases {
            let outcome = execute(&client, &decision, &state, &config, None).await;
            assert_eq!(outcome, ExecutionOutcome::NotExecuted, "{label}");
        }
        // The signal changed after the exit was planned.
        set_signal(&state, "BTC", RegimeSignal::On).await;
        let outcome = execute(&client, &exit(), &state, &config, None).await;
        assert_eq!(outcome, ExecutionOutcome::NotExecuted, "signal changed");

        let current = state.0.lock().await;
        assert_eq!(current.paper_qualification.validated_intents, 0);
        assert_eq!(current.paper_qualification.duplicate_intents_rejected, 0);
        assert!(
            current.paper_qualification.build_revision.is_empty(),
            "no paper window was started"
        );
        assert_eq!(current.regime_overlay.paper_intents_total, 0);
        assert_eq!(order_posts(&server).await, 0);
    }

    #[tokio::test]
    async fn a_replayed_overlay_stage_counts_once_within_the_intent_lease() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        mount_octobot(&server, 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        start_exits(&state, &config, &["BTC"]).await;

        let stage = |stage| {
            staged_overlay_order(
                "BTC",
                OverlayActionKind::Exit,
                RegimeOverlayMode::Paper,
                stage,
            )
        };
        for decision in [stage(1), stage(1), stage(2), stage(2), stage(1)] {
            let outcome = execute(&client, &decision, &state, &config, None).await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{outcome:?}"
            );
        }
        let current = state.0.lock().await;
        assert_eq!(
            current.paper_qualification.validated_intents, 2,
            "one intent per stage"
        );
        assert_eq!(current.paper_qualification.duplicate_intents_rejected, 3);
        assert!(current.activity_log.iter().any(|entry| {
            entry.category == "paper"
                && entry.message == "Duplicate paper intent rejected"
                && entry.context["intent_key"] == "regime_exit|BINANCE|BTC/USDT|1"
        }));
    }

    #[tokio::test]
    async fn overlay_paper_intents_never_qualify_when_the_flag_is_off() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let mut config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        config.quantitative.regime_overlay.paper_intents_qualify = false;
        mount_octobot_book(&server, 0, &OFF_BOOK).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        start_exits(&state, &config, &OFF_BOOK).await;
        state.0.lock().await.evaluation_count += config.paper_qualification_min_evaluations;

        for asset in OFF_BOOK {
            let exit =
                staged_overlay_order(asset, OverlayActionKind::Exit, RegimeOverlayMode::Paper, 1);
            let outcome = execute(&client, &exit, &state, &config, None).await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{asset}: {outcome:?}"
            );
        }
        let current = state.0.lock().await;
        assert_eq!(current.regime_overlay.paper_intents_total, 5);
        assert_eq!(current.paper_qualification.validated_intents, 0);
        assert!(current.paper_qualification.build_revision.is_empty());
        assert!(!current.paper_qualification.is_qualified(
            &paper_revision(&config),
            now_ts(),
            super::super::paper_qualification_policy(&config)
        ));
        assert!(
            !current
                .activity_log
                .iter()
                .any(|entry| entry.category == "paper"),
            "no qualification evidence is recorded"
        );
        assert!(current.activity_log.iter().any(|entry| {
            entry.category == "regime_overlay"
                && entry.context["paper_qualification"]["enabled"] == false
                && entry.context["paper_qualification"]["counted"] == false
        }));
        drop(current);
        server.verify().await;
    }

    /// The production deadlock: the overlay is live, the operator has not
    /// granted permission (the auto gate is on), the backtest gate is closed,
    /// and the signal path never produces a paper intent. Overlay exits held
    /// back by paper qualification are the evidence that opens it.
    #[tokio::test]
    async fn held_back_live_overlay_exits_qualify_the_build_and_then_go_live() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let mut config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        config.live_execution_enabled = false;
        config.live_execution_auto_gate_enabled = true;
        // Exactly one order reaches OctoBot: the BTC exit after qualification.
        mount_octobot_book(&server, 1, &OFF_BOOK).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        state.0.lock().await.evaluation_count = 35_000;
        start_exits(&state, &config, &OFF_BOOK).await;
        let revision = paper_revision(&config);
        let policy = super::super::paper_qualification_policy(&config);
        let exit = |asset| {
            staged_overlay_order(asset, OverlayActionKind::Exit, RegimeOverlayMode::Live, 1)
        };

        for asset in OFF_BOOK {
            let outcome = execute(&client, &exit(asset), &state, &config, None).await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{asset} is held back until the build qualifies: {outcome:?}"
            );
        }
        {
            let current = state.0.lock().await;
            assert_eq!(current.paper_qualification.validated_intents, 5);
            assert!(
                !current
                    .paper_qualification
                    .is_qualified(&revision, now_ts(), policy),
                "no evaluations observed yet"
            );
            assert_eq!(current.regime_overlay.exit_orders_total, 0);
            assert_eq!(current.trade_count, 0);
        }

        // A retry within the lease is a duplicate and does not count again.
        execute(&client, &exit("ADA"), &state, &config, None).await;
        assert_eq!(
            state.0.lock().await.paper_qualification.validated_intents,
            5
        );

        // After the evaluation quota, the next held-back retry completes the
        // window. That order was checked before the observation, so it stays
        // a paper intent.
        state.0.lock().await.evaluation_count += config.paper_qualification_min_evaluations;
        let outcome = execute(&client, &exit("ADA"), &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Paper { .. }),
            "{outcome:?}"
        );
        assert!(
            state
                .0
                .lock()
                .await
                .paper_qualification
                .is_qualified(&revision, now_ts(), policy)
        );

        // The auto gate now opens: paper-qualified, and the exit is exempt
        // from the closed backtest gate.
        let outcome = execute(&client, &exit("BTC"), &state, &config, None).await;
        assert!(
            matches!(&outcome, ExecutionOutcome::Placed { order_id, .. } if order_id == "fixture-order"),
            "{outcome:?}"
        );
        let current = state.0.lock().await;
        assert_eq!(current.trade_count, 1);
        assert_eq!(current.regime_overlay.exit_orders_total, 1);
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.message == "LIVE_EXECUTION_AUTO_ENABLED")
        );
        drop(current);
        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    /// Evaluations completed before the first overlay order count, so the
    /// distinct intents are all that is left to collect. They stay paper.
    #[tokio::test]
    async fn evaluations_before_the_first_held_back_exit_count_towards_the_window() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let mut config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        config.live_execution_enabled = false;
        config.live_execution_auto_gate_enabled = true;
        // Exactly one order reaches OctoBot: the BTC exit after qualification.
        mount_octobot_book(&server, 1, &OFF_BOOK).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        // Earlier builds completed these; none of them may count.
        state.0.lock().await.evaluation_count = 35_000;
        start_exits(&state, &config, &OFF_BOOK).await;
        let revision = paper_revision(&config);
        let policy = super::super::paper_qualification_policy(&config);
        for _ in 0..=config.paper_qualification_min_evaluations {
            super::super::record_completed_evaluation(&state, &config, None, now_ts(), now_ts())
                .await;
        }
        {
            let current = state.0.lock().await;
            let window = &current.paper_qualification;
            assert_eq!(window.build_revision, revision);
            assert_eq!(window.evaluation_count_at_start, 35_001);
            assert_eq!(
                window.observed_evaluations,
                config.paper_qualification_min_evaluations
            );
            assert!(!window.is_qualified(&revision, now_ts(), policy));
        }

        let exit = |asset| {
            staged_overlay_order(asset, OverlayActionKind::Exit, RegimeOverlayMode::Live, 1)
        };
        for (index, asset) in OFF_BOOK.iter().enumerate() {
            let outcome = execute(&client, &exit(asset), &state, &config, None).await;
            assert!(
                matches!(outcome, ExecutionOutcome::Paper { .. }),
                "{asset} is one of the intents the window needs: {outcome:?}"
            );
            assert_eq!(
                state
                    .0
                    .lock()
                    .await
                    .paper_qualification
                    .is_qualified(&revision, now_ts(), policy),
                index == OFF_BOOK.len() - 1,
                "{asset}"
            );
        }
        assert_eq!(order_posts(&server).await, 0);

        let outcome = execute(&client, &exit("BTC"), &state, &config, None).await;
        assert!(
            matches!(&outcome, ExecutionOutcome::Placed { order_id, .. } if order_id == "fixture-order"),
            "{outcome:?}"
        );
        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    #[tokio::test]
    async fn live_backtest_exemption_applies_to_overlay_exits_only() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        assert!(
            config
                .quantitative
                .regime_overlay
                .exits_exempt_from_backtest_gate()
        );
        // Exactly one order reaches OctoBot: the overlay exit.
        mount_octobot(&server, 1).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        assert!(
            state.0.lock().await.last_backtest.is_none(),
            "the backtest gate is closed"
        );

        set_signal(&state, "BTC", RegimeSignal::Off).await;
        let exit = overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Live);
        let outcome = execute(&client, &exit, &state, &config, None).await;
        assert!(
            matches!(&outcome, ExecutionOutcome::Placed { order_id, .. } if order_id == "fixture-order"),
            "{outcome:?}"
        );
        {
            let current = state.0.lock().await;
            assert_eq!(current.trade_count, 1);
            let trade = current.trade_history.back().unwrap();
            assert_eq!(trade.regime_overlay, Some(OverlayActionKind::Exit));
            assert!(trade.rationale.starts_with("Regime overlay exit"));
            assert!(
                current.outcome_ledger.observations.is_empty(),
                "overlay orders stay out of signal calibration"
            );
            assert!(
                current
                    .activity_log
                    .iter()
                    .any(|entry| entry.message.contains("backtest-gate exemption"))
            );
            assert_eq!(current.regime_overlay.exit_orders_total, 1);
        }

        // A re-entry adds exposure, so the closed gate keeps it a paper intent.
        sold_and_on_again(&state, &config, BTC_SLEEVE.0, BTC_SLEEVE.1).await;
        let reentry = overlay_order(OverlayActionKind::Reentry, RegimeOverlayMode::Live);
        let outcome = execute(&client, &reentry, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Paper { .. }),
            "{outcome:?}"
        );
        {
            let current = state.0.lock().await;
            assert_eq!(
                current.regime_overlay.reentry_orders_total, 0,
                "a held-back re-entry is not an order"
            );
            assert_eq!(current.regime_overlay.paper_intents_total, 1);
        }

        // So does a per-trade signal sell.
        let outcome = execute_if_warranted(
            &client,
            &signal_order(TradeAction::Sell),
            &state,
            &config,
            None,
        )
        .await;
        assert!(
            matches!(outcome, ExecutionOutcome::Paper { .. }),
            "{outcome:?}"
        );

        // With the exemption turned off, the overlay exit waits for the gate too.
        let mut strict = config.clone();
        strict
            .quantitative
            .regime_overlay
            .live_exits_exempt_from_backtest_gate = Some(false);
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        let outcome = execute(&client, &exit, &state, &strict, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Paper { .. }),
            "{outcome:?}"
        );

        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    #[tokio::test]
    async fn live_overlay_reentry_executes_once_the_backtest_gate_is_open() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        mount_octobot(&server, 1).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        state.0.lock().await.last_backtest = Some(BacktestSummary {
            assessment: ApproachAssessment::Viable,
            profitability_pct: Some(config.backtest_profitability_threshold + 1.0),
            total_trades: 20,
            ..BacktestSummary::incomplete("isolated fixture, never production evidence")
        });
        sold_and_on_again(&state, &config, BTC_SLEEVE.0, BTC_SLEEVE.1).await;
        let reentry = overlay_order(OverlayActionKind::Reentry, RegimeOverlayMode::Live);
        let outcome = execute(&client, &reentry, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Placed { .. }),
            "{outcome:?}"
        );
        let current = state.0.lock().await;
        assert_eq!(
            current.trade_history.back().unwrap().regime_overlay,
            Some(OverlayActionKind::Reentry)
        );
        assert_eq!(current.regime_overlay.reentry_orders_total, 1);
        drop(current);
        server.verify().await;
    }

    /// The evaluation loop holds a buy for a coin that no advisor named. A
    /// trend order for the same coin in the same state still goes out.
    #[tokio::test]
    async fn a_trend_order_needs_no_advisor() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        mount_octobot(&server, 1).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        state.0.lock().await.last_backtest = Some(BacktestSummary {
            assessment: ApproachAssessment::Viable,
            profitability_pct: Some(config.backtest_profitability_threshold + 1.0),
            total_trades: 20,
            ..BacktestSummary::incomplete("isolated fixture, never production evidence")
        });
        sold_and_on_again(&state, &config, BTC_SLEEVE.0, BTC_SLEEVE.1).await;

        let advice = super::super::advisor::AiAdvice {
            provider: "test".into(),
            model: None,
            action: "strong_buy".into(),
            confidence: 0.95,
            reasoning: String::new(),
            suggested_amount_usd: None,
            risk_score: 0.2,
            risk_flags: Vec::new(),
            target_symbol: Some("ETH/USDT".into()),
            raw_response: String::new(),
            parsed_ok: true,
            weight: 1.0,
            prompt_variant: "v1".into(),
            prompt_hash: String::new(),
        };
        let consensus = super::super::advisor::aggregate_consensus(vec![advice.clone(), advice], 0);
        let bitcoin = MarketSnapshot {
            exchange: "binance".into(),
            symbol: "BTC/USDT".into(),
            price: 50_000.0,
            fetched_at: now_ts(),
            ..MarketSnapshot::default()
        };
        let fuzzy =
            super::super::fuzzy::FuzzyEngine::new().evaluate(&super::super::fuzzy::FuzzyInputs {
                price_trend: 1.0,
                volume_ratio: 2.0,
                ai_consensus: consensus.signal,
                research_sentiment: 0.0,
                portfolio_exposure: 0.0,
            });
        let (signal, stopped) = super::super::decide_for_target(
            &super::super::decision::DecisionEngine::new(0.4),
            &fuzzy,
            &consensus,
            Some(&bitcoin),
            &*state.0.lock().await,
            &config,
            false,
        );
        assert_eq!(signal.action, TradeAction::Hold);
        assert!(stopped.is_some(), "{signal:?}");

        let reentry = overlay_order(OverlayActionKind::Reentry, RegimeOverlayMode::Live);
        let outcome = execute(&client, &reentry, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Placed { .. }),
            "{outcome:?}"
        );
        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    /// Gail's view of a binance BTC holding worth `value_usd` at 50,000.
    fn btc_worth(value_usd: f64) -> OctobotPortfolio {
        let balance = CurrencyBalance {
            free: value_usd / 50_000.0,
            locked: 0.0,
            total: value_usd / 50_000.0,
            value_usd: Some(value_usd),
        };
        let balances = HashMap::from([("BTC".to_string(), balance)]);
        OctobotPortfolio {
            currencies: balances.clone(),
            total_value_usd: Some(value_usd),
            exchange_currencies: HashMap::from([("binance".to_string(), balances)]),
            ..OctobotPortfolio::default()
        }
    }

    fn metric_value(metrics: &str, series: &str) -> f64 {
        metrics
            .lines()
            .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("no {series} in {metrics}"))
    }

    #[tokio::test]
    async fn a_live_exit_below_the_venue_minimum_releases_its_lease_and_waits_for_the_minimum() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        // OctoBot (overlay patch 0050) refuses $2.50 of BTC against a $5
        // minimum notional with HTTP 422. Exactly one order request is made:
        // no fallback endpoint is tried after the refusal.
        mount_octobot_book_replying(
            &server,
            1,
            &["BTC"],
            (0.00005, 2.5),
            ResponseTemplate::new(422).set_body_json(json!({
                "error": "Order of 0.00005 BTC/USDT (cost 2.5) is below the minimal order size of binance",
                "reason": "below_exchange_minimum",
                "checked_by": "octobot",
                "exchange": "binance",
                "symbol": "BTC/USDT",
                "side": "sell",
                "order_quantity": 0.00005,
                "order_cost": 2.5,
                "min_amount": 0.00001,
                "min_cost": 5.0,
            })),
        )
        .await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        {
            let mut current = state.0.lock().await;
            current.current_portfolio = Some(btc_worth(2.5));
            let limits = overlay_limits(&current, &config);
            current.regime_overlay.sync_exit_records(
                &overlay_holdings(&btc_worth(2.5)),
                &config.quantitative.regime_overlay,
                &limits,
                now_ts(),
            );
        }
        assert!(actions_pending(&config, &state).await);

        let mut exit = overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Live);
        exit.amount_usd = 2.5;
        let outcome = execute(&client, &exit, &state, &config, None).await;
        let ExecutionOutcome::RejectedBelowVenueMinimum(rejection) = &outcome else {
            panic!("expected a venue-minimum rejection, got {outcome:?}");
        };
        assert_eq!(rejection.min_cost, Some(5.0));
        assert_eq!(rejection.min_amount, Some(0.00001));
        assert_eq!(rejection.checked_by.as_deref(), Some("octobot"));
        {
            let current = state.0.lock().await;
            // Nothing was created: the lease is released and nothing is booked.
            assert!(current.in_flight_order_intents.is_empty());
            assert_eq!(current.trade_count, 0);
            assert_eq!(current.regime_overlay.exit_orders_total, 0);
            assert_eq!(current.regime_overlay.venue_minimum_rejections_total, 1);
            let entry = &current.regime_overlay.assets["BTC"];
            assert_eq!(entry.exit.as_ref().unwrap().exited_usd, 0.0);
            let block = entry.venue_minimum.as_ref().unwrap();
            assert_eq!(block.kind, OverlayActionKind::Exit);
            assert_eq!(block.rejected_usd, 2.5);
            assert_eq!(block.min_cost_usd, Some(5.0));
            assert!(current.activity_log.iter().any(|entry| {
                entry.level == "warn"
                    && entry.message.starts_with(
                        "REGIME_OVERLAY_BELOW_VENUE_MINIMUM binance BTC/USDT exit $2.50",
                    )
            }));
            assert!(
                current
                    .activity_log
                    .iter()
                    .any(|entry| entry.message.contains("intent lease released"))
            );

            // No pending order: the dust is reported as held back instead.
            let status = status_json(&current, &config);
            assert_eq!(status["pending_orders"], 0);
            assert_eq!(status["pending_exit_usd"], 0.0);
            assert_eq!(status["venue_minimum_held_orders"], 1);
            assert!((status["venue_minimum_held_usd"].as_f64().unwrap() - 2.5).abs() < 1e-9);
            assert_eq!(status["venue_minimum_rejections_total"], 1);
            let metrics = prometheus_metrics(&current, &config);
            assert_eq!(
                metric_value(
                    &metrics,
                    "gail_trading_regime_overlay_venue_minimum_rejections_total"
                ),
                1.0
            );
            assert!(
                (metric_value(
                    &metrics,
                    "gail_trading_regime_overlay_venue_minimum_held_usd{kind=\"exit\"}"
                ) - 2.5)
                    .abs()
                    < 1e-9
            );
            assert_eq!(
                metric_value(
                    &metrics,
                    "gail_trading_regime_overlay_pending_usd{kind=\"exit\"}"
                ),
                0.0
            );
            // Held back by the venue minimum, not only by the retry delay.
            assert!(
                current
                    .regime_overlay
                    .plan_actions(
                        &current_holdings(&current),
                        &config.quantitative.regime_overlay,
                        &overlay_limits(&current, &config)
                    )
                    .is_empty()
            );
        }
        assert!(!actions_pending(&config, &state).await);

        // Planned again once the position reaches the minimum.
        let mut current = state.0.lock().await;
        current.current_portfolio = Some(btc_worth(6.0));
        let actions = current.regime_overlay.plan_actions(
            &current_holdings(&current),
            &config.quantitative.regime_overlay,
            &overlay_limits(&current, &config),
        );
        assert_eq!(actions.len(), 1);
        assert!((actions[0].amount_usd - 6.0).abs() < 1e-9);
        drop(current);
        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    /// Fixture price of ZEC/USDT.
    const ZEC_PRICE: f64 = 845.0;

    /// OctoBot on bitget holding 1000 USDT, ZEC priced at 845 with an
    /// activated ZEC/USDT market, and Bitget's public ZEC/USDT symbol rules
    /// served by the same loopback mock. Its order endpoint
    /// answers `order_reply` and must be called `expected_orders` times.
    async fn mount_bitget_zec(
        server: &MockServer,
        expected_orders: u64,
        order_reply: ResponseTemplate,
    ) {
        Mock::given(method("POST"))
            .and(path("/api/refresh_portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/portfolio"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "USDT": {"free":1000,"total":1000,"value_usd":1000,
                    "exchanges":{"bitget":{"free":1000,"total":1000,"value_usd":1000}}},
                "total_value_usd": 1000.0,
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/first_exchange_details"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"exchange_name":"bitget","exchange_id":"bitget-id"})),
            )
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/exchanges"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"name":"bitget","exchange_id":"bitget-id","enabled":true,"symbols":["ZEC/USDT"]}
            ])))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/market/ticker"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"last":ZEC_PRICE,"timestamp":now_ts()})),
            )
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trading"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"<a href="/symbol_market_status?exchange_id=bitget-id&amp;symbol=ZEC%2FUSDT">Bitget</a>"#,
            ))
            .mount(server)
            .await;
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
            .respond_with(order_reply)
            .expect(expected_orders)
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/public/symbols"))
            .and(query_param("symbol", "ZECUSDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                crate::trading::venue_order_rules::fixtures::bitget_zec_symbols_payload(),
            ))
            .mount(server)
            .await;
    }

    /// The bridge's OctoBot client with venue order rules read from the mock
    /// and the shipped floors (bitget 10 USDT).
    fn ruled_client(server: &MockServer) -> OctobotClient {
        use crate::trading::venue_order_rules::{
            VenueOrderRules, default_venue_min_order_cost_usd,
        };
        OctobotClient::new(&server.uri(), None, 10.0).with_venue_order_rules(VenueOrderRules::new(
            true,
            &HashMap::from([("bitget".to_string(), server.uri())]),
            &default_venue_min_order_cost_usd(),
            5.0,
        ))
    }

    /// A live overlay re-entry of `amount_usd` of ZEC/USDT on bitget, priced
    /// at 845 from a fresh snapshot.
    fn zec_reentry(amount_usd: f64) -> TradeDecision {
        let snapshot = MarketSnapshot {
            exchange: "bitget".into(),
            symbol: "ZEC/USDT".into(),
            price: ZEC_PRICE,
            fetched_at: now_ts(),
            ..MarketSnapshot::default()
        };
        let action = OverlayAction {
            asset: "ZEC".into(),
            exchange: "bitget".into(),
            symbol: "ZEC/USDT".into(),
            kind: OverlayActionKind::Reentry,
            amount_usd,
            price: ZEC_PRICE,
            remaining_usd: amount_usd,
            stage: 1,
            reason: "fixture".into(),
        };
        let intent = RegimeOverlayIntent {
            kind: OverlayActionKind::Reentry,
            mode: RegimeOverlayMode::Live.as_str().to_string(),
            rule: "close_above_sma(50, daily)".into(),
            asset: "ZEC".into(),
            stage: 1,
            remaining_usd: amount_usd,
            signal_as_of: None,
            close: None,
            sma: None,
            trailing_return: None,
        };
        overlay_decision(&action, &snapshot, intent)
    }

    /// A paper-qualified state with a viable backtest and ZEC `on`, so only
    /// the venue minimum decides a live re-entry.
    async fn zec_reentry_state(config: &TradingConfig) -> SharedTradingState {
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, config).await;
        state.0.lock().await.last_backtest = Some(BacktestSummary {
            assessment: ApproachAssessment::Viable,
            profitability_pct: Some(config.backtest_profitability_threshold + 1.0),
            total_trades: 20,
            ..BacktestSummary::incomplete("isolated fixture, never production evidence")
        });
        sold_and_on_again(&state, config, ("ZEC", "bitget", ZEC_PRICE), 20.0).await;
        state
    }

    /// POSTs other than the portfolio refresh every execution starts with.
    async fn mutating_requests(server: &MockServer) -> Vec<String> {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| {
                request.method.as_str() != "GET" && request.url.path() != "/api/refresh_portfolio"
            })
            .map(|request| format!("{} {}", request.method, request.url))
            .collect()
    }

    async fn requests_to(server: &MockServer, route: &str) -> usize {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path() == route)
            .count()
    }

    /// Regression: OctoBot rounds a small re-entry down, Bitget refuses it
    /// (45110), and OctoBot reports a minimum of 1 USDT, so larger re-entries
    /// would keep being sent. Gail holds it before calling OctoBot.
    #[tokio::test]
    async fn a_bitget_reentry_below_the_venue_minimum_is_held_without_calling_octobot() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        mount_bitget_zec(&server, 0, ResponseTemplate::new(500)).await;
        let client = ruled_client(&server);
        let state = zec_reentry_state(&config).await;

        let reentry = zec_reentry(2.21);
        let outcome = execute(&client, &reentry, &state, &config, None).await;
        let ExecutionOutcome::RejectedBelowVenueMinimum(rejection) = &outcome else {
            panic!("expected a venue-minimum hold, got {outcome:?}");
        };
        assert_eq!(rejection.checked_by.as_deref(), Some("gail"));
        assert_eq!(rejection.min_cost, Some(10.0));
        assert_eq!(rejection.min_amount, None);
        assert!((rejection.order_quantity.unwrap() - 0.002).abs() < 1e-12);
        assert!((rejection.order_cost.unwrap() - 1.69).abs() < 1e-9);
        // No order and no other mutating request reached OctoBot.
        assert_eq!(order_posts(&server).await, 0);
        assert_eq!(mutating_requests(&server).await, Vec::<String>::new());
        {
            let current = state.0.lock().await;
            assert!(current.in_flight_order_intents.is_empty(), "lease released");
            assert_eq!(current.trade_count, 0);
            assert_eq!(current.regime_overlay.reentry_orders_total, 0);
            assert_eq!(current.regime_overlay.venue_minimum_rejections_total, 1);
            let entry = &current.regime_overlay.assets["ZEC"];
            let block = entry.venue_minimum.as_ref().unwrap();
            assert_eq!(block.kind, OverlayActionKind::Reentry);
            assert_eq!(block.rejected_usd, 2.21);
            assert_eq!(block.min_cost_usd, Some(10.0));
            assert_eq!(block.checked_by.as_deref(), Some("gail"));
            // Held until it is at 10 USDT and 5 % larger than $2.21.
            assert!(entry.held_below_venue_minimum(OverlayActionKind::Reentry, 9.9, ZEC_PRICE));
            assert!(!entry.held_below_venue_minimum(OverlayActionKind::Reentry, 10.2, ZEC_PRICE));
            // Logged once, at info: an expected hold, not a warning.
            assert!(current.activity_log.iter().any(|entry| {
                entry.level == "info"
                    && entry.message.starts_with(
                        "REGIME_OVERLAY_BELOW_VENUE_MINIMUM bitget ZEC/USDT reentry $2.21",
                    )
            }));
            assert!(
                !current
                    .activity_log
                    .iter()
                    .any(|entry| entry.level == "warn" && entry.message.contains("venue minimum")),
                "no warning for Gail's own hold"
            );
        }

        // Sent again (it is not, while the overlay holds it), the hold is
        // not logged a second time.
        let again = execute(&client, &reentry, &state, &config, None).await;
        assert!(matches!(
            again,
            ExecutionOutcome::RejectedBelowVenueMinimum(_)
        ));
        let held_logs = state
            .0
            .lock()
            .await
            .activity_log
            .iter()
            .filter(|entry| {
                entry
                    .message
                    .contains("held below the venue minimum order size")
            })
            .count();
        assert_eq!(held_logs, 1);
        assert_eq!(order_posts(&server).await, 0);
        assert_eq!(
            requests_to(&server, "/api/v2/spot/public/symbols").await,
            1,
            "the rules are read once and cached"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn a_bitget_reentry_at_the_venue_minimum_is_sent() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        mount_bitget_zec(
            &server,
            1,
            ResponseTemplate::new(200).set_body_json(json!({
                "id":"fixture-order","symbol":"ZEC/USDT","side":"buy","price":ZEC_PRICE,"status":"submitted"
            })),
        )
        .await;
        let client = ruled_client(&server);
        let state = zec_reentry_state(&config).await;
        // $12 at 845 is 0.014 ZEC after rounding, $11.83: at the minimum.
        let outcome = execute(&client, &zec_reentry(12.0), &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Placed { .. }),
            "{outcome:?}"
        );
        let current = state.0.lock().await;
        assert_eq!(current.regime_overlay.reentry_orders_total, 1);
        assert_eq!(current.regime_overlay.venue_minimum_rejections_total, 0);
        drop(current);
        server.verify().await;
    }

    #[tokio::test]
    async fn an_octobot_refusal_keeps_the_larger_of_its_minimum_and_the_venue_rules() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        // The order clears Gail's check but the venue refuses it anyway, and
        // OctoBot reports Bitget's published 1 USDT minimum.
        mount_bitget_zec(
            &server,
            1,
            ResponseTemplate::new(422).set_body_json(json!({
                "error": "bitget refused the order: less than the minimum amount 1 USDT",
                "reason": "below_exchange_minimum",
                "checked_by": "exchange",
                "exchange": "bitget",
                "symbol": "ZEC/USDT",
                "side": "buy",
                "order_quantity": 0.014,
                "order_cost": 11.83,
                "min_cost": 1.0,
            })),
        )
        .await;
        let client = ruled_client(&server);
        let state = zec_reentry_state(&config).await;
        let outcome = execute(&client, &zec_reentry(12.0), &state, &config, None).await;
        let ExecutionOutcome::RejectedBelowVenueMinimum(rejection) = &outcome else {
            panic!("expected a venue-minimum rejection, got {outcome:?}");
        };
        assert_eq!(rejection.checked_by.as_deref(), Some("exchange"));
        assert_eq!(
            rejection.min_cost,
            Some(10.0),
            "the floor, not OctoBot's 1 USDT"
        );
        let current = state.0.lock().await;
        assert!(current.in_flight_order_intents.is_empty());
        let block = current.regime_overlay.assets["ZEC"]
            .venue_minimum
            .clone()
            .unwrap();
        assert_eq!(block.min_cost_usd, Some(10.0));
        assert_eq!(block.rejected_usd, 12.0);
        assert_eq!(block.checked_by.as_deref(), Some("exchange"));
        // The existing rule stays: 5 % larger than the refused order.
        assert!(!block.allows(12.55, 12.55 / ZEC_PRICE));
        assert!(block.allows(12.61, 12.61 / ZEC_PRICE));
        assert!(current.activity_log.iter().any(|entry| {
            entry.level == "warn"
                && entry.message.starts_with(
                    "REGIME_OVERLAY_BELOW_VENUE_MINIMUM bitget ZEC/USDT reentry $12.00",
                )
        }));
        drop(current);
        server.verify().await;
    }

    #[tokio::test]
    async fn a_live_exit_accepted_but_unconfirmed_is_booked_once_and_never_resent() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        // OctoBot (overlay patch 0052): the venue accepted the order but its
        // follow-up fetch failed, so the reply carries the venue's order id,
        // no fill price and status accepted_unconfirmed, with HTTP 202.
        mount_octobot_book_replying(
            &server,
            1,
            &["BTC"],
            (0.002, 100.0),
            ResponseTemplate::new(202).set_body_json(json!({
                "id": "1385293520781557760",
                "order_id": "1385293520781557760",
                "exchange_order_id": "1385293520781557760",
                "octobot_order_id": null,
                "symbol": "BTC/USDT",
                "side": "sell",
                "exchange": "binance",
                "type": "SELL MARKET",
                "amount": 0.0005,
                "price": null,
                "status": "accepted_unconfirmed",
                "confirmed": false,
                "detail": "binance accepted BTC/USDT order 1385293520781557760 but it could not be fetched: NetworkError 403 Forbidden",
            })),
        )
        .await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        qualify_paper(&state, &config).await;
        start_exits(&state, &config, &["BTC"]).await;

        let exit = overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Live);
        let outcome = execute(&client, &exit, &state, &config, None).await;
        assert!(
            matches!(
                &outcome,
                ExecutionOutcome::Placed { order_id, price, amount_usd }
                    if order_id == "1385293520781557760"
                        && *price == Some(50_000.0)
                        && *amount_usd == 25.0
            ),
            "{outcome:?}"
        );
        {
            let current = state.0.lock().await;
            assert!(current.in_flight_order_intents.is_empty());
            // Booked as an overlay exit, which the live-trial watchdog counts.
            assert_eq!(current.trade_count, 1);
            let trade = current.trade_history.back().unwrap();
            assert_eq!(trade.regime_overlay, Some(OverlayActionKind::Exit));
            assert_eq!(trade.order_id.as_deref(), Some("1385293520781557760"));
            assert_eq!(current.regime_overlay.exit_orders_total, 1);
            let record = current.regime_overlay.assets["BTC"].exit.as_ref().unwrap();
            assert_eq!(record.exited_usd, 25.0);
            assert_eq!(record.exit_orders, 1);
            assert!(current.activity_log.iter().any(|entry| {
                entry.message.starts_with("sell order placed")
                    && entry.context["status"] == "accepted_unconfirmed"
            }));
        }

        // The same exit again waits for the holdings. Without that it is a
        // duplicate of a filled intent: never resent.
        let outcome = execute(&client, &exit, &state, &config, None).await;
        assert_eq!(outcome, ExecutionOutcome::Held);
        state.0.lock().await.order_hold = Default::default();
        let outcome = execute(&client, &exit, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::NotExecuted),
            "{outcome:?}"
        );
        assert_eq!(order_posts(&server).await, 1);
        server.verify().await;
    }

    #[tokio::test]
    async fn buys_of_off_assets_are_blocked_in_execution_and_discovery() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        set_signal(&state, "BTC", RegimeSignal::Off).await;

        let buy = signal_order(TradeAction::StrongBuy);
        let outcome = execute_if_warranted(&client, &buy, &state, &config, None).await;
        assert_eq!(outcome, ExecutionOutcome::NotExecuted);
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "the gate runs before any OctoBot call"
        );
        assert!(state.0.lock().await.activity_log.iter().any(|entry| {
            entry.category == "regime_overlay" && entry.message.contains("buy of BTC blocked")
        }));

        // Discovery refuses the candidate from the stored signal.
        let candles = VenueCandleClient::disabled();
        let reason = buy_block_reason(&config, &state, &candles, &buy).await;
        assert!(reason.unwrap().contains("BTC is off"));
        // Sells are not affected, and an `on` or untracked asset is buyable.
        assert!(
            buy_block_reason(&config, &state, &candles, &signal_order(TradeAction::Sell))
                .await
                .is_none()
        );
        let eth = TradeDecision {
            symbol: "ETH/USDT".into(),
            ..buy.clone()
        };
        assert!(
            buy_block_reason(&config, &state, &candles, &eth)
                .await
                .is_none(),
            "unknown never blocks"
        );
        set_signal(&state, "BTC", RegimeSignal::On).await;
        assert!(
            buy_block_reason(&config, &state, &candles, &buy)
                .await
                .is_none()
        );

        // A disabled overlay blocks nothing and drops its own stale orders.
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        let mut disabled = config.clone();
        disabled.quantitative.regime_overlay.enabled = false;
        assert!(
            execution_block_reason(&disabled, &state, &buy, "buy")
                .await
                .is_none()
        );
        let exit = overlay_order(OverlayActionKind::Exit, RegimeOverlayMode::Paper);
        assert!(
            execution_block_reason(&disabled, &state, &exit, "sell")
                .await
                .is_some()
        );
        // An overlay exit planned while off is dropped once the asset is on.
        set_signal(&state, "BTC", RegimeSignal::On).await;
        let reason = execution_block_reason(&config, &state, &exit, "sell").await;
        assert!(reason.unwrap().contains("regime is now on"));
    }

    #[tokio::test]
    async fn operator_override_buy_of_an_off_asset_is_logged_not_blocked() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        let state = SharedTradingState::new(100, 100);
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        let operator_buy = TradeDecision {
            override_applied: true,
            ..signal_order(TradeAction::Buy)
        };
        assert!(
            execution_block_reason(&config, &state, &operator_buy, "buy")
                .await
                .is_none()
        );
        assert!(
            state
                .0
                .lock()
                .await
                .activity_log
                .iter()
                .any(|entry| entry.message.contains("Operator override buys BTC"))
        );
    }

    #[tokio::test]
    async fn pruning_plan_stages_exits_by_cap_at_the_fresh_price() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let mut config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        config.quantitative.regime_overlay.exit_order_max_usd = 30.0;
        mount_octobot(&server, 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let portfolio = btc_portfolio();
        state.0.lock().await.current_portfolio = Some(portfolio.clone());
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        assert!(actions_pending(&config, &state).await);
        assert_eq!(
            overlay_managed_assets(&config, &state).await,
            HashSet::from(["BTC".to_string()])
        );

        let decisions = plan_decisions(&config, &state, &client, &portfolio).await;
        assert_eq!(decisions.len(), 1);
        let decision = &decisions[0];
        assert_eq!(decision.action, TradeAction::Sell);
        assert_eq!(decision.symbol, "BTC/USDT");
        assert_eq!(decision.exchange, "binance");
        assert_eq!(decision.amount_usd, 30.0, "staged at exit_order_max_usd");
        assert_eq!(decision.reference_price, Some(50_000.0));
        let intent = decision.regime_overlay.as_ref().unwrap();
        assert_eq!(intent.kind, OverlayActionKind::Exit);
        assert_eq!(intent.stage, 1);
        assert!((intent.remaining_usd - 100.0).abs() < 1e-9);

        // Back on with a recorded sleeve of $100 and nothing held: re-entry
        // is staged by micro_trade_max_usd.
        {
            let mut current = state.0.lock().await;
            let limits = overlay_limits(&current, &config);
            current.regime_overlay.sync_exit_records(
                &overlay_holdings(&portfolio),
                &config.quantitative.regime_overlay,
                &limits,
                now_ts(),
            );
        }
        set_signal(&state, "BTC", RegimeSignal::On).await;
        let mut emptied = portfolio.clone();
        for balance in emptied.currencies.values_mut().chain(
            emptied
                .exchange_currencies
                .values_mut()
                .flat_map(|b| b.values_mut()),
        ) {
            balance.total = 0.00001;
            balance.free = 0.00001;
            balance.value_usd = Some(0.5);
        }
        // With no free USDT nothing can be bought back: re-entry targets are
        // sized pro rata to the cash.
        assert!(
            plan_decisions(&config, &state, &client, &emptied)
                .await
                .is_empty()
        );
        // The exit's proceeds back as free USDT fund the full sleeve.
        let usdt = CurrencyBalance {
            free: 100.0,
            locked: 0.0,
            total: 100.0,
            value_usd: Some(100.0),
        };
        emptied.currencies.insert("USDT".into(), usdt.clone());
        emptied
            .exchange_currencies
            .get_mut("binance")
            .unwrap()
            .insert("USDT".into(), usdt);
        let decisions = plan_decisions(&config, &state, &client, &emptied).await;
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].action, TradeAction::Buy);
        assert_eq!(decisions[0].amount_usd, config.micro_trade_max_usd);
        assert_eq!(
            decisions[0].regime_overlay.as_ref().unwrap().kind,
            OverlayActionKind::Reentry
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn an_unpriceable_overlay_order_waits_for_its_retry_delay() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Live);
        // The fixture venue lists BTC/USDT only, so ETH/USDT has no snapshot.
        mount_octobot(&server, 0).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let mut portfolio = btc_portfolio();
        let balance = portfolio.currencies.remove("BTC").unwrap();
        portfolio.currencies.insert("ETH".into(), balance.clone());
        portfolio.exchange_currencies =
            HashMap::from([("binance".into(), HashMap::from([("ETH".into(), balance)]))]);
        state.0.lock().await.current_portfolio = Some(portfolio.clone());
        set_signal(&state, "ETH", RegimeSignal::Off).await;
        assert!(actions_pending(&config, &state).await);

        assert!(
            plan_decisions(&config, &state, &client, &portfolio)
                .await
                .is_empty()
        );
        assert!(
            !actions_pending(&config, &state).await,
            "the unpriceable exit waits instead of re-planning every tick"
        );
        let current = state.0.lock().await;
        assert!(current.regime_overlay.retry_after("ETH").is_some());
        assert_eq!(
            current.paper_qualification.validated_intents, 0,
            "an unpriced order is never qualification evidence"
        );
        assert!(current.activity_log.iter().any(|entry| {
            entry.category == "regime_overlay"
                && entry.context["skipped"]
                    .to_string()
                    .contains("no fresh ETH/USDT market snapshot")
        }));
    }

    /// `rows` daily Bitget candles ending with today's (in-progress) bar.
    fn bitget_rows(closes: impl Fn(usize) -> f64, rows: usize) -> Value {
        let day_ms = DAY_SECONDS * 1_000.0;
        let today_open = ((now_ts() * 1_000.0) / day_ms).floor() * day_ms;
        let data = (0..rows)
            .map(|index| {
                let open = today_open - (rows - 1 - index) as f64 * day_ms;
                json!([
                    format!("{open:.0}"),
                    "1",
                    "1",
                    "1",
                    format!("{}", closes(index)),
                    "1",
                    "1",
                    "1"
                ])
            })
            .collect::<Vec<_>>();
        json!({"code": "00000", "msg": "success", "data": data})
    }

    async fn candle_server(sol_rising: bool) -> MockServer {
        let server = MockServer::start().await;
        let sol = if sol_rising {
            bitget_rows(|index| 100.0 + index as f64, 63)
        } else {
            bitget_rows(|index| 200.0 - index as f64, 63)
        };
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/market/candles"))
            .and(query_param("symbol", "SOLUSDT"))
            .and(query_param("granularity", "1day"))
            .respond_with(ResponseTemplate::new(200).set_body_json(sol))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/v2/spot/market/candles"))
            .and(query_param("symbol", "BTCUSDT"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(bitget_rows(|index| 1_000.0 + index as f64, 63)),
            )
            .mount(&server)
            .await;
        server
    }

    fn sol_portfolio() -> OctobotPortfolio {
        let balance = CurrencyBalance {
            free: 0.8,
            locked: 0.0,
            total: 0.8,
            value_usd: Some(57.0),
        };
        OctobotPortfolio {
            currencies: HashMap::from([
                ("SOL".to_string(), balance.clone()),
                (
                    "USDT".to_string(),
                    CurrencyBalance {
                        free: 26.7,
                        locked: 0.0,
                        total: 26.7,
                        value_usd: Some(26.7),
                    },
                ),
            ]),
            total_value_usd: Some(83.7),
            exchange_currencies: HashMap::from([(
                "bitget".to_string(),
                HashMap::from([("SOL".to_string(), balance)]),
            )]),
            ..OctobotPortfolio::default()
        }
    }

    #[tokio::test]
    async fn refresh_records_signals_switches_and_the_pre_exit_sleeve() {
        let storage = tempfile::tempdir().unwrap();
        let octobot = MockServer::start().await;
        let config = overlay_config(&octobot, &storage, RegimeOverlayMode::Live);
        let state = SharedTradingState::new(100, 100);
        state.0.lock().await.current_portfolio = Some(sol_portfolio());
        assert!(refresh_due(&config, &state).await, "never refreshed");

        let falling = candle_server(false).await;
        let candles = VenueCandleClient::new(
            true,
            &HashMap::from([("bitget".to_string(), falling.uri())]),
            5.0,
        );
        let summary = refresh(&config, &state, &candles).await;
        assert_eq!((summary.assets, summary.on, summary.off), (2, 1, 1));
        assert!(summary.fetch_errors.is_empty(), "{summary:?}");
        {
            let current = state.0.lock().await;
            let sol = &current.regime_overlay.assets["SOL"];
            assert_eq!(sol.signal(), RegimeSignal::Off);
            assert_eq!(sol.data_exchange.as_deref(), Some("bitget"));
            assert_eq!(sol.evaluation.completed_bars, 62);
            let record = sol.exit.as_ref().unwrap();
            assert_eq!(record.pre_exit_value_usd, 57.0);
            assert_eq!(record.exchange, "bitget");
            assert_eq!(current.regime_overlay.signal_for("BTC"), RegimeSignal::On);
            assert_eq!(current.regime_overlay.switches_total, 0);
            assert!(current.activity_log.iter().any(|entry| {
                entry
                    .message
                    .starts_with("REGIME_OBSERVED SOL unknown -> off")
            }));
            assert!(
                !current.regime_overlay.assets.contains_key("USDT"),
                "cash is never evaluated"
            );
        }
        assert!(!refresh_due(&config, &state).await, "just refreshed");

        // The trend turns up: a switch is logged and, with nothing sold yet,
        // there is nothing to restore, so the record is retired.
        let rising = candle_server(true).await;
        let candles = VenueCandleClient::new(
            true,
            &HashMap::from([("bitget".to_string(), rising.uri())]),
            5.0,
        );
        let summary = refresh(&config, &state, &candles).await;
        assert_eq!(summary.switches, vec!["SOL off -> on".to_string()]);
        let current = state.0.lock().await;
        assert_eq!(current.regime_overlay.switches_total, 1);
        assert!(
            current.regime_overlay.assets["SOL"]
                .last_switch_at
                .is_some()
        );
        assert!(current.regime_overlay.assets["SOL"].exit.is_none());
        assert!(
            current
                .activity_log
                .iter()
                .any(|entry| entry.message.starts_with("REGIME_SWITCH SOL off -> on"))
        );
    }

    #[tokio::test]
    async fn an_untracked_coin_is_checked_before_it_is_bought() {
        let storage = tempfile::tempdir().unwrap();
        let octobot = MockServer::start().await;
        let config = overlay_config(&octobot, &storage, RegimeOverlayMode::Paper);
        let falling = candle_server(false).await;
        let candles = VenueCandleClient::new(
            true,
            &HashMap::from([("bitget".to_string(), falling.uri())]),
            5.0,
        );
        let state = SharedTradingState::new(100, 100);
        let sol = TradeDecision {
            exchange: "bitget".into(),
            symbol: "SOL/USDT".into(),
            ..signal_order(TradeAction::Buy)
        };
        let reason = buy_block_reason(&config, &state, &candles, &sol).await;
        assert!(reason.unwrap().contains("SOL is off"));
        assert_eq!(
            state.0.lock().await.regime_overlay.signal_for("SOL"),
            RegimeSignal::Off,
            "the evaluation is recorded, so execution refuses it too"
        );
        let btc = TradeDecision {
            symbol: "BTC/USDT".into(),
            ..sol.clone()
        };
        assert!(
            buy_block_reason(&config, &state, &candles, &btc)
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_failed_download_is_unknown_and_takes_no_action() {
        let storage = tempfile::tempdir().unwrap();
        let octobot = MockServer::start().await;
        let config = overlay_config(&octobot, &storage, RegimeOverlayMode::Live);
        let state = SharedTradingState::new(100, 100);
        state.0.lock().await.current_portfolio = Some(sol_portfolio());
        let down = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&down)
            .await;
        let candles = VenueCandleClient::new(
            true,
            &HashMap::from([("bitget".to_string(), down.uri())]),
            5.0,
        );
        let summary = refresh(&config, &state, &candles).await;
        assert_eq!(summary.unknown, 2);
        let current = state.0.lock().await;
        assert_eq!(
            current.regime_overlay.signal_for("SOL"),
            RegimeSignal::Unknown
        );
        assert!(current.regime_overlay.last_refresh_error.is_some());
        let limits = overlay_limits(&current, &config);
        assert!(
            current
                .regime_overlay
                .plan_actions(
                    &current_holdings(&current),
                    &config.quantitative.regime_overlay,
                    &limits
                )
                .is_empty()
        );
    }

    #[tokio::test]
    async fn overlay_state_survives_a_restart() {
        let storage = tempfile::tempdir().unwrap();
        let data_path = storage.path().join("state.json");
        let state = SharedTradingState::new(100, 100);
        {
            let mut current = state.0.lock().await;
            current.regime_overlay.apply_evaluation(
                "SOL",
                Some("bitget".into()),
                evaluation(RegimeSignal::On),
                None,
                1.0,
            );
            current.regime_overlay.apply_evaluation(
                "SOL",
                None,
                evaluation(RegimeSignal::Off),
                None,
                2.0,
            );
            let config = RegimeOverlayConfig {
                enabled: true,
                ..RegimeOverlayConfig::default()
            };
            current.regime_overlay.sync_exit_records(
                &overlay_holdings(&sol_portfolio()),
                &config,
                &OverlayLimits {
                    min_order_usd: 1.0,
                    exit_order_max_usd: 60.0,
                    entry_order_max_usd: 25.0,
                    reentry_cash_usd: None,
                },
                3.0,
            );
            current.regime_overlay.record_execution(
                "SOL",
                OverlayActionKind::Exit,
                25.0,
                71.25,
                true,
                4.0,
            );
            current.regime_overlay.last_refresh_at = Some(5.0);
        }
        state.persist_checked(&data_path).await.unwrap();
        let expected = state.0.lock().await.regime_overlay.clone();
        assert!(expected.assets["SOL"].exit.is_some());

        let restarted = SharedTradingState::new(100, 100);
        restarted.restore(&data_path).await;
        assert_eq!(restarted.0.lock().await.regime_overlay, expected);
    }

    #[test]
    fn status_and_metrics_report_state_prices_and_pending_orders() {
        let mut state = TradingState::new(100, 100);
        state.current_portfolio = Some(sol_portfolio());
        let mut config = TradingConfig::default();
        config.quantitative.regime_overlay.enabled = true;
        config.normalize();
        state.regime_overlay.apply_evaluation(
            "SOL",
            Some("bitget".into()),
            evaluation(RegimeSignal::On),
            None,
            1.0,
        );
        state.regime_overlay.apply_evaluation(
            "SOL",
            None,
            evaluation(RegimeSignal::Off),
            None,
            2.0,
        );
        state
            .regime_overlay
            .apply_evaluation("BTC", None, evaluation(RegimeSignal::On), None, 2.0);
        let limits = overlay_limits(&state, &config);
        state.regime_overlay.sync_exit_records(
            &current_holdings(&state),
            &config.quantitative.regime_overlay,
            &limits,
            3.0,
        );

        let status = status_json(&state, &config);
        assert_eq!(status["enabled"], true);
        assert_eq!(status["mode"], "paper");
        assert_eq!(status["rule"], "close_above_sma");
        assert_eq!(status["lookback_days"], 50);
        assert_eq!(status["live_exits_exempt_from_backtest_gate"], false);
        assert_eq!(status["switches_total"], 1);
        assert_eq!(status["pending_orders"], 1);
        assert_eq!(status["pending_exit_usd"], 57.0);
        let sol = status["assets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|asset| asset["asset"] == "SOL")
            .unwrap();
        assert_eq!(sol["state"], "off");
        assert_eq!(sol["held"], true);
        assert_eq!(sol["price"], 50_000.0);
        assert_eq!(sol["sma"], 55_000.0);
        assert_eq!(sol["last_switch_at"], 2.0);
        assert_eq!(sol["pending"]["kind"], "exit");
        assert_eq!(sol["pending"]["next_order_usd"], 57.0);
        assert_eq!(sol["exit_record"]["pre_exit_value_usd"], 57.0);

        let metrics = prometheus_metrics(&state, &config);
        assert!(metrics.contains("gail_trading_regime_overlay_enabled{mode=\"paper\"} 1\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_asset_state{asset=\"SOL\"} 0\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_asset_state{asset=\"BTC\"} 1\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_pending_usd{kind=\"exit\"} 57\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_switches_total 1\n"));

        // Disabled with no history: one line, no per-asset series.
        let quiet = prometheus_metrics(&TradingState::new(10, 10), &TradingConfig::default());
        assert!(quiet.contains("gail_trading_regime_overlay_enabled{mode=\"paper\"} 0\n"));
        assert!(!quiet.contains("asset_state"));
    }

    #[test]
    fn holdings_skip_cash_and_pick_the_largest_venue() {
        let mut portfolio = sol_portfolio();
        portfolio.currencies.insert(
            "A".into(),
            CurrencyBalance {
                free: 1.0,
                locked: 0.0,
                total: 1.0,
                value_usd: None,
            },
        );
        portfolio.exchange_currencies.insert(
            "binance".into(),
            HashMap::from([(
                "SOL".to_string(),
                CurrencyBalance {
                    free: 0.1,
                    locked: 0.0,
                    total: 0.1,
                    value_usd: None,
                },
            )]),
        );
        let holdings = overlay_holdings(&portfolio);
        assert_eq!(holdings.len(), 2);
        // Held without a value: it can hold up a repurchase, never cause a sale.
        assert_eq!(
            (holdings[0].asset.as_str(), holdings[0].quantity),
            ("A", 1.0)
        );
        assert_eq!(holdings[0].price, 0.0);
        assert_eq!(holdings[1].asset, "SOL");
        assert_eq!(holdings[1].exchange, "bitget");
        assert!((holdings[1].value_usd() - 57.0).abs() < 1e-9);
    }

    /// The overlay fixture with `excluded` in `excluded_assets`.
    fn excluding_config(
        server: &MockServer,
        storage: &tempfile::TempDir,
        mode: RegimeOverlayMode,
        excluded: &[&str],
    ) -> TradingConfig {
        let mut config = overlay_config(server, storage, mode);
        config.quantitative.regime_overlay.excluded_assets =
            excluded.iter().map(|asset| asset.to_string()).collect();
        config.normalize();
        assert!(config.quantitative.regime_overlay.config_errors.is_empty());
        config
    }

    fn status_asset<'a>(status: &'a Value, asset: &str) -> &'a Value {
        status["assets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["asset"] == asset)
            .unwrap()
    }

    async fn set_runtime_exclusions(state: &SharedTradingState, excluded: Option<&[&str]>) {
        let mut overrides = crate::trading::config::TradingConfigOverride {
            regime_overlay_excluded_assets: excluded
                .map(|assets| assets.iter().map(|asset| asset.to_string()).collect()),
            ..Default::default()
        };
        overrides.validate().unwrap();
        state.0.lock().await.config_overrides = Some(overrides);
    }

    #[tokio::test]
    async fn an_excluded_holding_is_left_alone_and_reported_as_excluded() {
        // A coin bought by hand while its signal is off.
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = excluding_config(&server, &storage, RegimeOverlayMode::Live, &["zec"]);
        assert_eq!(
            config.quantitative.regime_overlay.excluded_assets,
            vec!["ZEC".to_string()]
        );
        assert!(config.quantitative.regime_overlay.is_live());
        mount_octobot_book(&server, 0, &["BTC", "ZEC"]).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        let portfolio = book_portfolio(&["BTC", "ZEC"]);
        state.0.lock().await.current_portfolio = Some(portfolio.clone());
        set_signal(&state, "ZEC", RegimeSignal::Off).await;

        // ZEC alone is off: nothing for the overlay to do.
        set_signal(&state, "BTC", RegimeSignal::On).await;
        assert!(!actions_pending(&config, &state).await);
        assert!(
            plan_decisions(&config, &state, &client, &portfolio)
                .await
                .is_empty()
        );

        set_signal(&state, "BTC", RegimeSignal::Off).await;
        assert!(actions_pending(&config, &state).await);
        assert_eq!(
            overlay_managed_assets(&config, &state).await,
            HashSet::from(["BTC".to_string()]),
            "signal pruning treats ZEC as it would with the overlay off"
        );
        assert_eq!(
            overlay_off_assets(&config, &state).await,
            HashSet::from(["BTC".to_string(), "ZEC".to_string()]),
            "discovery still leaves out every off asset"
        );
        let decisions = plan_decisions(&config, &state, &client, &portfolio).await;
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].symbol, "BTC/USDT");
        {
            let current = state.0.lock().await;
            assert!(current.regime_overlay.assets["ZEC"].exit.is_none());
            assert!(current.regime_overlay.assets["BTC"].exit.is_some());
        }

        let current = state.0.lock().await;
        let status = status_json(&current, &config);
        assert_eq!(status["excluded_assets"], json!(["ZEC"]));
        assert_eq!(status["excluded_assets_source"], "config");
        assert_eq!(status["excluded_holdings_usd"], 100.0);
        assert_eq!(status["pending_orders"], 1);
        assert_eq!(status["pending_exit_usd"], 100.0, "BTC only");
        let zec = status_asset(&status, "ZEC");
        assert_eq!(zec["state"], "excluded");
        assert_eq!(zec["signal"], "off");
        assert_eq!(zec["excluded"], true);
        assert!(
            zec["excluded_reason"]
                .as_str()
                .unwrap()
                .contains("trading.quantitative.regime_overlay.excluded_assets")
        );
        assert_eq!(zec["held"], true);
        assert_eq!(zec["holding_usd"], 100.0);
        assert_eq!(zec["sma"], 55_000.0, "the signal is still shown");
        assert!(zec["pending"].is_null());
        assert!(zec["exit_record"].is_null());
        let btc = status_asset(&status, "BTC");
        assert_eq!(btc["state"], "off");
        assert_eq!(btc["excluded"], false);
        assert!(btc["excluded_reason"].is_null());
        assert_eq!(btc["pending"]["kind"], "exit");

        let metrics = prometheus_metrics(&current, &config);
        assert!(metrics.contains("gail_trading_regime_overlay_excluded_assets 1\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_pending_usd{kind=\"exit\"} 100\n"));
        assert!(metrics.contains("gail_trading_regime_overlay_asset_state{asset=\"ZEC\"} 0\n"));
        drop(current);
        assert_eq!(order_posts(&server).await, 0);
        server.verify().await;
    }

    #[tokio::test]
    async fn a_queued_overlay_order_for_an_excluded_asset_is_dropped_and_never_counts() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = overlay_config(&server, &storage, RegimeOverlayMode::Paper);
        mount_octobot_book(&server, 0, &["ZEC"]).await;
        let client = OctobotClient::new(&server.uri(), None, 10.0);
        let state = SharedTradingState::new(100, 100);
        state.0.lock().await.current_portfolio = Some(book_portfolio(&["ZEC"]));
        start_exits(&state, &config, &["ZEC"]).await;

        // Managed: the first staged paper exit counts as an intent.
        let first =
            staged_overlay_order("ZEC", OverlayActionKind::Exit, RegimeOverlayMode::Paper, 1);
        let outcome = execute(&client, &first, &state, &config, None).await;
        assert!(
            matches!(outcome, ExecutionOutcome::Paper { .. }),
            "{outcome:?}"
        );
        let (intents, paper_total) = {
            let current = state.0.lock().await;
            (
                current.paper_qualification.validated_intents,
                current.regime_overlay.paper_intents_total,
            )
        };
        assert_eq!((intents, paper_total), (1, 1));

        // The owner excludes ZEC (lower case) at runtime while stage 2 is
        // queued: it is dropped at execution and is no evidence.
        set_runtime_exclusions(&state, Some(&["zec"])).await;
        for (kind, stage) in [
            (OverlayActionKind::Exit, 2),
            (OverlayActionKind::Reentry, 1),
        ] {
            let queued = staged_overlay_order("ZEC", kind, RegimeOverlayMode::Paper, stage);
            let outcome = execute(&client, &queued, &state, &config, None).await;
            assert_eq!(outcome, ExecutionOutcome::NotExecuted, "{kind:?}");
        }
        {
            let current = state.0.lock().await;
            assert_eq!(current.paper_qualification.validated_intents, intents);
            assert_eq!(current.regime_overlay.paper_intents_total, paper_total);
            assert_eq!(current.regime_overlay.exit_orders_total, 1);
            assert_eq!(current.regime_overlay.reentry_orders_total, 0);
            assert!(current.activity_log.iter().any(|entry| {
                entry.category == "regime_overlay"
                    && entry
                        .message
                        .contains("overlay exit of ZEC dropped: ZEC is excluded")
            }));
            assert!(current.activity_log.iter().any(|entry| {
                entry
                    .message
                    .contains("overlay reentry of ZEC dropped: ZEC is excluded")
            }));
        }
        // The next review plans nothing for ZEC and drops its exit record.
        assert!(!actions_pending(&config, &state).await);
        assert!(
            plan_decisions(&config, &state, &client, &book_portfolio(&["ZEC"]))
                .await
                .is_empty()
        );
        let current = state.0.lock().await;
        assert!(current.regime_overlay.assets["ZEC"].exit.is_none());
        assert!(current.activity_log.iter().any(|entry| {
            entry
                .message
                .contains("ZEC: excluded from the overlay; dropped its exit record")
        }));
        drop(current);

        // The exclusion changes no other gate: a signal sell of ZEC is not the
        // overlay's to stop, and Gail's own buy of an off ZEC stays blocked.
        let sell = TradeDecision {
            symbol: "ZEC/USDT".into(),
            ..signal_order(TradeAction::Sell)
        };
        assert!(
            execution_block_reason(&config, &state, &sell, "sell")
                .await
                .is_none()
        );
        let buy = TradeDecision {
            symbol: "ZEC/USDT".into(),
            ..signal_order(TradeAction::Buy)
        };
        let reason = execution_block_reason(&config, &state, &buy, "buy").await;
        assert!(reason.unwrap().contains("buy of ZEC blocked"));
        assert_eq!(order_posts(&server).await, 0, "paper mode never orders");
        server.verify().await;
    }

    #[tokio::test]
    async fn the_runtime_override_replaces_the_configured_exclusions() {
        let server = MockServer::start().await;
        let storage = tempfile::tempdir().unwrap();
        let config = excluding_config(&server, &storage, RegimeOverlayMode::Paper, &["ZEC"]);
        let state = SharedTradingState::new(100, 100);
        state.0.lock().await.current_portfolio = Some(book_portfolio(&["BTC", "ZEC"]));
        set_signal(&state, "BTC", RegimeSignal::Off).await;
        set_signal(&state, "ZEC", RegimeSignal::Off).await;
        let managed = |assets: &[&str]| {
            assets
                .iter()
                .map(|asset| asset.to_string())
                .collect::<HashSet<_>>()
        };
        let read_status = || async { status_json(&*state.0.lock().await, &config) };

        // Configured list; an override without the field keeps it.
        for overrides in [None, Some(None)] {
            if let Some(excluded) = overrides {
                set_runtime_exclusions(&state, excluded).await;
            }
            assert_eq!(
                overlay_managed_assets(&config, &state).await,
                managed(&["BTC"])
            );
            let status = read_status().await;
            assert_eq!(status["excluded_assets_source"], "config");
            assert_eq!(status_asset(&status, "ZEC")["state"], "excluded");
        }

        // `[]` excludes nothing, whatever the configuration lists.
        set_runtime_exclusions(&state, Some(&[])).await;
        assert_eq!(
            overlay_managed_assets(&config, &state).await,
            managed(&["BTC", "ZEC"])
        );
        let status = read_status().await;
        assert_eq!(status["excluded_assets"], json!([]));
        assert_eq!(status["excluded_assets_source"], "runtime_override");
        assert_eq!(status_asset(&status, "ZEC")["state"], "off");
        assert_eq!(status["pending_orders"], 2);

        // A different list replaces it.
        set_runtime_exclusions(&state, Some(&["btc"])).await;
        assert_eq!(
            overlay_managed_assets(&config, &state).await,
            managed(&["ZEC"])
        );
        let status = read_status().await;
        assert_eq!(status["excluded_assets"], json!(["BTC"]));
        let btc = status_asset(&status, "BTC");
        assert_eq!(btc["state"], "excluded");
        assert!(
            btc["excluded_reason"]
                .as_str()
                .unwrap()
                .contains("runtime override regime_overlay_excluded_assets")
        );
        assert_eq!(status_asset(&status, "ZEC")["pending"]["kind"], "exit");

        // A hand-edited state file is normalised: invalid entries are ignored.
        state
            .0
            .lock()
            .await
            .config_overrides
            .as_mut()
            .unwrap()
            .regime_overlay_excluded_assets = Some(vec!["zec".into(), "BTC/USDT".into()]);
        assert_eq!(
            overlay_managed_assets(&config, &state).await,
            managed(&["BTC"])
        );
        assert_eq!(read_status().await["excluded_assets"], json!(["ZEC"]));
    }

    #[test]
    fn repository_config_documents_the_overlay_with_safe_defaults() {
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/gail.yaml"))
            .expect("gail.yaml");
        let document: serde_yaml::Value = serde_yaml::from_str(&raw).unwrap();
        let section = document["trading"]["quantitative"]["regime_overlay"].clone();
        assert!(section.is_mapping(), "gail.yaml must show the section");
        let mut parsed: RegimeOverlayConfig = serde_yaml::from_value(section).unwrap();
        parsed.normalise();
        let defaults = RegimeOverlayConfig::default();
        assert!(!parsed.enabled, "the shipped config keeps the overlay off");
        assert_eq!(parsed.mode, defaults.mode);
        assert_eq!(parsed.rule, defaults.rule);
        assert_eq!(parsed.lookback_days, defaults.lookback_days);
        assert_eq!(parsed.cadence, defaults.cadence);
        assert_eq!(parsed.exit_order_max_usd, defaults.exit_order_max_usd);
        assert_eq!(parsed.reentry, defaults.reentry);
        assert_eq!(parsed.data_refresh_seconds, defaults.data_refresh_seconds);
        assert_eq!(parsed.paper_intents_qualify, defaults.paper_intents_qualify);
        assert!(
            raw.contains("paper_intents_qualify:"),
            "gail.yaml documents the qualification switch"
        );
        assert!(
            parsed.excluded_assets.is_empty() && raw.contains("excluded_assets:"),
            "gail.yaml documents the exclusion list, empty"
        );
        assert!(parsed.config_errors.is_empty());

        // A full live configuration parses through the trading config.
        let mut trading: TradingConfig = serde_yaml::from_str(
            "quantitative:\n  regime_overlay:\n    enabled: true\n    mode: live\n    rule: tsmom\n    lookback_days: 30\n    exit_order_max_usd: 40\n",
        )
        .unwrap();
        trading.normalize();
        let overlay = &trading.quantitative.regime_overlay;
        assert!(overlay.enabled && overlay.is_live());
        assert_eq!(overlay.required_bars(), 31);
        assert!(overlay.exits_exempt_from_backtest_gate());
        assert_eq!(overlay.exit_order_max_usd, 40.0);
        assert!(
            trading.quantitative.llm_risk_overlay.enabled,
            "siblings keep defaults"
        );
    }
}
