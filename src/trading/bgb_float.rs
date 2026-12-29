//! BGB fee float: keep a few USD of BGB on Bitget so the venue can take spot
//! fees in BGB at 20 % off, and score trades with the effective fee.
//!
//! Switching the deduction on is an account setting. Bitget exposes it only
//! on the Unified Trading Account API (`POST /api/v3/account/switch-deduct`,
//! which needs the "UTA management" key permission that OctoBot's trading key
//! does not carry), so the owner switches it on once in the Bitget app or
//! website and then declares it with `venue_deduction_enabled: true`. Gail
//! never needs a new secret for this.
//!
//! The float is a cost of trading, not a position: the overlay leaves it
//! alone, no other strategy may buy or sell it, and its spend is reported so
//! USDT ROI accounting can charge it. It only exists while it pays: it is off
//! by default and every top-up is a single micro-sized market buy, at most
//! one per `min_top_up_interval_seconds` and `max_daily_spend_usd` a day.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{sync::watch, task::JoinHandle};
use tracing::{debug, info, warn};

use super::config::TradingConfig;
use super::now_ts;
use super::octobot::{OctobotClient, OctobotPortfolio, OrderPlacementError};
use super::state::{ExecutedTrade, SharedTradingState, TradeAction, TradeRecordSource};
use super::venue_order_rules::VenueOrderRules;

/// `strategy` tag on the float's own fills.
pub const STRATEGY_TAG: &str = "bgb_fee_float";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BgbFloatMode {
    /// Report the top-ups it would make; place nothing.
    #[default]
    Paper,
    /// Place the top-ups.
    Live,
}

/// `trading.bgb_fee_float`. Off by default.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BgbFeeFloatConfig {
    pub enabled: bool,
    pub mode: BgbFloatMode,
    pub exchange: String,
    pub asset: String,
    /// Top up when the float is worth less than this.
    pub min_usd: f64,
    /// Top up to about this value.
    pub target_usd: f64,
    /// Largest single top-up (also capped by the micro-trade maximum).
    pub max_top_up_usd: f64,
    pub max_daily_spend_usd: f64,
    pub min_top_up_interval_seconds: u64,
    pub check_interval_seconds: u64,
    /// The owner has switched "pay fees with BGB" on for the account. Until
    /// then the float earns nothing and the fee model stays nominal.
    pub venue_deduction_enabled: bool,
    /// Fee reduction when paid in BGB (Bitget: 20 %).
    pub discount_fraction: f64,
}

impl Default for BgbFeeFloatConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: BgbFloatMode::Paper,
            exchange: "bitget".to_string(),
            asset: "BGB".to_string(),
            min_usd: 3.0,
            target_usd: 5.0,
            max_top_up_usd: 5.0,
            max_daily_spend_usd: 10.0,
            min_top_up_interval_seconds: 3_600,
            check_interval_seconds: 600,
            venue_deduction_enabled: false,
            discount_fraction: 0.20,
        }
    }
}

impl BgbFeeFloatConfig {
    pub fn normalise(&mut self) {
        self.exchange = self.exchange.trim().to_ascii_lowercase();
        let asset = self.asset.trim().to_ascii_uppercase();
        self.asset = if !asset.is_empty() && asset.chars().all(|ch| ch.is_ascii_alphanumeric()) {
            asset
        } else {
            "BGB".to_string()
        };
        let finite = |value: f64, fallback: f64| if value.is_finite() { value } else { fallback };
        self.min_usd = finite(self.min_usd, 3.0).clamp(1.0, 50.0);
        self.target_usd = finite(self.target_usd, 5.0).clamp(self.min_usd, 100.0);
        self.max_top_up_usd = finite(self.max_top_up_usd, 5.0).clamp(1.0, 25.0);
        self.max_daily_spend_usd = finite(self.max_daily_spend_usd, 10.0).clamp(1.0, 100.0);
        self.min_top_up_interval_seconds = self.min_top_up_interval_seconds.clamp(600, 86_400);
        self.check_interval_seconds = self.check_interval_seconds.clamp(60, 3_600);
        self.discount_fraction = finite(self.discount_fraction, 0.2).clamp(0.0, 0.5);
    }

    pub fn pair(&self) -> String {
        format!("{}/USDT", self.asset)
    }
}

/// The float is enabled, the account deduction is declared on, and the last
/// check found at least `min_usd` of BGB. Process-wide, read by the cost
/// model on every decision.
static FLOAT_HEALTHY: AtomicBool = AtomicBool::new(false);

pub fn set_float_healthy(healthy: bool) {
    FLOAT_HEALTHY.store(healthy, Ordering::Relaxed);
}

/// Whether fees are currently being paid in BGB at the discount.
pub fn deduction_active(config: &TradingConfig) -> bool {
    config.bgb_fee_float.enabled
        && config.bgb_fee_float.venue_deduction_enabled
        && FLOAT_HEALTHY.load(Ordering::Relaxed)
}

/// Fee per side the cost model uses: `estimated_fee_bps`, discounted while
/// the BGB deduction is active.
pub fn effective_fee_bps(config: &TradingConfig) -> f64 {
    let fee = config.estimated_fee_bps;
    if deduction_active(config) {
        fee * (1.0 - config.bgb_fee_float.discount_fraction)
    } else {
        fee
    }
}

/// The asset the float protects, while it is enabled.
pub fn protected_asset(config: &TradingConfig) -> Option<&str> {
    config
        .bgb_fee_float
        .enabled
        .then_some(config.bgb_fee_float.asset.as_str())
}

/// No order other than the float's own top-ups may buy or sell the float.
pub fn execution_block_reason(config: &TradingConfig, symbol: &str) -> Option<String> {
    let asset = protected_asset(config)?;
    let base = symbol.split(['/', ':']).next().unwrap_or_default().trim();
    base.eq_ignore_ascii_case(asset).then(|| {
        format!(
            "{symbol} is the BGB fee float (trading.bgb_fee_float): only its own top-ups trade it"
        )
    })
}

/// USD value of the float on its exchange (exchange-scoped balances first).
pub fn float_value_usd(portfolio: &OctobotPortfolio, config: &BgbFeeFloatConfig) -> Option<f64> {
    let find = |balances: &std::collections::HashMap<String, super::octobot::CurrencyBalance>| {
        balances
            .iter()
            .find(|(asset, _)| asset.eq_ignore_ascii_case(&config.asset))
            .and_then(|(_, balance)| balance.value_usd)
    };
    portfolio
        .exchange_currencies
        .iter()
        .find(|(exchange, _)| exchange.eq_ignore_ascii_case(&config.exchange))
        .and_then(|(_, balances)| find(balances))
        .or_else(|| find(&portfolio.currencies))
        .filter(|value| value.is_finite() && *value >= 0.0)
}

/// Persisted float accounting.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BgbFloatState {
    pub last_check_at: f64,
    pub last_value_usd: Option<f64>,
    pub last_top_up_at: f64,
    pub top_ups: u64,
    /// USDT spent on BGB by live top-ups (the cost charged to ROI).
    pub spent_usd: f64,
    /// Top-ups paper mode would have placed.
    pub paper_top_ups: u64,
    pub paper_spent_usd: f64,
    pub spend_day: i64,
    pub spent_today_usd: f64,
    pub last_error: Option<String>,
}

/// The top-up to place now, if any.
pub fn plan_top_up(
    value_usd: Option<f64>,
    state: &BgbFloatState,
    config: &BgbFeeFloatConfig,
    micro_min_usd: f64,
    micro_max_usd: f64,
    now: f64,
) -> Option<f64> {
    let value = value_usd?;
    if value >= config.min_usd {
        return None;
    }
    if now - state.last_top_up_at < config.min_top_up_interval_seconds as f64 {
        return None;
    }
    let today = (now / 86_400.0).floor() as i64;
    let spent_today = if state.spend_day == today {
        state.spent_today_usd
    } else {
        0.0
    };
    let floor = micro_min_usd.max(1.0);
    let amount = (config.target_usd - value)
        .max(floor)
        .min(config.max_top_up_usd)
        .min(micro_max_usd)
        .min(config.max_daily_spend_usd - spent_today);
    (amount >= floor).then(|| (amount * 100.0).round() / 100.0)
}

fn record_spend(state: &mut BgbFloatState, amount: f64, now: f64, live: bool) {
    let today = (now / 86_400.0).floor() as i64;
    if state.spend_day != today {
        state.spend_day = today;
        state.spent_today_usd = 0.0;
    }
    state.spent_today_usd += amount;
    state.last_top_up_at = now;
    if live {
        state.top_ups += 1;
        state.spent_usd += amount;
    } else {
        state.paper_top_ups += 1;
        state.paper_spent_usd += amount;
    }
}

/// `/v1/trading/status` section.
pub fn status_json(state: &BgbFloatState, config: &TradingConfig) -> Value {
    let float = &config.bgb_fee_float;
    let value = state.last_value_usd;
    json!({
        "enabled": float.enabled,
        "mode": match float.mode { BgbFloatMode::Paper => "paper", BgbFloatMode::Live => "live" },
        "asset": float.asset,
        "exchange": float.exchange,
        "venue_deduction_declared": float.venue_deduction_enabled,
        "deduction_active": deduction_active(config),
        "nominal_fee_bps": config.estimated_fee_bps,
        "effective_fee_bps": effective_fee_bps(config),
        "float_value_usd": value,
        "min_usd": float.min_usd,
        "target_usd": float.target_usd,
        "top_ups": state.top_ups,
        "spent_usd": state.spent_usd,
        // What the float has cost so far: USDT spent minus what it is worth
        // now (fees taken in BGB plus BGB price moves).
        "net_cost_usd": value.map(|value| state.spent_usd - value),
        "paper_top_ups": state.paper_top_ups,
        "paper_spent_usd": state.paper_spent_usd,
        "last_check_at": state.last_check_at,
        "last_top_up_at": state.last_top_up_at,
        "last_error": state.last_error,
        "how_to_enable_deduction": "switch on 'pay fees with BGB' for the Bitget account in the app or website, then set venue_deduction_enabled: true",
    })
}

/// Periodic float check. Off (no task) unless the float is enabled.
pub(super) fn spawn_loop(
    config: Arc<TradingConfig>,
    state: SharedTradingState,
    mut shutdown: watch::Receiver<()>,
) -> Option<JoinHandle<()>> {
    if !config.bgb_fee_float.enabled {
        set_float_healthy(false);
        return None;
    }
    // Top-ups are checked against the venue's minimum order size before
    // they are sent; one below it is not placed.
    let octobot = OctobotClient::new(
        &config.octobot_base_url,
        config.octobot_password.as_deref(),
        config.octobot_timeout_seconds,
    )
    .with_venue_order_rules(VenueOrderRules::from_config(&config));
    Some(tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(
            config.bgb_fee_float.check_interval_seconds,
        ));
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                _ = tick.tick() => {},
            }
            check_once(&config, &state, &octobot).await;
        }
    }))
}

async fn check_once(config: &TradingConfig, state: &SharedTradingState, octobot: &OctobotClient) {
    let float = &config.bgb_fee_float;
    let now = now_ts();
    // Read the portfolio fresh each check: the bridge's cached snapshot is
    // only refreshed around executions. A missing balance on a portfolio
    // that was read means an empty float; a failed read means "unknown",
    // and an unknown value never places an order.
    let portfolio = octobot.get_portfolio().await;
    let (paused, float_state) = {
        let current = state.0.lock().await;
        (current.paused, current.bgb_float.clone())
    };
    let value = match &portfolio {
        Ok(portfolio) => Some(float_value_usd(portfolio, float).unwrap_or(0.0)),
        Err(_) => None,
    };
    set_float_healthy(value.is_some_and(|value| value >= float.min_usd));
    let plan = if paused {
        None
    } else {
        plan_top_up(
            value,
            &float_state,
            float,
            config.micro_trade_min_usd,
            config.micro_trade_max_usd,
            now,
        )
    };
    let mut outcome: Result<Option<(f64, Option<String>, Option<f64>)>, String> = Ok(None);
    // Gail's venue order rules held the top-up below the venue minimum: no
    // order exists, and the rules already logged it once.
    let mut held_below_venue_minimum = false;
    if let Some(amount) = plan {
        if float.mode == BgbFloatMode::Live {
            outcome = match octobot
                .place_order(&float.exchange, &float.pair(), "buy", amount)
                .await
            {
                Ok(result) => Ok(Some((amount, Some(result.order_id), result.price))),
                Err(OrderPlacementError::BelowVenueMinimum(rejection))
                    if rejection.checked_by.as_deref() == Some("gail") =>
                {
                    held_below_venue_minimum = true;
                    Err(rejection.message)
                }
                Err(error) => Err(error.to_string()),
            };
        } else {
            outcome = Ok(Some((amount, None, None)));
        }
    }
    let mut current = state.0.lock().await;
    let float_state = &mut current.bgb_float;
    float_state.last_check_at = now;
    float_state.last_value_usd = value;
    if let Err(error) = &portfolio {
        float_state.last_error = Some(format!("portfolio read failed: {error}"));
    }
    match &outcome {
        Ok(Some((amount, order_id, _))) => {
            let live = order_id.is_some();
            record_spend(float_state, *amount, now, live);
            float_state.last_error = None;
            info!(amount, live, "trading: BGB fee float top-up");
        }
        Ok(None) => {}
        Err(error) => {
            // Never retry before the interval: an uncertain order may exist.
            float_state.last_top_up_at = now;
            float_state.last_error = Some(error.clone());
            if held_below_venue_minimum {
                debug!(%error, "trading: BGB fee float top-up held below the venue minimum");
            } else {
                warn!(%error, "trading: BGB fee float top-up failed");
            }
        }
    }
    if let Ok(Some((amount, Some(order_id), price))) = outcome {
        current.record_trade(ExecutedTrade {
            ts: now,
            exchange: float.exchange.clone(),
            symbol: float.pair(),
            action: TradeAction::Buy,
            amount_usd: amount,
            price,
            order_id: Some(order_id),
            confidence: 1.0,
            rationale: "BGB fee float top-up (trading.bgb_fee_float)".to_string(),
            ai_votes: Value::Null,
            fuzzy_confidence: 0.0,
            ai_confidence: 0.0,
            source: TradeRecordSource::Gail,
            regime_overlay: None,
            strategy: Some(STRATEGY_TAG.to_string()),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trading::octobot::CurrencyBalance;
    use std::collections::HashMap;

    fn float() -> BgbFeeFloatConfig {
        let mut config = BgbFeeFloatConfig {
            enabled: true,
            ..BgbFeeFloatConfig::default()
        };
        config.normalise();
        config
    }

    #[test]
    fn defaults_are_off_and_paper() {
        let config = BgbFeeFloatConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.mode, BgbFloatMode::Paper);
        assert!(!config.venue_deduction_enabled);
        assert_eq!((config.min_usd, config.target_usd), (3.0, 5.0));
    }

    #[test]
    fn top_ups_only_below_the_minimum_and_within_every_cap() {
        let config = float();
        let now = 1_800_000_000.0;
        let state = BgbFloatState::default();
        assert_eq!(
            plan_top_up(Some(3.5), &state, &config, 1.0, 25.0, now),
            None
        );
        assert_eq!(
            plan_top_up(None, &state, &config, 1.0, 25.0, now),
            None,
            "unknown value: no order"
        );
        assert_eq!(
            plan_top_up(Some(2.0), &state, &config, 1.0, 25.0, now),
            Some(3.0)
        );
        assert_eq!(
            plan_top_up(Some(0.0), &state, &config, 1.0, 25.0, now),
            Some(5.0)
        );
        assert_eq!(
            plan_top_up(Some(4.6 - 2.0), &state, &config, 1.0, 2.0, now),
            Some(2.0),
            "micro max"
        );
        // Interval.
        let mut recent = BgbFloatState::default();
        record_spend(&mut recent, 3.0, now - 60.0, true);
        assert_eq!(
            plan_top_up(Some(0.0), &recent, &config, 1.0, 25.0, now),
            None
        );
        // Daily cap: 10 USD.
        let mut spent = BgbFloatState::default();
        record_spend(&mut spent, 9.5, now - 7_200.0, true);
        assert_eq!(
            plan_top_up(Some(0.0), &spent, &config, 1.0, 25.0, now),
            None,
            "only 0.5 left today"
        );
        assert_eq!(spent.spent_usd, 9.5);
        assert_eq!(spent.top_ups, 1);
    }

    #[test]
    fn the_fee_model_discounts_only_while_the_deduction_is_live_and_funded() {
        let mut config = TradingConfig {
            estimated_fee_bps: 20.0,
            ..TradingConfig::default()
        };
        set_float_healthy(true);
        assert_eq!(effective_fee_bps(&config), 20.0, "float disabled");
        config.bgb_fee_float.enabled = true;
        assert_eq!(effective_fee_bps(&config), 20.0, "deduction not declared");
        config.bgb_fee_float.venue_deduction_enabled = true;
        assert!((effective_fee_bps(&config) - 16.0).abs() < 1e-12);
        set_float_healthy(false);
        assert_eq!(effective_fee_bps(&config), 20.0, "float empty");
    }

    #[test]
    fn other_orders_never_touch_the_float() {
        let mut config = TradingConfig::default();
        assert!(execution_block_reason(&config, "BGB/USDT").is_none());
        config.bgb_fee_float.enabled = true;
        assert!(execution_block_reason(&config, "BGB/USDT").is_some());
        assert!(execution_block_reason(&config, "bgb/usdt:usdt").is_some());
        assert!(execution_block_reason(&config, "BTC/USDT").is_none());
        assert_eq!(protected_asset(&config), Some("BGB"));
    }

    #[test]
    fn float_value_reads_the_exchange_balance_first() {
        let config = float();
        let balance = |value| CurrencyBalance {
            free: 1.0,
            locked: 0.0,
            total: 1.0,
            value_usd: Some(value),
        };
        let mut portfolio = OctobotPortfolio::default();
        portfolio.currencies.insert("BGB".into(), balance(9.0));
        assert_eq!(float_value_usd(&portfolio, &config), Some(9.0));
        portfolio.exchange_currencies.insert(
            "bitget".into(),
            HashMap::from([("bgb".to_string(), balance(4.0))]),
        );
        assert_eq!(float_value_usd(&portfolio, &config), Some(4.0));
    }
}
