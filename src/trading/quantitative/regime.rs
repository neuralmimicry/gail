//! Book-level trend/regime overlay: hold a coin only while its own daily trend
//! is up, otherwise hold USDT.
//!
//! Research on public Bitget daily bars from 2019 to November 2026 found that
//! per-trade signals have no edge after costs, while a simple per-coin trend
//! filter evaluated on the daily close improved both return and drawdown for
//! most coins and for Gail's own book (see `docs/trading-regime-overlay.md`).
//! This module holds the parts of that rule that need no I/O:
//!
//! * [`evaluate_regime`]: completed daily bars to `on`, `off` or `unknown`.
//!   It mirrors `regime.py` from the research: `close_above_sma` compares the
//!   latest completed close with the simple mean of the last `lookback` closes
//!   (that close included, strict `>`), `tsmom` compares it with the close
//!   `lookback` bars earlier (strict `> 0`). There is no hysteresis, because
//!   the research rule had none.
//! * [`RegimeOverlayConfig`]: the `trading.quantitative.regime_overlay`
//!   section, validated and clamped like the rest of the trading config.
//! * [`RegimeOverlayState`]: per-asset signals, switch history and the
//!   recorded pre-exit sleeve size, persisted in `TradingState`.
//! * [`RegimeOverlayState::plan_actions`]: staged exits of `off` holdings and
//!   staged re-entries of assets that turned back `on`.
//!
//! An `unknown` signal never causes an action. It is the state whenever the
//! data cannot support a decision: fewer completed bars than the rule needs,
//! a gap in the daily series, a newest bar that is older than the venue should
//! have published, or a failed fetch.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Seconds in one daily bar.
pub const DAY_SECONDS: f64 = 86_400.0;

/// The newest completed bar may close this long before the next bar should
/// have completed, to allow for venue publication lag. Older data is stale.
pub const MAX_BAR_PUBLICATION_LAG_SECONDS: f64 = 6.0 * 3_600.0;

/// Completed daily bars requested for every evaluation, even when the rule
/// needs fewer. Fifty-bar lookbacks keep ten bars of slack for gaps.
pub const MIN_FETCHED_DAILY_BARS: usize = 60;

/// Two bars whose open times differ by more than this from one day are not
/// consecutive.
const BAR_SPACING_TOLERANCE_SECONDS: f64 = 1.0;

/// The weekly cadence acts on the bar that closes on this UTC weekday
/// (0 = Monday).
const WEEKLY_ANCHOR_WEEKDAY: i64 = 0;

/// After an overlay order made no progress (an execution gate stopped it, or
/// a live-mode order was held back as a paper intent), that asset's next
/// order waits this long. A closed live gate therefore produces one log line
/// per asset every half hour, not one per evaluation tick.
pub const NO_PROGRESS_RETRY_SECONDS: f64 = 1_800.0;

/// After the venue refused an overlay order as below its minimal order size,
/// the same kind of order for that asset is planned again only once it is at
/// least this much (5 %) larger than the refused one, as well as at the venue
/// minimum. This stops one order that market adaptation rounds just below the
/// minimum from being refused again every retry.
pub const VENUE_MINIMUM_REGROWTH_FRACTION: f64 = 0.05;

/// Default per-order cap for overlay exits. The largest holding on 1 Dec 2026
/// was about $57, so one or two orders leave any current position.
pub const DEFAULT_EXIT_ORDER_MAX_USD: f64 = 60.0;

/// Most base assets `excluded_assets` (or its runtime override) may name.
pub const MAX_EXCLUDED_ASSETS: usize = 64;

/// Longest base-asset code accepted in `excluded_assets`.
pub const MAX_EXCLUDED_ASSET_LEN: usize = 32;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $($variant:ident => $text:literal),+ $(,)? }
    ) => {
        $(#[$meta])*
        ///
        /// Deserialised from a string. An unrecognised value is kept as
        /// `Unrecognised` so [`RegimeOverlayConfig::normalise`] can fail safe and
        /// report it, instead of the whole Gail configuration failing to load.
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(from = "String", into = "String")]
        pub enum $name {
            $($variant,)+
            Unrecognised(String),
        }

        impl $name {
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $text,)+
                    Self::Unrecognised(value) => value.as_str(),
                }
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                match value.trim().to_ascii_lowercase().as_str() {
                    $($text => Self::$variant,)+
                    _ => Self::Unrecognised(value),
                }
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.as_str().to_string()
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

string_enum! {
    /// Trend rule that decides whether a coin is held.
    RegimeRule {
        CloseAboveSma => "close_above_sma",
        Tsmom => "tsmom",
    }
}

string_enum! {
    /// How often the signal may change. `daily` acts on every completed daily
    /// bar; `weekly` acts only on the bar that closes on a Monday (UTC).
    RegimeCadence {
        Daily => "daily",
        Weekly => "weekly",
    }
}

string_enum! {
    /// Whether overlay exits and re-entries may place real orders.
    RegimeOverlayMode {
        Paper => "paper",
        Live => "live",
    }
}

string_enum! {
    /// What happens when an exited asset turns back `on`. `restore` re-buys up
    /// to the recorded pre-exit sleeve size; `off` leaves re-buying to the
    /// normal discovery path.
    RegimeReentry {
        Restore => "restore",
        Off => "off",
    }
}

/// `trading.quantitative.regime_overlay`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeOverlayConfig {
    /// Off by default. When on, buys of `off` assets are blocked in both
    /// modes; `mode` decides whether the overlay's own orders go live.
    pub enabled: bool,
    pub rule: RegimeRule,
    /// SMA length or momentum lookback, in completed daily bars.
    pub lookback_days: usize,
    pub cadence: RegimeCadence,
    pub mode: RegimeOverlayMode,
    /// Largest single exit order. Exits are staged in orders of at most this
    /// size; `micro_trade_max_usd` still caps every re-entry order.
    pub exit_order_max_usd: f64,
    pub reentry: RegimeReentry,
    /// How often daily bars are re-checked. A series is downloaded again only
    /// after a new daily bar has completed or a fetch failed.
    pub data_refresh_seconds: u64,
    /// In live mode, overlay exits skip the backtest-profitability gate that
    /// blocks entries. Unset means true in live mode; it never applies in
    /// paper mode or to re-entries.
    pub live_exits_exempt_from_backtest_gate: Option<bool>,
    /// Whether an overlay order that passed every read-only execution gate
    /// and was recorded as a paper intent counts towards the build's paper
    /// qualification. Default true.
    ///
    /// Paper qualification verifies that this build's decision and execution
    /// pipeline reaches a valid order end to end. An overlay order runs the
    /// same execution gates as a signal order (freshness, repricing drift,
    /// venue routing, balances and the sell cap, the minimum order); only the
    /// per-trade net-edge checks are skipped, live as well as paper, because
    /// the overlay has no per-trade edge estimate. It changes no other gate:
    /// operator permission, the auto gate, the backtest gate (whose exemption
    /// stays exits-only) and `mode` are unchanged, and every live order still
    /// passes its own gates.
    pub paper_intents_qualify: bool,
    /// Base assets the overlay leaves alone, as case-insensitive codes such
    /// as `ZEC` (not pairs). An excluded asset gets no exit and no re-entry
    /// order, any exit record it had is dropped, and status shows it as
    /// `excluded`. Its signal is still evaluated and shown, and the buy block
    /// for `off` assets still applies to Gail's own buys. Default empty: every
    /// holding is managed. The runtime override
    /// `regime_overlay_excluded_assets` replaces this list while it is set.
    ///
    /// An entry that is not 1-[`MAX_EXCLUDED_ASSET_LEN`] letters or digits,
    /// or beyond [`MAX_EXCLUDED_ASSETS`], is dropped and reported, and the
    /// overlay falls back to `paper` mode, so a mistyped exclusion can never
    /// let it sell the coin live.
    pub excluded_assets: Vec<String>,
    /// Problems found by [`Self::normalise`]. Read-only: it is reported, never
    /// read from configuration.
    #[serde(skip_deserializing)]
    pub config_errors: Vec<String>,
    /// Smallest order cost each venue accepts, by lower-case venue name: a
    /// copy of `trading.venue_min_order_cost_usd`, made when the trading
    /// configuration is normalised.
    #[serde(skip)]
    pub venue_min_order_usd: std::collections::HashMap<String, f64>,
}

impl Default for RegimeOverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            rule: RegimeRule::CloseAboveSma,
            lookback_days: 50,
            cadence: RegimeCadence::Daily,
            mode: RegimeOverlayMode::Paper,
            exit_order_max_usd: DEFAULT_EXIT_ORDER_MAX_USD,
            reentry: RegimeReentry::Restore,
            data_refresh_seconds: 900,
            live_exits_exempt_from_backtest_gate: None,
            paper_intents_qualify: true,
            excluded_assets: Vec::new(),
            config_errors: Vec::new(),
            venue_min_order_usd: Default::default(),
        }
    }
}

impl RegimeOverlayConfig {
    /// The smallest order worth planning on `exchange`: Gail's own minimum,
    /// or the venue's when that is larger. A smaller order is refused, and a
    /// stage that leaves a smaller remainder leaves something no order can
    /// complete.
    pub fn order_floor_usd(&self, exchange: &str, min_order_usd: f64) -> f64 {
        self.venue_min_order_usd
            .get(&exchange.trim().to_ascii_lowercase())
            .copied()
            .filter(|floor| floor.is_finite())
            .map_or(min_order_usd, |floor| floor.max(min_order_usd))
    }

    /// Clamp numbers and fail safe on unrecognised names: an unknown rule or
    /// cadence disables the overlay, an unknown mode becomes `paper`, an
    /// unknown re-entry policy becomes `off`, and an invalid `excluded_assets`
    /// entry is dropped and makes the mode `paper`.
    pub fn normalise(&mut self) {
        self.config_errors.clear();
        if let RegimeRule::Unrecognised(value) = &self.rule {
            self.config_errors.push(format!(
                "unknown rule {value:?} (expected close_above_sma or tsmom); overlay disabled"
            ));
            self.enabled = false;
        }
        if let RegimeCadence::Unrecognised(value) = &self.cadence {
            self.config_errors.push(format!(
                "unknown cadence {value:?} (expected daily or weekly); overlay disabled"
            ));
            self.enabled = false;
        }
        if let RegimeOverlayMode::Unrecognised(value) = &self.mode {
            self.config_errors.push(format!(
                "unknown mode {value:?} (expected paper or live); using paper"
            ));
            self.mode = RegimeOverlayMode::Paper;
        }
        if let RegimeReentry::Unrecognised(value) = &self.reentry {
            self.config_errors.push(format!(
                "unknown reentry {value:?} (expected restore or off); using off"
            ));
            self.reentry = RegimeReentry::Off;
        }
        let (excluded, refused) = normalise_excluded_assets(&self.excluded_assets);
        self.excluded_assets = excluded;
        if !refused.is_empty() {
            self.config_errors.push(format!(
                "excluded_assets: ignored {refused:?} (expected at most {MAX_EXCLUDED_ASSETS} \
                 base-asset codes of 1-{MAX_EXCLUDED_ASSET_LEN} letters or digits, such as ZEC); \
                 using paper so a coin meant to be excluded is never sold live"
            ));
            self.mode = RegimeOverlayMode::Paper;
        }
        self.lookback_days = self.lookback_days.clamp(2, 365);
        self.exit_order_max_usd = if self.exit_order_max_usd.is_finite() {
            self.exit_order_max_usd.clamp(1.0, 10_000.0)
        } else {
            DEFAULT_EXIT_ORDER_MAX_USD
        };
        self.data_refresh_seconds = self.data_refresh_seconds.clamp(60, 21_600);
    }

    pub fn is_live(&self) -> bool {
        self.mode == RegimeOverlayMode::Live
    }

    /// Whether a live overlay exit may skip the backtest-profitability gate.
    pub fn exits_exempt_from_backtest_gate(&self) -> bool {
        self.is_live() && self.live_exits_exempt_from_backtest_gate.unwrap_or(true)
    }

    pub fn reentry_enabled(&self) -> bool {
        self.reentry == RegimeReentry::Restore
    }

    /// Whether the overlay leaves `asset` alone. Case-insensitive.
    pub fn excludes(&self, asset: &str) -> bool {
        self.excluded_assets.contains(&asset_key(asset))
    }

    /// Completed bars the rule needs before it can say `on` or `off`.
    pub fn required_bars(&self) -> usize {
        required_bars(&self.rule, self.lookback_days)
    }

    /// Daily bars to request from a venue, including the in-progress bar.
    pub fn bars_to_fetch(&self) -> usize {
        let weekly_slack = if self.cadence == RegimeCadence::Weekly {
            7
        } else {
            0
        };
        self.required_bars().max(MIN_FETCHED_DAILY_BARS) + weekly_slack + 2
    }

    /// Short description used in decisions, logs and status.
    pub fn rule_label(&self) -> String {
        format!("{}({}, {})", self.rule, self.lookback_days, self.cadence)
    }
}

fn required_bars(rule: &RegimeRule, lookback: usize) -> usize {
    match rule {
        RegimeRule::Tsmom => lookback + 1,
        _ => lookback,
    }
}

fn valid_excluded_asset(asset: &str) -> bool {
    !asset.is_empty()
        && asset.len() <= MAX_EXCLUDED_ASSET_LEN
        && asset.chars().all(|ch| ch.is_ascii_alphanumeric())
}

/// Lenient form for configuration: blank entries are skipped, the rest are
/// trimmed, upper-cased and de-duplicated. Returns the accepted codes and the
/// refused entries (not letters and digits, too long, or beyond
/// [`MAX_EXCLUDED_ASSETS`]).
pub fn normalise_excluded_assets(entries: &[String]) -> (Vec<String>, Vec<String>) {
    let mut accepted: Vec<String> = Vec::new();
    let mut refused = Vec::new();
    for entry in entries {
        let asset = asset_key(entry);
        if asset.is_empty() || accepted.contains(&asset) {
            continue;
        }
        if !valid_excluded_asset(&asset) || accepted.len() >= MAX_EXCLUDED_ASSETS {
            refused.push(entry.trim().chars().take(64).collect());
            continue;
        }
        accepted.push(asset);
    }
    (accepted, refused)
}

/// Strict form for the runtime override: every entry must be a non-empty
/// code of 1-[`MAX_EXCLUDED_ASSET_LEN`] letters or digits (any case; stored
/// upper-case and de-duplicated), and there may be at most
/// [`MAX_EXCLUDED_ASSETS`]. Returns the stored list or why it is refused.
pub fn validate_excluded_assets(entries: &[String]) -> Result<Vec<String>, String> {
    if entries.len() > MAX_EXCLUDED_ASSETS {
        return Err(format!(
            "at most {MAX_EXCLUDED_ASSETS} assets may be excluded, got {}",
            entries.len()
        ));
    }
    let mut accepted: Vec<String> = Vec::with_capacity(entries.len());
    for entry in entries {
        let asset = asset_key(entry);
        if !valid_excluded_asset(&asset) {
            let shown = entry.trim().chars().take(64).collect::<String>();
            return Err(format!(
                "{shown:?} is not a base-asset code: use 1-{MAX_EXCLUDED_ASSET_LEN} letters or \
                 digits, such as ZEC (not a pair such as ZEC/USDT)"
            ));
        }
        if !accepted.contains(&asset) {
            accepted.push(asset);
        }
    }
    Ok(accepted)
}

// ---------------------------------------------------------------------------
// Daily bars and the rule
// ---------------------------------------------------------------------------

/// One daily candle, reduced to what the rule needs. Times are Unix seconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DailyBar {
    pub open_time: f64,
    pub close_time: f64,
    pub close: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegimeSignal {
    /// Trend up: hold the coin.
    On,
    /// Trend down: hold USDT.
    Off,
    /// Not enough trustworthy data: take no overlay action.
    #[default]
    Unknown,
}

impl RegimeSignal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Unknown => "unknown",
        }
    }
}

/// The rule's verdict for one asset and the numbers behind it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeEvaluation {
    pub signal: RegimeSignal,
    /// Close of the bar the signal was computed on.
    pub close: Option<f64>,
    /// Simple moving average for `close_above_sma`.
    pub sma: Option<f64>,
    /// Fractional return over the lookback for `tsmom`.
    pub trailing_return: Option<f64>,
    /// Close time of the bar the signal was computed on.
    pub as_of: Option<f64>,
    /// Consecutive completed bars available, ending at the newest one.
    pub completed_bars: usize,
    pub reason: String,
}

impl RegimeEvaluation {
    pub fn unknown(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            ..Self::default()
        }
    }
}

/// Bars that had fully closed at `now`, oldest first, one per open time.
///
/// A venue's newest daily candle is the day in progress. Its "close" is the
/// latest trade, so using it would act on a price the rule has not seen at a
/// daily close; it is dropped here and never reaches the rule.
pub fn completed_daily_bars(bars: &[DailyBar], now: f64) -> Vec<DailyBar> {
    let mut completed = bars
        .iter()
        .copied()
        .filter(|bar| {
            bar.open_time.is_finite()
                && bar.close_time.is_finite()
                && bar.close.is_finite()
                && bar.close > 0.0
                && bar.close_time > bar.open_time
                && bar.close_time <= now
        })
        .collect::<Vec<_>>();
    completed.sort_by(|left, right| left.open_time.total_cmp(&right.open_time));
    // One bar per open time; a later duplicate in the response wins.
    let mut unique: Vec<DailyBar> = Vec::with_capacity(completed.len());
    for bar in completed {
        match unique.last_mut() {
            Some(last)
                if (last.open_time - bar.open_time).abs() < BAR_SPACING_TOLERANCE_SECONDS =>
            {
                *last = bar;
            }
            _ => unique.push(bar),
        }
    }
    unique
}

/// The newest run of consecutive daily bars. A missing day restarts the run,
/// as the research code restarted its moving average after a gap.
fn trailing_contiguous_run(bars: &[DailyBar]) -> &[DailyBar] {
    let mut start = bars.len().saturating_sub(1);
    while start > 0 {
        let spacing = bars[start].open_time - bars[start - 1].open_time;
        if (spacing - DAY_SECONDS).abs() > BAR_SPACING_TOLERANCE_SECONDS {
            break;
        }
        start -= 1;
    }
    &bars[start..]
}

/// Monday = 0 for a Unix time, in UTC.
fn utc_weekday(unix_seconds: f64) -> i64 {
    let days = (unix_seconds / DAY_SECONDS).floor() as i64;
    // 1970-01-01 was a Thursday.
    (days + 3).rem_euclid(7)
}

/// Apply the rule to completed daily bars as of `now`.
///
/// Bars may include the in-progress candle and arrive in any order; only bars
/// closed at `now` are used. The result is `unknown` when there are fewer
/// consecutive completed bars than the rule needs, or when the newest
/// completed bar is older than the venue should have published.
pub fn evaluate_regime(
    bars: &[DailyBar],
    now: f64,
    rule: &RegimeRule,
    lookback: usize,
    cadence: &RegimeCadence,
) -> RegimeEvaluation {
    if matches!(rule, RegimeRule::Unrecognised(_))
        || matches!(cadence, RegimeCadence::Unrecognised(_))
    {
        return RegimeEvaluation::unknown("unrecognised rule or cadence");
    }
    let lookback = lookback.max(1);
    let completed = completed_daily_bars(bars, now);
    let run = trailing_contiguous_run(&completed);
    let Some(newest) = run.last() else {
        return RegimeEvaluation::unknown("no completed daily bars");
    };
    let mut evaluation = RegimeEvaluation {
        completed_bars: run.len(),
        ..RegimeEvaluation::default()
    };
    // The newest bar should have closed within the last day; allow for
    // publication lag, then treat the series as stale.
    if now - newest.close_time > DAY_SECONDS + MAX_BAR_PUBLICATION_LAG_SECONDS {
        evaluation.reason = format!(
            "stale: newest completed bar closed {:.1} h ago",
            (now - newest.close_time) / 3_600.0
        );
        return evaluation;
    }
    let index = match cadence {
        RegimeCadence::Weekly => {
            match run
                .iter()
                .rposition(|bar| utc_weekday(bar.close_time) == WEEKLY_ANCHOR_WEEKDAY)
            {
                Some(index) => index,
                None => {
                    evaluation.reason = "no weekly anchor bar in the series".to_string();
                    return evaluation;
                }
            }
        }
        _ => run.len() - 1,
    };
    let needed = required_bars(rule, lookback);
    if index + 1 < needed {
        evaluation.reason = format!(
            "insufficient history: {} consecutive completed daily bars, rule needs {needed}",
            index + 1
        );
        return evaluation;
    }
    let bar = run[index];
    evaluation.close = Some(bar.close);
    evaluation.as_of = Some(bar.close_time);
    match rule {
        RegimeRule::Tsmom => {
            let base = run[index - lookback].close;
            let trailing_return = bar.close / base - 1.0;
            evaluation.trailing_return = Some(trailing_return);
            evaluation.signal = if trailing_return > 0.0 {
                RegimeSignal::On
            } else {
                RegimeSignal::Off
            };
            evaluation.reason = format!(
                "{lookback}-day return {:+.2}% {} 0",
                trailing_return * 100.0,
                if trailing_return > 0.0 { ">" } else { "<=" }
            );
        }
        _ => {
            let window = &run[index + 1 - lookback..=index];
            let sma = window.iter().map(|bar| bar.close).sum::<f64>() / lookback as f64;
            evaluation.sma = Some(sma);
            evaluation.signal = if bar.close > sma {
                RegimeSignal::On
            } else {
                RegimeSignal::Off
            };
            evaluation.reason = format!(
                "close {} {lookback}-day SMA {}",
                if bar.close > sma {
                    "above"
                } else {
                    "at or below"
                },
                format_price(sma)
            );
        }
    }
    evaluation
}

fn format_price(value: f64) -> String {
    if value >= 100.0 {
        format!("{value:.2}")
    } else if value >= 1.0 {
        format!("{value:.4}")
    } else {
        format!("{value:.8}")
    }
}

// ---------------------------------------------------------------------------
// Persisted overlay state
// ---------------------------------------------------------------------------

/// What Gail was holding when an asset turned `off`, and the overlay orders
/// since. In paper mode the quantities are simulated: they let the overlay
/// stage a paper exit to completion while the real holding is unchanged.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeExitRecord {
    /// Mode the record was made in. A record from the other mode is discarded,
    /// because paper quantities say nothing about live holdings.
    pub mode: String,
    pub started_at: f64,
    /// Exchange that held the asset when the exit was recorded.
    pub exchange: String,
    pub pre_exit_quantity: f64,
    /// Recorded pre-exit sleeve size; re-entry never buys back more.
    pub pre_exit_value_usd: f64,
    pub pre_exit_price: f64,
    pub exited_quantity: f64,
    pub exited_usd: f64,
    pub reentered_quantity: f64,
    pub reentered_usd: f64,
    pub exit_orders: u32,
    pub reentry_orders: u32,
    pub last_order_at: Option<f64>,
    /// Last time an overlay order for this asset went to execution, and
    /// whether it made progress (placed live, or a paper intent in paper mode).
    pub last_attempt_at: Option<f64>,
    pub last_attempt_progressed: bool,
}

/// The venue refused this asset's last overlay order of `kind` as below its
/// minimal order size. That order is not planned again until it reaches the
/// minimum ([`Self::allows`]) or the regime switches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VenueMinimumBlock {
    pub kind: OverlayActionKind,
    #[serde(default)]
    pub rejected_at: f64,
    /// Planned amount of the refused order.
    #[serde(default)]
    pub rejected_usd: f64,
    /// Venue minimum cost (quote currency, USDT) and quantity, when known.
    #[serde(default)]
    pub min_cost_usd: Option<f64>,
    #[serde(default)]
    pub min_amount: Option<f64>,
    /// Who found the order below the minimum: `gail` (its venue order rules,
    /// before OctoBot was called), `octobot` or `exchange`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_by: Option<String>,
}

impl VenueMinimumBlock {
    /// Whether an order of `amount_usd` for `quantity` units may be tried:
    /// it is at the known venue minimums and has grown by
    /// [`VENUE_MINIMUM_REGROWTH_FRACTION`] since the refusal.
    pub fn allows(&self, amount_usd: f64, quantity: f64) -> bool {
        amount_usd.is_finite()
            && amount_usd >= self.rejected_usd * (1.0 + VENUE_MINIMUM_REGROWTH_FRACTION)
            && self.min_cost_usd.is_none_or(|min| amount_usd >= min)
            && self
                .min_amount
                .is_none_or(|min| quantity.is_finite() && quantity >= min)
    }
}

/// Overlay view of one asset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeAssetState {
    /// `ASSET/USDT`.
    pub symbol: String,
    /// Venue whose public candles produced the evaluation.
    pub data_exchange: Option<String>,
    pub evaluation: RegimeEvaluation,
    pub evaluated_at: Option<f64>,
    /// Last `on`/`off` seen. `unknown` never overwrites it, so a data outage
    /// does not count as a switch.
    pub last_known_signal: RegimeSignal,
    pub last_switch_at: Option<f64>,
    pub data_error: Option<String>,
    pub exit: Option<RegimeExitRecord>,
    /// Set when the venue refused the asset's last overlay order as below its
    /// minimal order size; cleared by a regime switch or an order going through.
    pub venue_minimum: Option<VenueMinimumBlock>,
}

impl RegimeAssetState {
    pub fn signal(&self) -> RegimeSignal {
        self.evaluation.signal
    }

    /// Whether the venue minimum holds back an order of `kind` for
    /// `amount_usd` at `price`.
    pub fn held_below_venue_minimum(
        &self,
        kind: OverlayActionKind,
        amount_usd: f64,
        price: f64,
    ) -> bool {
        self.venue_minimum
            .as_ref()
            .filter(|block| block.kind == kind)
            .is_some_and(|block| !block.allows(amount_usd, amount_usd / price))
    }
}

/// A change between `on` and `off` for one asset.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RegimeSwitch {
    pub asset: String,
    pub from: RegimeSignal,
    pub to: RegimeSignal,
    pub evaluation: RegimeEvaluation,
}

/// One held (or recently held) asset, priced in USD.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayHolding {
    pub asset: String,
    /// Exchange holding most of the asset; empty when unknown.
    pub exchange: String,
    pub quantity: f64,
    pub price: f64,
}

impl OverlayHolding {
    pub fn value_usd(&self) -> f64 {
        let value = self.quantity * self.price;
        if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        }
    }
}

/// Order-size limits applied to overlay plans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLimits {
    /// Effective minimum order (`micro_trade_min_usd`); smaller is dust.
    pub min_order_usd: f64,
    /// Exit cap (`exit_order_max_usd`).
    pub exit_order_max_usd: f64,
    /// Re-entry cap (`micro_trade_max_usd`).
    pub entry_order_max_usd: f64,
    /// Free USDT that live re-entries can spend, when known. Re-entry targets
    /// are then scaled pro rata to it (see [`RegimeOverlayState::reentry_scale`]);
    /// `None` restores every sleeve in full, as before.
    pub reentry_cash_usd: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayActionKind {
    Exit,
    Reentry,
}

impl OverlayActionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exit => "exit",
            Self::Reentry => "reentry",
        }
    }
}

/// One staged overlay order.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OverlayAction {
    pub asset: String,
    pub exchange: String,
    pub symbol: String,
    pub kind: OverlayActionKind,
    pub amount_usd: f64,
    /// Price the plan was sized at.
    pub price: f64,
    /// Exit: remaining (paper-adjusted) holding value. Re-entry: remaining
    /// amount to restore.
    pub remaining_usd: f64,
    pub stage: u32,
    pub reason: String,
}

/// Size the next staged order for `remaining_usd`.
///
/// Orders never exceed `cap_usd` (raised to the minimum order if it is
/// smaller). If a full-size order would leave less than the minimum, the order
/// is reduced so the remainder can still be traded. Nothing below the minimum
/// is ever planned: that is dust.
pub fn stage_order_usd(remaining_usd: f64, cap_usd: f64, min_order_usd: f64) -> Option<f64> {
    if !(remaining_usd.is_finite() && cap_usd.is_finite() && min_order_usd.is_finite()) {
        return None;
    }
    let floor = min_order_usd.max(0.01);
    let cap = cap_usd.max(floor);
    if remaining_usd + f64::EPSILON < floor {
        return None;
    }
    if remaining_usd <= cap {
        return Some(remaining_usd);
    }
    let mut order = cap;
    if remaining_usd - order < floor {
        order = remaining_usd - floor;
        if order < floor {
            order = cap;
        }
    }
    Some(order)
}

/// Persisted overlay state (`TradingState::regime_overlay`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegimeOverlayState {
    pub assets: BTreeMap<String, RegimeAssetState>,
    pub last_refresh_at: Option<f64>,
    pub last_refresh_error: Option<String>,
    pub switches_total: u64,
    pub exit_orders_total: u64,
    pub reentry_orders_total: u64,
    pub paper_intents_total: u64,
    /// Overlay orders the venue refused as below its minimal order size.
    pub venue_minimum_rejections_total: u64,
}

fn asset_key(asset: &str) -> String {
    asset.trim().to_ascii_uppercase()
}

impl RegimeOverlayState {
    /// Signal used for actions and buy gates; `unknown` for untracked assets.
    pub fn signal_for(&self, asset: &str) -> RegimeSignal {
        self.assets
            .get(&asset_key(asset))
            .map(RegimeAssetState::signal)
            .unwrap_or_default()
    }

    /// Store a fresh evaluation and report a switch between `on` and `off`.
    pub fn apply_evaluation(
        &mut self,
        asset: &str,
        data_exchange: Option<String>,
        evaluation: RegimeEvaluation,
        data_error: Option<String>,
        now: f64,
    ) -> Option<RegimeSwitch> {
        let key = asset_key(asset);
        let entry = self.assets.entry(key.clone()).or_default();
        entry.symbol = format!("{key}/USDT");
        if data_exchange.is_some() {
            entry.data_exchange = data_exchange;
        }
        entry.data_error = data_error;
        entry.evaluated_at = Some(now);
        let signal = evaluation.signal;
        entry.evaluation = evaluation;
        if signal == RegimeSignal::Unknown {
            return None;
        }
        let previous = entry.last_known_signal;
        entry.last_known_signal = signal;
        if previous == signal {
            return None;
        }
        // A switch plans the other kind of order: a venue-minimum refusal of
        // the previous kind no longer applies.
        entry.venue_minimum = None;
        // The first known signal for an asset is an observation, not a switch.
        if previous != RegimeSignal::Unknown {
            entry.last_switch_at = Some(now);
            self.switches_total = self.switches_total.saturating_add(1);
        }
        Some(RegimeSwitch {
            asset: key,
            from: previous,
            to: signal,
            evaluation: entry.evaluation.clone(),
        })
    }

    /// Holding quantity as the overlay sees it: the real quantity in live
    /// mode, adjusted by simulated paper orders in paper mode.
    pub fn effective_quantity(
        &self,
        asset: &str,
        actual_quantity: f64,
        config: &RegimeOverlayConfig,
    ) -> f64 {
        let actual = if actual_quantity.is_finite() {
            actual_quantity.max(0.0)
        } else {
            0.0
        };
        if config.is_live() {
            return actual;
        }
        match self
            .assets
            .get(&asset_key(asset))
            .and_then(|entry| entry.exit.as_ref())
            .filter(|record| record.mode == config.mode.as_str())
        {
            Some(record) => (actual - record.exited_quantity + record.reentered_quantity).max(0.0),
            None => actual,
        }
    }

    /// Create, keep or retire exit records after a refresh. Returns log lines.
    ///
    /// * `off` with a holding of at least the minimum order and no record:
    ///   record the pre-exit sleeve size.
    /// * A record made in the other mode is discarded.
    /// * `on` with a record: the record is retired once re-entry is complete,
    ///   or straight away when re-entry is off.
    /// * An excluded asset never gets a record, and a record it has is
    ///   dropped: the overlay hands the holding back to its owner, and starts
    ///   afresh from the holding at that time if the exclusion is lifted.
    pub fn sync_exit_records(
        &mut self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
        now: f64,
    ) -> Vec<String> {
        let mut events = Vec::new();
        let holdings_by_asset = holdings
            .iter()
            .map(|holding| (asset_key(&holding.asset), holding))
            .collect::<BTreeMap<_, _>>();
        let floor = limits.min_order_usd.max(0.01);
        let mode = config.mode.as_str().to_string();
        let keys = self.assets.keys().cloned().collect::<Vec<_>>();
        for key in keys {
            let holding = holdings_by_asset.get(&key).copied();
            let effective_value = holding
                .map(|holding| {
                    self.effective_quantity(&key, holding.quantity, config) * holding.price
                })
                .filter(|value| value.is_finite())
                .unwrap_or(0.0);
            let Some(entry) = self.assets.get_mut(&key) else {
                continue;
            };
            if entry
                .exit
                .as_ref()
                .is_some_and(|record| record.mode != mode)
            {
                entry.exit = None;
                events.push(format!(
                    "{key}: discarded exit record from another overlay mode"
                ));
            }
            if config.excludes(&key) {
                if let Some(record) = entry.exit.take() {
                    events.push(format!(
                        "{key}: excluded from the overlay; dropped its exit record (pre-exit \
                         ${:.2}, exited ${:.2}, re-entered ${:.2})",
                        record.pre_exit_value_usd, record.exited_usd, record.reentered_usd
                    ));
                }
                continue;
            }
            match entry.signal() {
                RegimeSignal::Off => {
                    if entry.exit.is_none()
                        && let Some(holding) = holding
                        && holding.value_usd() + f64::EPSILON >= floor
                    {
                        entry.exit = Some(RegimeExitRecord {
                            mode: mode.clone(),
                            started_at: now,
                            exchange: holding.exchange.clone(),
                            pre_exit_quantity: holding.quantity,
                            pre_exit_value_usd: holding.value_usd(),
                            pre_exit_price: holding.price,
                            ..RegimeExitRecord::default()
                        });
                        events.push(format!(
                            "{key}: recorded pre-exit sleeve ${:.2} ({} units)",
                            holding.value_usd(),
                            holding.quantity
                        ));
                    }
                }
                RegimeSignal::On => {
                    let Some(record) = entry.exit.as_ref() else {
                        continue;
                    };
                    // What is left below the venue's minimum cannot be bought:
                    // the re-entry is as complete as the venue allows. The
                    // next exit and re-entry start from the holding then.
                    let reentry_floor = config.order_floor_usd(&record.exchange, floor);
                    let retire = if !config.reentry_enabled() {
                        Some("re-entry is off")
                    } else if reentry_remaining_usd(record, effective_value) + f64::EPSILON
                        < reentry_floor
                    {
                        Some("re-entry complete")
                    } else {
                        None
                    };
                    if let Some(why) = retire {
                        events.push(format!(
                            "{key}: retired exit record ({why}; pre-exit ${:.2}, re-entered ${:.2})",
                            record.pre_exit_value_usd, record.reentered_usd
                        ));
                        entry.exit = None;
                    }
                }
                RegimeSignal::Unknown => {}
            }
        }
        events
    }

    /// Staged overlay orders for the current holdings. Pure: it reads state
    /// and never changes it. An `unknown` or excluded asset gets no action,
    /// and an order the venue minimum holds back is left out.
    pub fn plan_actions(
        &self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
    ) -> Vec<OverlayAction> {
        self.plan(holdings, config, limits, false)
    }

    /// The orders [`Self::plan_actions`] leaves out because the venue refused
    /// them as below its minimal order size and they have not reached it.
    pub fn venue_minimum_held_actions(
        &self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
    ) -> Vec<OverlayAction> {
        self.plan(holdings, config, limits, true)
    }

    /// Staged orders the venue minimum holds back when `held` is true, the
    /// others when it is false.
    fn plan(
        &self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
        held: bool,
    ) -> Vec<OverlayAction> {
        if !config.enabled {
            return Vec::new();
        }
        let holdings_by_asset = holdings
            .iter()
            .map(|holding| (asset_key(&holding.asset), holding))
            .collect::<BTreeMap<_, _>>();
        let reentry_scale = self.reentry_scale(holdings, config, limits);
        let mut actions = Vec::new();
        for (key, entry) in &self.assets {
            if config.excludes(key) {
                continue;
            }
            let holding = holdings_by_asset.get(key).copied();
            match entry.signal() {
                RegimeSignal::Off => {
                    let Some(holding) = holding else {
                        continue;
                    };
                    if !(holding.price.is_finite() && holding.price > 0.0) {
                        continue;
                    }
                    let quantity = self.effective_quantity(key, holding.quantity, config);
                    let remaining = quantity * holding.price;
                    let exchange = preferred_exchange(holding, entry);
                    // Stage by the venue's minimum, so the last stage can be
                    // sold. A holding already below it is planned as before
                    // and held until it reaches the minimum.
                    let floor = Some(config.order_floor_usd(&exchange, limits.min_order_usd))
                        .filter(|floor| remaining >= *floor && limits.exit_order_max_usd >= *floor)
                        .unwrap_or(limits.min_order_usd);
                    let Some(amount) = stage_order_usd(remaining, limits.exit_order_max_usd, floor)
                    else {
                        continue;
                    };
                    if entry.held_below_venue_minimum(
                        OverlayActionKind::Exit,
                        amount,
                        holding.price,
                    ) != held
                    {
                        continue;
                    }
                    let stage = entry
                        .exit
                        .as_ref()
                        .map(|record| record.exit_orders + 1)
                        .unwrap_or(1);
                    actions.push(OverlayAction {
                        asset: key.clone(),
                        exchange,
                        symbol: format!("{key}/USDT"),
                        kind: OverlayActionKind::Exit,
                        amount_usd: amount,
                        price: holding.price,
                        remaining_usd: remaining,
                        stage,
                        reason: format!(
                            "regime off ({}): {}; exit stage {stage}, ${amount:.2} of ${remaining:.2}",
                            config.rule_label(),
                            entry.evaluation.reason
                        ),
                    });
                }
                RegimeSignal::On => {
                    if !config.reentry_enabled() {
                        continue;
                    }
                    let Some(record) = entry
                        .exit
                        .as_ref()
                        .filter(|record| record.mode == config.mode.as_str())
                    else {
                        continue;
                    };
                    let price = holding
                        .map(|holding| holding.price)
                        .filter(|price| price.is_finite() && *price > 0.0)
                        .or_else(|| entry.evaluation.close.filter(|price| *price > 0.0));
                    let Some(price) = price else {
                        continue;
                    };
                    let actual_quantity = holding.map(|holding| holding.quantity).unwrap_or(0.0);
                    let current_value =
                        self.effective_quantity(key, actual_quantity, config) * price;
                    let remaining =
                        scaled_reentry_remaining_usd(record, current_value, reentry_scale);
                    let exchange = holding
                        .map(|holding| preferred_exchange(holding, entry))
                        .filter(|exchange| !exchange.is_empty())
                        .unwrap_or_else(|| record.exchange.clone());
                    let floor = config.order_floor_usd(&exchange, limits.min_order_usd);
                    if limits.entry_order_max_usd < floor {
                        // No order can respect both the cap and the venue.
                        continue;
                    }
                    let Some(amount) =
                        stage_order_usd(remaining, limits.entry_order_max_usd, floor)
                    else {
                        continue;
                    };
                    if entry.held_below_venue_minimum(OverlayActionKind::Reentry, amount, price)
                        != held
                    {
                        continue;
                    }
                    let stage = record.reentry_orders + 1;
                    actions.push(OverlayAction {
                        asset: key.clone(),
                        exchange,
                        symbol: format!("{key}/USDT"),
                        kind: OverlayActionKind::Reentry,
                        amount_usd: amount,
                        price,
                        remaining_usd: remaining,
                        stage,
                        reason: format!(
                            "regime back on ({}): {}; re-entry stage {stage}, ${amount:.2} of ${remaining:.2} toward {:.0} % of the pre-exit ${:.2}",
                            config.rule_label(),
                            entry.evaluation.reason,
                            100.0 * reentry_scale,
                            record.pre_exit_value_usd
                        ),
                    });
                }
                RegimeSignal::Unknown => {}
            }
        }
        // Exits first (they reduce risk and fund re-entries), largest first.
        actions.sort_by(|left, right| {
            (left.kind == OverlayActionKind::Reentry)
                .cmp(&(right.kind == OverlayActionKind::Reentry))
                .then_with(|| right.amount_usd.total_cmp(&left.amount_usd))
                .then_with(|| left.asset.cmp(&right.asset))
        });
        actions
    }

    /// The share of each recorded sleeve that live re-entries restore: 1.0
    /// when the cash covers every open sleeve, else the free USDT plus what
    /// the recorded coins are worth now, divided by their pre-exit values.
    ///
    /// Every open exit record counts, `off` ones too, so the coin that turns
    /// back on first cannot spend the cash the others' sleeves need: no
    /// single coin can take the whole book. Each coin's target is its
    /// pre-exit value times this share, so the split stays pro rata as
    /// stages fill (bought value moves from cash to the coin, the total is
    /// unchanged). Paper mode, and an unknown cash balance, restore in full;
    /// execution still caps each buy at the venue's free quote.
    pub fn reentry_scale(
        &self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
    ) -> f64 {
        let Some(cash) = limits.reentry_cash_usd.filter(|cash| cash.is_finite()) else {
            return 1.0;
        };
        if !config.is_live() || !config.reentry_enabled() {
            return 1.0;
        }
        let holdings_by_asset = holdings
            .iter()
            .map(|holding| (asset_key(&holding.asset), holding))
            .collect::<BTreeMap<_, _>>();
        let mut claims = 0.0;
        let mut held = 0.0;
        for (key, entry) in &self.assets {
            if config.excludes(key) {
                continue;
            }
            let Some(record) = entry
                .exit
                .as_ref()
                .filter(|record| record.mode == config.mode.as_str())
            else {
                continue;
            };
            if !(record.pre_exit_value_usd.is_finite() && record.pre_exit_value_usd > 0.0) {
                continue;
            }
            claims += record.pre_exit_value_usd;
            let holding = holdings_by_asset.get(key).copied();
            let price = holding
                .map(|holding| holding.price)
                .filter(|price| price.is_finite() && *price > 0.0)
                .or_else(|| entry.evaluation.close.filter(|price| *price > 0.0));
            if let (Some(holding), Some(price)) = (holding, price) {
                let value = self.effective_quantity(key, holding.quantity, config) * price;
                if value.is_finite() {
                    held += value.max(0.0);
                }
            }
        }
        if claims <= 0.0 {
            return 1.0;
        }
        ((cash.max(0.0) + held) / claims).clamp(0.0, 1.0)
    }

    /// [`Self::plan_actions`] without assets whose last order made no
    /// progress less than [`NO_PROGRESS_RETRY_SECONDS`] ago.
    pub fn plan_actions_at(
        &self,
        holdings: &[OverlayHolding],
        config: &RegimeOverlayConfig,
        limits: &OverlayLimits,
        now: f64,
    ) -> Vec<OverlayAction> {
        let mut actions = self.plan_actions(holdings, config, limits);
        actions.retain(|action| self.retry_after(&action.asset).is_none_or(|at| now >= at));
        actions
    }

    /// When an asset whose last overlay order made no progress may try again.
    pub fn retry_after(&self, asset: &str) -> Option<f64> {
        let record = self.assets.get(&asset_key(asset))?.exit.as_ref()?;
        if record.last_attempt_progressed {
            return None;
        }
        record
            .last_attempt_at
            .map(|at| at + NO_PROGRESS_RETRY_SECONDS)
    }

    /// Note an execution attempt. `progressed` is true for a live fill, or a
    /// paper intent in paper mode.
    pub fn record_attempt(&mut self, asset: &str, progressed: bool, now: f64) {
        if let Some(record) = self
            .assets
            .get_mut(&asset_key(asset))
            .and_then(|entry| entry.exit.as_mut())
        {
            record.last_attempt_at = Some(now);
            record.last_attempt_progressed = progressed;
        }
    }

    /// Note that the venue refused an overlay order of `kind` for
    /// `amount_usd` at `price` as below its minimal order size. That order is
    /// held back until it reaches the minimum or the regime switches. A
    /// repeat refusal of the same kind keeps the larger of the known
    /// minimums, so a refusal that reports less never lowers the hold.
    #[allow(clippy::too_many_arguments)]
    pub fn record_venue_minimum_rejection(
        &mut self,
        asset: &str,
        kind: OverlayActionKind,
        amount_usd: f64,
        min_cost_usd: Option<f64>,
        min_amount: Option<f64>,
        checked_by: Option<&str>,
        now: f64,
    ) {
        self.venue_minimum_rejections_total = self.venue_minimum_rejections_total.saturating_add(1);
        let Some(entry) = self.assets.get_mut(&asset_key(asset)) else {
            return;
        };
        let valid = |value: Option<f64>| value.filter(|value| value.is_finite() && *value > 0.0);
        let larger = |left: Option<f64>, right: Option<f64>| match (valid(left), valid(right)) {
            (Some(left), Some(right)) => Some(left.max(right)),
            (left, right) => left.or(right),
        };
        let previous = entry
            .venue_minimum
            .as_ref()
            .filter(|block| block.kind == kind);
        entry.venue_minimum = Some(VenueMinimumBlock {
            kind,
            rejected_at: now,
            rejected_usd: if amount_usd.is_finite() {
                amount_usd.max(0.0)
            } else {
                0.0
            },
            min_cost_usd: larger(min_cost_usd, previous.and_then(|block| block.min_cost_usd)),
            min_amount: larger(min_amount, previous.and_then(|block| block.min_amount)),
            checked_by: checked_by
                .map(str::trim)
                .filter(|checked_by| !checked_by.is_empty())
                .map(str::to_string),
        });
    }

    /// Count a live-mode overlay order that the global live gates held back
    /// as a paper intent. It does not move any quantity.
    pub fn record_gated_paper_intent(&mut self) {
        self.paper_intents_total = self.paper_intents_total.saturating_add(1);
    }

    /// Book an overlay order that was placed live or accepted as a paper
    /// intent. Paper orders move the simulated quantities; live orders are
    /// counted, and the real holding is read from the portfolio next time.
    pub fn record_execution(
        &mut self,
        asset: &str,
        kind: OverlayActionKind,
        amount_usd: f64,
        price: f64,
        paper: bool,
        now: f64,
    ) {
        let quantity = if price.is_finite() && price > 0.0 && amount_usd.is_finite() {
            (amount_usd / price).max(0.0)
        } else {
            0.0
        };
        if paper {
            self.paper_intents_total = self.paper_intents_total.saturating_add(1);
        }
        match kind {
            OverlayActionKind::Exit => {
                self.exit_orders_total = self.exit_orders_total.saturating_add(1)
            }
            OverlayActionKind::Reentry => {
                self.reentry_orders_total = self.reentry_orders_total.saturating_add(1)
            }
        }
        if let Some(entry) = self.assets.get_mut(&asset_key(asset))
            && entry
                .venue_minimum
                .as_ref()
                .is_some_and(|block| block.kind == kind)
        {
            entry.venue_minimum = None;
        }
        let Some(record) = self
            .assets
            .get_mut(&asset_key(asset))
            .and_then(|entry| entry.exit.as_mut())
        else {
            return;
        };
        match kind {
            OverlayActionKind::Exit => {
                record.exited_quantity += quantity;
                record.exited_usd += amount_usd.max(0.0);
                record.exit_orders = record.exit_orders.saturating_add(1);
            }
            OverlayActionKind::Reentry => {
                record.reentered_quantity += quantity;
                record.reentered_usd += amount_usd.max(0.0);
                record.reentry_orders = record.reentry_orders.saturating_add(1);
            }
        }
        record.last_order_at = Some(now);
    }

    /// Forget assets that are neither held, being exited or re-entered, nor in
    /// `keep`, once their evaluation is older than `max_age_seconds`.
    pub fn prune_untracked(&mut self, keep: &[String], now: f64, max_age_seconds: f64) {
        self.assets.retain(|key, entry| {
            entry.exit.is_some()
                || keep.iter().any(|asset| asset_key(asset) == *key)
                || entry
                    .evaluated_at
                    .is_some_and(|at| now - at <= max_age_seconds)
        });
    }
}

/// Amount still to buy back: the gap to the recorded sleeve, and never more
/// than the sleeve in total across re-entry orders.
fn reentry_remaining_usd(record: &RegimeExitRecord, current_value_usd: f64) -> f64 {
    scaled_reentry_remaining_usd(record, current_value_usd, 1.0)
}

/// [`reentry_remaining_usd`] toward `scale` times the recorded sleeve.
fn scaled_reentry_remaining_usd(
    record: &RegimeExitRecord,
    current_value_usd: f64,
    scale: f64,
) -> f64 {
    let scale = if scale.is_finite() {
        scale.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let to_target = record.pre_exit_value_usd * scale - current_value_usd.max(0.0);
    let budget = record.pre_exit_value_usd - record.reentered_usd;
    to_target.min(budget).max(0.0)
}

fn preferred_exchange(holding: &OverlayHolding, entry: &RegimeAssetState) -> String {
    if !holding.exchange.trim().is_empty() {
        return holding.exchange.clone();
    }
    entry
        .exit
        .as_ref()
        .map(|record| record.exchange.clone())
        .filter(|exchange| !exchange.is_empty())
        .or_else(|| entry.data_exchange.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: f64 = 1_790_000_000.0;

    /// Consecutive daily bars closing at T0 + DAY, T0 + 2 DAY, ...
    fn bars(closes: &[f64]) -> Vec<DailyBar> {
        closes
            .iter()
            .enumerate()
            .map(|(index, close)| DailyBar {
                open_time: T0 + index as f64 * DAY_SECONDS,
                close_time: T0 + (index + 1) as f64 * DAY_SECONDS,
                close: *close,
            })
            .collect()
    }

    /// Just after the last bar in `series` closed.
    fn after_close(series: &[DailyBar]) -> f64 {
        series.last().unwrap().close_time + 60.0
    }

    fn sma(series: &[DailyBar], now: f64, lookback: usize) -> RegimeEvaluation {
        evaluate_regime(
            series,
            now,
            &RegimeRule::CloseAboveSma,
            lookback,
            &RegimeCadence::Daily,
        )
    }

    #[test]
    fn close_above_sma_matches_hand_computed_cases() {
        // 3-day SMA of 10, 11, 15 = 12; 15 > 12 -> on.
        let series = bars(&[10.0, 11.0, 15.0]);
        let evaluation = sma(&series, after_close(&series), 3);
        assert_eq!(evaluation.signal, RegimeSignal::On);
        assert!((evaluation.sma.unwrap() - 12.0).abs() < 1e-12);
        assert_eq!(evaluation.close, Some(15.0));
        assert_eq!(evaluation.as_of, Some(series[2].close_time));

        // SMA of 11, 15, 7 = 11; 7 < 11 -> off. Only the last 3 closes count.
        let series = bars(&[100.0, 11.0, 15.0, 7.0]);
        let evaluation = sma(&series, after_close(&series), 3);
        assert_eq!(evaluation.signal, RegimeSignal::Off);
        assert!((evaluation.sma.unwrap() - 11.0).abs() < 1e-12);

        // Equal to the SMA is not above it (strict, as in regime.py).
        let series = bars(&[12.0, 12.0, 12.0]);
        assert_eq!(
            sma(&series, after_close(&series), 3).signal,
            RegimeSignal::Off
        );

        // 50-day: 49 closes of 100, then 101 -> SMA 100.02, on; then 99 -> off.
        let mut closes = vec![100.0; 49];
        closes.push(101.0);
        let series = bars(&closes);
        let evaluation = sma(&series, after_close(&series), 50);
        assert_eq!(evaluation.signal, RegimeSignal::On);
        assert!((evaluation.sma.unwrap() - 100.02).abs() < 1e-9);
        closes.push(99.0);
        let series = bars(&closes);
        let evaluation = sma(&series, after_close(&series), 50);
        // Window 100 x 48, 101, 99 -> 100.0.
        assert!((evaluation.sma.unwrap() - 100.0).abs() < 1e-9);
        assert_eq!(evaluation.signal, RegimeSignal::Off);
    }

    #[test]
    fn insufficient_bars_are_unknown() {
        let series = bars(&[1.0; 49]);
        let evaluation = sma(&series, after_close(&series), 50);
        assert_eq!(evaluation.signal, RegimeSignal::Unknown);
        assert_eq!(evaluation.completed_bars, 49);
        assert!(evaluation.reason.contains("insufficient history"));
        assert_eq!(evaluation.sma, None);

        // tsmom needs lookback + 1 closes.
        let series = bars(&[1.0, 2.0, 3.0]);
        let now = after_close(&series);
        let tsmom = |lookback| {
            evaluate_regime(
                &series,
                now,
                &RegimeRule::Tsmom,
                lookback,
                &RegimeCadence::Daily,
            )
        };
        assert_eq!(tsmom(3).signal, RegimeSignal::Unknown);
        let evaluation = tsmom(2);
        assert_eq!(evaluation.signal, RegimeSignal::On);
        assert!((evaluation.trailing_return.unwrap() - 2.0).abs() < 1e-12);

        assert_eq!(
            sma(&[], T0, 50).signal,
            RegimeSignal::Unknown,
            "no data is unknown"
        );
    }

    #[test]
    fn tsmom_is_strictly_positive_return() {
        let series = bars(&[10.0, 30.0, 10.0]);
        let evaluation = evaluate_regime(
            &series,
            after_close(&series),
            &RegimeRule::Tsmom,
            2,
            &RegimeCadence::Daily,
        );
        assert_eq!(evaluation.trailing_return, Some(0.0));
        assert_eq!(evaluation.signal, RegimeSignal::Off);
    }

    #[test]
    fn the_in_progress_bar_is_never_used() {
        // Three completed bars, SMA(3) of 10, 10, 10 = 10, close 10 -> off.
        // The venue also returns today's candle, trading at 1000 so far.
        let mut series = bars(&[10.0, 10.0, 10.0, 1_000.0]);
        let in_progress = series[3];
        let now = in_progress.open_time + 3_600.0;
        let evaluation = sma(&series, now, 3);
        assert_eq!(evaluation.signal, RegimeSignal::Off);
        assert_eq!(evaluation.close, Some(10.0));
        assert_eq!(evaluation.as_of, Some(series[2].close_time));
        assert_eq!(evaluation.completed_bars, 3);

        // Order does not matter, and the in-progress bar does not count
        // towards the history requirement either.
        series.reverse();
        let evaluation = sma(&series, now, 4);
        assert_eq!(evaluation.signal, RegimeSignal::Unknown);

        // Once that bar has closed it is used.
        series.reverse();
        let evaluation = sma(&series, in_progress.close_time, 3);
        assert_eq!(evaluation.close, Some(1_000.0));
        assert_eq!(evaluation.signal, RegimeSignal::On);
    }

    #[test]
    fn gaps_and_stale_series_are_unknown() {
        // A missing day restarts the run: only the 2 bars after the gap count.
        let mut series = bars(&[10.0, 10.0, 10.0, 10.0, 20.0, 30.0]);
        series.remove(3);
        let evaluation = sma(&series, after_close(&series), 3);
        assert_eq!(evaluation.signal, RegimeSignal::Unknown);
        assert_eq!(evaluation.completed_bars, 2);

        // The newest completed bar closed more than a day plus the publication
        // allowance ago: the venue stopped publishing or the data is old.
        let series = bars(&[10.0, 11.0, 15.0]);
        let late = series[2].close_time + DAY_SECONDS + MAX_BAR_PUBLICATION_LAG_SECONDS + 1.0;
        let evaluation = sma(&series, late, 3);
        assert_eq!(evaluation.signal, RegimeSignal::Unknown);
        assert!(evaluation.reason.starts_with("stale"));
        // Within the allowance it is still current.
        let on_time = series[2].close_time + DAY_SECONDS + 60.0;
        assert_eq!(sma(&series, on_time, 3).signal, RegimeSignal::On);
    }

    #[test]
    fn weekly_cadence_acts_on_the_monday_close_only() {
        // Find a T0-based bar index whose close falls on a Monday.
        let series = bars(&[10.0; 20]);
        let monday = series
            .iter()
            .rposition(|bar| utc_weekday(bar.close_time) == 0)
            .unwrap();
        assert!(
            monday + 1 < series.len(),
            "the fixture needs bars after a Monday close"
        );
        let mut closes = vec![10.0; 20];
        // After the Monday close the price rises, but weekly cadence keeps
        // the Monday verdict (close 10 = SMA 10 -> off).
        for (offset, close) in closes.iter_mut().skip(monday + 1).enumerate() {
            *close = 50.0 + offset as f64;
        }
        let series = bars(&closes);
        let now = after_close(&series);
        let weekly = evaluate_regime(
            &series,
            now,
            &RegimeRule::CloseAboveSma,
            3,
            &RegimeCadence::Weekly,
        );
        let daily = evaluate_regime(
            &series,
            now,
            &RegimeRule::CloseAboveSma,
            3,
            &RegimeCadence::Daily,
        );
        assert_eq!(weekly.as_of, Some(series[monday].close_time));
        assert_eq!(weekly.signal, RegimeSignal::Off);
        assert_eq!(daily.signal, RegimeSignal::On);
        assert_eq!(utc_weekday(1_796_169_600.0), 2, "2026-12-02 is a Wednesday");
    }

    #[test]
    fn config_defaults_and_validation() {
        let config = RegimeOverlayConfig::default();
        assert!(!config.enabled, "the overlay is opt-in");
        assert_eq!(config.rule, RegimeRule::CloseAboveSma);
        assert_eq!(config.lookback_days, 50);
        assert_eq!(config.cadence, RegimeCadence::Daily);
        assert_eq!(config.mode, RegimeOverlayMode::Paper);
        assert_eq!(config.reentry, RegimeReentry::Restore);
        assert_eq!(config.exit_order_max_usd, 60.0);
        assert_eq!(config.data_refresh_seconds, 900);
        assert!(
            !config.exits_exempt_from_backtest_gate(),
            "never in paper mode"
        );
        assert!(config.bars_to_fetch() >= MIN_FETCHED_DAILY_BARS);
        assert!(
            config.paper_intents_qualify,
            "gated overlay paper intents count as qualification evidence by default"
        );
        let opted_out: RegimeOverlayConfig =
            serde_yaml::from_str("enabled: true\npaper_intents_qualify: false\n").unwrap();
        assert!(!opted_out.paper_intents_qualify);
        let omitted: RegimeOverlayConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert!(
            omitted.paper_intents_qualify,
            "an omitted key keeps the default"
        );

        let mut live = RegimeOverlayConfig {
            mode: RegimeOverlayMode::Live,
            ..RegimeOverlayConfig::default()
        };
        assert!(
            live.exits_exempt_from_backtest_gate(),
            "default true when live"
        );
        live.live_exits_exempt_from_backtest_gate = Some(false);
        assert!(!live.exits_exempt_from_backtest_gate());

        let mut parsed: RegimeOverlayConfig = serde_json::from_value(serde_json::json!({
            "enabled": true,
            "rule": "TSMOM",
            "lookback_days": 10_000,
            "mode": "LIVE",
            "exit_order_max_usd": -5.0,
            "data_refresh_seconds": 1,
            "config_errors": ["injected"],
        }))
        .unwrap();
        parsed.normalise();
        assert_eq!(parsed.rule, RegimeRule::Tsmom);
        assert_eq!(parsed.mode, RegimeOverlayMode::Live);
        assert_eq!(parsed.lookback_days, 365);
        assert_eq!(parsed.exit_order_max_usd, 1.0);
        assert_eq!(parsed.data_refresh_seconds, 60);
        assert!(parsed.enabled);
        assert!(parsed.config_errors.is_empty(), "errors cannot be injected");

        // A typo fails safe and is reported, without breaking config loading.
        let mut typo: RegimeOverlayConfig =
            serde_yaml::from_str("enabled: true\nrule: sma\nmode: lvie\nreentry: always\n")
                .expect("an unknown name must not break config loading");
        typo.normalise();
        assert!(!typo.enabled, "an unknown rule disables the overlay");
        assert_eq!(
            typo.mode,
            RegimeOverlayMode::Paper,
            "an unknown mode is paper"
        );
        assert_eq!(
            typo.reentry,
            RegimeReentry::Off,
            "an unknown re-entry never buys"
        );
        assert_eq!(typo.config_errors.len(), 3);
        let mut not_a_number = RegimeOverlayConfig {
            exit_order_max_usd: f64::NAN,
            ..RegimeOverlayConfig::default()
        };
        not_a_number.normalise();
        assert_eq!(not_a_number.exit_order_max_usd, DEFAULT_EXIT_ORDER_MAX_USD);
        let mut unknown_cadence = RegimeOverlayConfig {
            enabled: true,
            cadence: RegimeCadence::from("hourly".to_string()),
            ..RegimeOverlayConfig::default()
        };
        unknown_cadence.normalise();
        assert!(!unknown_cadence.enabled);

        // Round trip through YAML keeps the documented spelling.
        let yaml = serde_yaml::to_string(&RegimeOverlayConfig::default()).unwrap();
        assert!(yaml.contains("rule: close_above_sma"));
        assert!(yaml.contains("mode: paper"));
    }

    #[test]
    fn staged_orders_respect_the_cap_and_the_minimum() {
        // $57 position, $25 cap, $1 minimum: 25, 25, then 7.
        let mut remaining = 57.0;
        let mut orders = Vec::new();
        while let Some(order) = stage_order_usd(remaining, 25.0, 1.0) {
            assert!(order <= 25.0 + 1e-9);
            orders.push(order);
            remaining -= order;
        }
        assert_eq!(orders, vec![25.0, 25.0, 7.0]);
        // $25.50 with a $25 cap would leave $0.50 of dust: sell $24.50 first.
        assert_eq!(stage_order_usd(25.5, 25.0, 1.0), Some(24.5));
        assert_eq!(stage_order_usd(1.0, 25.0, 1.0), Some(1.0));
        assert_eq!(
            stage_order_usd(0.99, 25.0, 1.0),
            None,
            "dust is never planned"
        );
        // A cap below the minimum is raised to the minimum.
        assert_eq!(stage_order_usd(10.0, 0.5, 2.0), Some(2.0));
        assert_eq!(stage_order_usd(f64::NAN, 25.0, 1.0), None);
    }

    fn off_evaluation() -> RegimeEvaluation {
        RegimeEvaluation {
            signal: RegimeSignal::Off,
            close: Some(70.0),
            sma: Some(75.0),
            as_of: Some(T0),
            completed_bars: 60,
            reason: "close at or below 50-day SMA 75.0000".into(),
            ..RegimeEvaluation::default()
        }
    }

    fn on_evaluation() -> RegimeEvaluation {
        RegimeEvaluation {
            signal: RegimeSignal::On,
            close: Some(80.0),
            sma: Some(75.0),
            ..off_evaluation()
        }
    }

    fn limits() -> OverlayLimits {
        OverlayLimits {
            min_order_usd: 1.0,
            exit_order_max_usd: 25.0,
            entry_order_max_usd: 25.0,
            reentry_cash_usd: None,
        }
    }

    fn enabled(mode: RegimeOverlayMode) -> RegimeOverlayConfig {
        RegimeOverlayConfig {
            enabled: true,
            mode,
            ..RegimeOverlayConfig::default()
        }
    }

    fn sol(quantity: f64, price: f64) -> OverlayHolding {
        OverlayHolding {
            asset: "SOL".into(),
            exchange: "bitget".into(),
            quantity,
            price,
        }
    }

    #[test]
    fn switches_are_counted_only_between_known_signals() {
        let mut state = RegimeOverlayState::default();
        let first = state.apply_evaluation("sol", Some("bitget".into()), on_evaluation(), None, T0);
        assert_eq!(
            first.as_ref().map(|switch| switch.to),
            Some(RegimeSignal::On)
        );
        assert_eq!(state.switches_total, 0, "first observation is not a switch");
        assert!(
            state
                .apply_evaluation(
                    "SOL",
                    None,
                    RegimeEvaluation::unknown("fetch failed"),
                    Some("timeout".into()),
                    T0 + 1.0
                )
                .is_none()
        );
        assert_eq!(state.signal_for("SOL"), RegimeSignal::Unknown);
        assert_eq!(state.assets["SOL"].data_exchange.as_deref(), Some("bitget"));
        let switch = state
            .apply_evaluation("SOL", None, off_evaluation(), None, T0 + 2.0)
            .unwrap();
        assert_eq!(
            (switch.from, switch.to),
            (RegimeSignal::On, RegimeSignal::Off)
        );
        assert_eq!(state.switches_total, 1);
        assert_eq!(state.assets["SOL"].last_switch_at, Some(T0 + 2.0));
        assert_eq!(state.signal_for("unheld"), RegimeSignal::Unknown);
    }

    #[test]
    fn live_exit_is_staged_by_cap_and_reentry_restores_the_recorded_sleeve() {
        let config = enabled(RegimeOverlayMode::Live);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", Some("bitget".into()), off_evaluation(), None, T0);
        let holdings = vec![sol(0.8, 71.25)]; // $57
        let events = state.sync_exit_records(&holdings, &config, &limits(), T0);
        assert_eq!(events.len(), 1);
        let record = state.assets["SOL"].exit.clone().unwrap();
        assert!((record.pre_exit_value_usd - 57.0).abs() < 1e-9);

        let actions = state.plan_actions(&holdings, &config, &limits());
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].kind, OverlayActionKind::Exit);
        assert_eq!(actions[0].amount_usd, 25.0);
        assert_eq!(actions[0].symbol, "SOL/USDT");
        assert_eq!(actions[0].exchange, "bitget");
        state.record_execution("SOL", OverlayActionKind::Exit, 25.0, 71.25, false, T0);

        // Live mode reads the real holding: after the fills, $32 then $7 left.
        let actions = state.plan_actions(&[sol(32.0 / 71.25, 71.25)], &config, &limits());
        assert!((actions[0].amount_usd - 25.0).abs() < 1e-9);
        let actions = state.plan_actions(&[sol(7.0 / 71.25, 71.25)], &config, &limits());
        assert!((actions[0].amount_usd - 7.0).abs() < 1e-9);
        assert_eq!(actions[0].stage, 2);
        // Dust below the minimum order is never planned.
        assert!(
            state
                .plan_actions(&[sol(0.005, 71.25)], &config, &limits())
                .is_empty()
        );

        // Back on: re-buy up to the recorded $57 in trade-cap stages.
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0 + DAY_SECONDS);
        let dust = [sol(0.005, 80.0)]; // $0.40 left
        assert!(
            state
                .sync_exit_records(&dust, &config, &limits(), T0)
                .is_empty()
        );
        let actions = state.plan_actions(&dust, &config, &limits());
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].kind, OverlayActionKind::Reentry);
        assert_eq!(actions[0].amount_usd, 25.0);
        assert!((actions[0].remaining_usd - 56.6).abs() < 1e-9);
        state.record_execution("SOL", OverlayActionKind::Reentry, 25.0, 80.0, false, T0);
        state.record_execution("SOL", OverlayActionKind::Reentry, 25.0, 80.0, false, T0);
        // Total re-entry never exceeds the recorded sleeve, whatever the holding.
        let actions = state.plan_actions(&dust, &config, &limits());
        assert!((actions[0].amount_usd - 7.0).abs() < 1e-9);
        state.record_execution("SOL", OverlayActionKind::Reentry, 7.0, 80.0, false, T0);
        assert!(state.plan_actions(&dust, &config, &limits()).is_empty());
        let events = state.sync_exit_records(&dust, &config, &limits(), T0);
        assert!(events[0].contains("re-entry complete"));
        assert!(state.assets["SOL"].exit.is_none());
        assert_eq!(state.exit_orders_total, 1);
        assert_eq!(state.reentry_orders_total, 3);
    }

    #[test]
    fn paper_mode_simulates_the_exit_without_changing_the_real_holding() {
        let config = enabled(RegimeOverlayMode::Paper);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        let holdings = vec![sol(0.8, 71.25)];
        state.sync_exit_records(&holdings, &config, &limits(), T0);
        let mut amounts = Vec::new();
        for _ in 0..5 {
            let actions = state.plan_actions(&holdings, &config, &limits());
            let Some(action) = actions.first() else { break };
            amounts.push((action.amount_usd * 100.0).round() / 100.0);
            state.record_execution(
                "SOL",
                action.kind,
                action.amount_usd,
                action.price,
                true,
                T0,
            );
        }
        assert_eq!(
            amounts,
            vec![25.0, 25.0, 7.0],
            "paper exit runs to completion"
        );
        assert_eq!(state.paper_intents_total, 3);
        assert!(state.effective_quantity("SOL", 0.8, &config) < 1e-9);

        // Switching to live discards the simulated record; the real holding
        // is exited from scratch.
        let live = enabled(RegimeOverlayMode::Live);
        let events = state.sync_exit_records(&holdings, &live, &limits(), T0);
        assert!(
            events
                .iter()
                .any(|event| event.contains("another overlay mode"))
        );
        let record = state.assets["SOL"].exit.as_ref().unwrap();
        assert_eq!(record.mode, "live");
        assert_eq!(record.exited_quantity, 0.0);
        assert_eq!(
            state.plan_actions(&holdings, &live, &limits())[0].amount_usd,
            25.0
        );
    }

    #[test]
    fn unknown_or_disabled_takes_no_action_and_reentry_off_retires_records() {
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        let holdings = vec![sol(0.8, 71.25)];
        let config = enabled(RegimeOverlayMode::Live);
        state.sync_exit_records(&holdings, &config, &limits(), T0);
        let disabled = RegimeOverlayConfig::default();
        assert!(
            state
                .plan_actions(&holdings, &disabled, &limits())
                .is_empty()
        );
        state.apply_evaluation("SOL", None, RegimeEvaluation::unknown("timeout"), None, T0);
        assert!(state.plan_actions(&holdings, &config, &limits()).is_empty());
        assert!(
            state.assets["SOL"].exit.is_some(),
            "unknown keeps the record"
        );

        let no_reentry = RegimeOverlayConfig {
            reentry: RegimeReentry::Off,
            ..config.clone()
        };
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0);
        assert!(state.plan_actions(&[], &no_reentry, &limits()).is_empty());
        state.sync_exit_records(&[], &no_reentry, &limits(), T0);
        assert!(state.assets["SOL"].exit.is_none());
    }

    #[test]
    fn an_order_without_progress_waits_before_retrying() {
        let config = enabled(RegimeOverlayMode::Live);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        let holdings = vec![sol(0.8, 71.25)];
        state.sync_exit_records(&holdings, &config, &limits(), T0);
        assert_eq!(
            state
                .plan_actions_at(&holdings, &config, &limits(), T0)
                .len(),
            1
        );
        state.record_attempt("SOL", false, T0);
        state.record_gated_paper_intent();
        assert!(
            state
                .plan_actions_at(&holdings, &config, &limits(), T0 + 60.0)
                .is_empty()
        );
        assert_eq!(
            state.retry_after("SOL"),
            Some(T0 + NO_PROGRESS_RETRY_SECONDS)
        );
        assert_eq!(
            state.plan_actions(&holdings, &config, &limits()).len(),
            1,
            "status still shows the pending exit"
        );
        assert_eq!(
            state
                .plan_actions_at(
                    &holdings,
                    &config,
                    &limits(),
                    T0 + NO_PROGRESS_RETRY_SECONDS
                )
                .len(),
            1
        );
        state.record_attempt("SOL", true, T0 + 1.0);
        assert!(state.retry_after("SOL").is_none());
        assert_eq!(state.paper_intents_total, 1);
        assert_eq!(
            state.exit_orders_total, 0,
            "a held-back order is not an exit order"
        );
    }

    /// Stages sized by Gail's own 1 USDT minimum could leave a last stage of a
    /// few USDT, which a venue with a 10 USDT minimum never accepts.
    #[test]
    fn stages_leave_no_remainder_below_the_venue_minimum() {
        let mut config = enabled(RegimeOverlayMode::Live);
        config.venue_min_order_usd.insert("bitget".into(), 10.0);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        let held = vec![sol(1.0, 52.2)];
        state.sync_exit_records(&held, &config, &limits(), T0);
        // Exit: 25, then 17.2 so that the last 10 can still be sold.
        let mut left = 52.2;
        let mut exits = Vec::new();
        while let Some(action) = state
            .plan_actions(&[sol(left / 52.2, 52.2)], &config, &limits())
            .first()
        {
            exits.push(action.amount_usd);
            left -= action.amount_usd;
            assert!(exits.len() < 10);
        }
        assert_eq!(exits.len(), 3);
        assert!(
            exits.iter().all(|amount| *amount >= 10.0 - 1e-9),
            "{exits:?}"
        );
        assert!(left.abs() < 1e-9);

        // Re-entry: 2.2 USDT short of the sleeve is as complete as the venue
        // allows, so nothing is planned and the record is retired.
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0 + 1.0);
        let nearly = vec![sol(50.0 / 52.2, 52.2)];
        assert!(state.plan_actions(&nearly, &config, &limits()).is_empty());
        let events = state.sync_exit_records(&nearly, &config, &limits(), T0 + 2.0);
        assert!(events[0].contains("re-entry complete"), "{events:?}");
        assert!(state.assets["SOL"].exit.is_none());
        // Off again and back on: the next re-entry is planned above 10 USDT.
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0 + 3.0);
        state.sync_exit_records(&nearly, &config, &limits(), T0 + 3.0);
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0 + 4.0);
        let action = &state.plan_actions(&[], &config, &limits())[0];
        assert!(action.amount_usd >= 10.0, "{action:?}");
        // A cap below the venue minimum places nothing instead of exceeding it.
        let capped = OverlayLimits {
            entry_order_max_usd: 5.0,
            ..limits()
        };
        assert!(state.plan_actions(&[], &config, &capped).is_empty());
    }

    #[test]
    fn state_round_trips_through_json() {
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", Some("bitget".into()), on_evaluation(), None, T0);
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0 + 1.0);
        state.sync_exit_records(
            &[sol(0.8, 71.25)],
            &enabled(RegimeOverlayMode::Live),
            &limits(),
            T0,
        );
        state.record_execution("SOL", OverlayActionKind::Exit, 25.0, 71.25, false, T0 + 2.0);
        state.last_refresh_at = Some(T0 + 3.0);
        let json = serde_json::to_string(&state).unwrap();
        let restored: RegimeOverlayState = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, state);
        // Older state files without the section restore to the default.
        let empty: RegimeOverlayState = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, RegimeOverlayState::default());
    }

    #[test]
    fn prune_keeps_held_tracked_and_recent_assets() {
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("OLD", None, on_evaluation(), None, T0);
        state.apply_evaluation("BTC", None, on_evaluation(), None, T0);
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        state.sync_exit_records(
            &[sol(0.8, 71.25)],
            &enabled(RegimeOverlayMode::Live),
            &limits(),
            T0,
        );
        state.prune_untracked(
            &["btc".to_string()],
            T0 + 3.0 * DAY_SECONDS,
            2.0 * DAY_SECONDS,
        );
        assert_eq!(
            state.assets.keys().cloned().collect::<Vec<_>>(),
            vec!["BTC", "SOL"]
        );
    }

    /// SOL worth `value_usd` at 71.25.
    fn sol_worth(value_usd: f64) -> OverlayHolding {
        sol(value_usd / 71.25, 71.25)
    }

    #[test]
    fn a_venue_minimum_refusal_holds_the_dust_exit_until_it_reaches_the_minimum() {
        let config = enabled(RegimeOverlayMode::Live);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", Some("bitget".into()), off_evaluation(), None, T0);
        let dust = [sol_worth(2.5)];
        state.sync_exit_records(&dust, &config, &limits(), T0);
        let actions = state.plan_actions(&dust, &config, &limits());
        assert_eq!(actions.len(), 1);
        assert!((actions[0].amount_usd - 2.5).abs() < 1e-9);

        // The venue refuses $2.50 against its $5 minimum: nothing was sold.
        state.record_attempt("SOL", false, T0 + 10.0);
        state.record_venue_minimum_rejection(
            "SOL",
            OverlayActionKind::Exit,
            2.5,
            Some(5.0),
            Some(0.01),
            None,
            T0 + 10.0,
        );
        assert_eq!(state.venue_minimum_rejections_total, 1);
        let block = state.assets["SOL"].venue_minimum.clone().unwrap();
        assert_eq!(block.kind, OverlayActionKind::Exit);
        assert_eq!(block.rejected_usd, 2.5);
        assert_eq!(block.min_cost_usd, Some(5.0));

        // Held back however long Gail waits, while it stays below the minimum,
        // and reported apart from the pending orders.
        assert!(state.plan_actions(&dust, &config, &limits()).is_empty());
        assert!(
            state
                .plan_actions_at(
                    &dust,
                    &config,
                    &limits(),
                    T0 + 10.0 * NO_PROGRESS_RETRY_SECONDS
                )
                .is_empty()
        );
        let held = state.venue_minimum_held_actions(&dust, &config, &limits());
        assert_eq!(held.len(), 1);
        assert!((held[0].remaining_usd - 2.5).abs() < 1e-9);
        assert!(
            state
                .plan_actions(&[sol_worth(4.9)], &config, &limits())
                .is_empty()
        );

        // Once the position reaches the minimum it is tried again, after the
        // usual no-progress delay.
        let grown = [sol_worth(6.0)];
        let actions = state.plan_actions(&grown, &config, &limits());
        assert_eq!(actions.len(), 1);
        assert!((actions[0].amount_usd - 6.0).abs() < 1e-9);
        assert!(
            state
                .venue_minimum_held_actions(&grown, &config, &limits())
                .is_empty()
        );
        assert!(
            state
                .plan_actions_at(&grown, &config, &limits(), T0 + 60.0)
                .is_empty()
        );
        assert_eq!(
            state
                .plan_actions_at(
                    &grown,
                    &config,
                    &limits(),
                    T0 + 10.0 + NO_PROGRESS_RETRY_SECONDS
                )
                .len(),
            1
        );
        // The exit record is untouched.
        let record = state.assets["SOL"].exit.as_ref().unwrap();
        assert_eq!(record.exited_usd, 0.0);
        assert_eq!(record.exit_orders, 0);
        assert_eq!(state.exit_orders_total, 0);
    }

    #[test]
    fn a_venue_minimum_refusal_needs_regrowth_as_well_as_the_known_minimum() {
        // Market adaptation rounded a $5.05 order below the $5 minimum: the
        // same size must not be refused again at every retry.
        let rounded = VenueMinimumBlock {
            kind: OverlayActionKind::Exit,
            rejected_at: T0,
            rejected_usd: 5.05,
            min_cost_usd: Some(5.0),
            min_amount: None,
            checked_by: None,
        };
        assert!(!rounded.allows(5.05, 1.0));
        assert!(!rounded.allows(5.3, 1.0));
        assert!(rounded.allows(5.31, 1.0));
        // Without known limits only regrowth counts.
        let unknown = VenueMinimumBlock {
            rejected_usd: 2.5,
            min_cost_usd: None,
            ..rounded.clone()
        };
        assert!(!unknown.allows(2.6, 1.0));
        assert!(unknown.allows(2.63, 1.0));
        // A known minimal quantity must be met too.
        let quantity = VenueMinimumBlock {
            rejected_usd: 2.5,
            min_cost_usd: Some(5.0),
            min_amount: Some(0.1),
            ..rounded
        };
        assert!(!quantity.allows(6.0, 0.05));
        assert!(quantity.allows(6.0, 0.1));
        assert!(!quantity.allows(f64::NAN, 0.1));
    }

    #[test]
    fn a_repeat_refusal_never_lowers_the_known_venue_minimum() {
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("ZEC", Some("bitget".into()), off_evaluation(), None, T0);
        // Gail's venue order rules held a $2.21 re-entry against 10 USDT.
        state.record_venue_minimum_rejection(
            "ZEC",
            OverlayActionKind::Reentry,
            2.21,
            Some(10.0),
            None,
            Some("gail"),
            T0,
        );
        let block = state.assets["ZEC"].venue_minimum.clone().unwrap();
        assert_eq!(block.checked_by.as_deref(), Some("gail"));
        // Bitget then refuses a $10.50 order and OctoBot reports 1 USDT.
        state.record_venue_minimum_rejection(
            "ZEC",
            OverlayActionKind::Reentry,
            10.5,
            Some(1.0),
            Some(0.001),
            Some("exchange"),
            T0 + 60.0,
        );
        let block = state.assets["ZEC"].venue_minimum.clone().unwrap();
        assert_eq!(block.min_cost_usd, Some(10.0), "the larger minimum is kept");
        assert_eq!(block.min_amount, Some(0.001));
        assert_eq!(block.rejected_usd, 10.5);
        assert_eq!(block.checked_by.as_deref(), Some("exchange"));
        assert_eq!(state.venue_minimum_rejections_total, 2);
        // An order of another kind starts its own block.
        state.record_venue_minimum_rejection(
            "ZEC",
            OverlayActionKind::Exit,
            3.0,
            Some(1.0),
            None,
            None,
            T0 + 120.0,
        );
        let block = state.assets["ZEC"].venue_minimum.clone().unwrap();
        assert_eq!(block.kind, OverlayActionKind::Exit);
        assert_eq!(block.min_cost_usd, Some(1.0));
        assert_eq!(block.checked_by, None);
    }

    #[test]
    fn a_regime_switch_clears_the_venue_minimum_and_reentry_restores_the_sleeve() {
        let config = enabled(RegimeOverlayMode::Live);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", Some("bitget".into()), off_evaluation(), None, T0);
        // $57 recorded, $50 sold in two orders, $2.50 of dust refused.
        state.sync_exit_records(&[sol(0.8, 71.25)], &config, &limits(), T0);
        state.record_execution("SOL", OverlayActionKind::Exit, 25.0, 71.25, false, T0);
        state.record_execution("SOL", OverlayActionKind::Exit, 25.0, 71.25, false, T0);
        let dust_quantity = 2.5 / 71.25;
        state.record_venue_minimum_rejection(
            "SOL",
            OverlayActionKind::Exit,
            2.5,
            Some(5.0),
            None,
            None,
            T0 + 1.0,
        );
        assert!(
            state
                .plan_actions(&[sol(dust_quantity, 71.25)], &config, &limits())
                .is_empty()
        );

        // Back on: the switch clears the refusal and re-entry restores the
        // recorded sleeve minus what is still held.
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0 + DAY_SECONDS);
        assert!(state.assets["SOL"].venue_minimum.is_none());
        let holding = [sol(dust_quantity, 80.0)];
        let actions = state.plan_actions(&holding, &config, &limits());
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].kind, OverlayActionKind::Reentry);
        assert_eq!(actions[0].amount_usd, 25.0);
        assert!((actions[0].remaining_usd - (57.0 - dust_quantity * 80.0)).abs() < 1e-9);

        // A re-entry refusal holds only re-entries; the next switch clears it.
        state.record_venue_minimum_rejection(
            "SOL",
            OverlayActionKind::Reentry,
            25.0,
            Some(30.0),
            None,
            None,
            T0 + DAY_SECONDS,
        );
        assert!(state.plan_actions(&holding, &config, &limits()).is_empty());
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0 + 2.0 * DAY_SECONDS);
        assert!(state.assets["SOL"].venue_minimum.is_none());
        assert_eq!(state.venue_minimum_rejections_total, 2);
    }

    /// 2026-12: $428 of open sleeves (ZEC $210) against $180 of USDT. The
    /// first coin back on must not spend the cash the other sleeves need.
    #[test]
    fn live_reentry_is_sized_pro_rata_to_the_free_usdt_so_no_coin_takes_the_book() {
        let config = enabled(RegimeOverlayMode::Live);
        let coin = |asset: &str, value: f64| OverlayHolding {
            asset: asset.into(),
            exchange: "bitget".into(),
            quantity: value / 80.0,
            price: 80.0,
        };
        let cash = |usd: f64| OverlayLimits {
            reentry_cash_usd: Some(usd),
            ..limits()
        };
        let mut state = RegimeOverlayState::default();
        for asset in ["ZEC", "SOL", "XRP"] {
            state.apply_evaluation(asset, Some("bitget".into()), off_evaluation(), None, T0);
        }
        // Sleeves of $210 + $57 + $35 = $302, all sold; $151 of USDT is left.
        state.sync_exit_records(
            &[coin("ZEC", 210.0), coin("SOL", 57.0), coin("XRP", 35.0)],
            &config,
            &limits(),
            T0,
        );
        assert!((state.reentry_scale(&[], &config, &cash(151.0)) - 0.5).abs() < 1e-12);
        // Unknown cash, enough cash, or paper mode restore every sleeve in full.
        assert_eq!(state.reentry_scale(&[], &config, &limits()), 1.0);
        assert_eq!(state.reentry_scale(&[], &config, &cash(400.0)), 1.0);
        let paper = enabled(RegimeOverlayMode::Paper);
        assert_eq!(state.reentry_scale(&[], &paper, &cash(151.0)), 1.0);
        // An excluded coin's sleeve claims no cash.
        let mut excluding = config.clone();
        excluding.excluded_assets = vec!["XRP".into()];
        assert!((state.reentry_scale(&[], &excluding, &cash(151.0)) - 151.0 / 267.0).abs() < 1e-12);

        // ZEC is back on first: it re-buys half its sleeve in capped stages,
        // not the whole $151.
        state.apply_evaluation("ZEC", None, on_evaluation(), None, T0 + DAY_SECONDS);
        let mut usdt = 151.0;
        let mut zec = 0.0;
        let mut stages = Vec::new();
        for _ in 0..10 {
            let holdings = [coin("ZEC", zec)];
            let actions = state.plan_actions(&holdings, &config, &cash(usdt));
            let Some(action) = actions.first() else {
                break;
            };
            assert_eq!(action.asset, "ZEC");
            assert!(
                action
                    .reason
                    .contains("toward 50 % of the pre-exit $210.00")
            );
            state.record_execution(
                "ZEC",
                OverlayActionKind::Reentry,
                action.amount_usd,
                80.0,
                false,
                T0 + DAY_SECONDS,
            );
            usdt -= action.amount_usd;
            zec += action.amount_usd;
            stages.push(action.amount_usd);
        }
        assert!((zec - 105.0).abs() < 1e-9, "{stages:?}");
        assert_eq!(stages.len(), 5, "{stages:?}");

        // SOL then gets half its sleeve from the cash kept for it.
        state.apply_evaluation("SOL", None, on_evaluation(), None, T0 + 2.0 * DAY_SECONDS);
        let actions = state.plan_actions(&[coin("ZEC", zec)], &config, &cash(usdt));
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].asset, "SOL");
        assert!((actions[0].remaining_usd - 28.5).abs() < 1e-9);

        // The retirement check is not cash-scaled: a sleeve restored only in
        // part keeps its record for when cash is back.
        let events = state.sync_exit_records(&[coin("ZEC", zec)], &config, &cash(usdt), T0);
        assert!(events.is_empty(), "{events:?}");
        assert!(state.assets["ZEC"].exit.is_some());
    }

    #[test]
    fn an_order_that_goes_through_clears_its_venue_minimum() {
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
        state.sync_exit_records(
            &[sol(0.8, 71.25)],
            &enabled(RegimeOverlayMode::Live),
            &limits(),
            T0,
        );
        state.record_venue_minimum_rejection(
            "SOL",
            OverlayActionKind::Exit,
            2.5,
            Some(5.0),
            None,
            None,
            T0,
        );
        // A re-entry going through leaves an exit refusal in place.
        state.record_execution("SOL", OverlayActionKind::Reentry, 25.0, 80.0, false, T0);
        assert!(state.assets["SOL"].venue_minimum.is_some());
        state.record_execution("SOL", OverlayActionKind::Exit, 6.0, 71.25, false, T0);
        assert!(state.assets["SOL"].venue_minimum.is_none());
        // Persisted with the rest of the state.
        state.record_venue_minimum_rejection(
            "SOL",
            OverlayActionKind::Exit,
            2.5,
            None,
            Some(0.01),
            None,
            T0,
        );
        let json = serde_json::to_string(&state).unwrap();
        let restored: RegimeOverlayState = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, state);
    }

    fn zec(quantity: f64, price: f64) -> OverlayHolding {
        OverlayHolding {
            asset: "ZEC".into(),
            exchange: "binance".into(),
            quantity,
            price,
        }
    }

    fn excluding(mode: RegimeOverlayMode, assets: &[&str]) -> RegimeOverlayConfig {
        let mut config = RegimeOverlayConfig {
            excluded_assets: assets.iter().map(|asset| asset.to_string()).collect(),
            ..enabled(mode)
        };
        config.normalise();
        config
    }

    #[test]
    fn an_excluded_holding_gets_no_exit_and_no_exit_record() {
        // 4 Dec 2026: the owner bought ~$212 of ZEC by hand while ZEC was
        // below its 50-day SMA. Listed in any case, it is left alone.
        for listed in ["ZEC", "zec", " Zec "] {
            for mode in [RegimeOverlayMode::Paper, RegimeOverlayMode::Live] {
                let config = excluding(mode.clone(), &[listed]);
                assert_eq!(config.excluded_assets, vec!["ZEC".to_string()]);
                assert!(config.config_errors.is_empty());
                assert!(config.excludes("ZEC") && config.excludes("zec"));
                assert!(!config.excludes("SOL"));
                let mut state = RegimeOverlayState::default();
                state.apply_evaluation("ZEC", None, off_evaluation(), None, T0);
                state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
                let holdings = vec![zec(3.0, 70.7), sol(0.8, 71.25)];

                let events = state.sync_exit_records(&holdings, &config, &limits(), T0);
                assert_eq!(events.len(), 1, "{events:?}");
                assert!(events[0].starts_with("SOL:"));
                assert!(state.assets["ZEC"].exit.is_none(), "no ZEC sleeve recorded");
                let actions = state.plan_actions(&holdings, &config, &limits());
                assert_eq!(actions.len(), 1);
                assert_eq!(actions[0].asset, "SOL", "only SOL is exited");
                assert!(
                    state
                        .plan_actions_at(&holdings, &config, &limits(), T0)
                        .iter()
                        .all(|action| action.asset != "ZEC")
                );
                // Still evaluated: the signal is kept for status and the buy gate.
                assert_eq!(state.signal_for("ZEC"), RegimeSignal::Off);
            }
        }
    }

    #[test]
    fn excluding_an_asset_drops_its_exit_record_and_stops_its_reentry() {
        let managed = enabled(RegimeOverlayMode::Live);
        let config = excluding(RegimeOverlayMode::Live, &["zec"]);
        let mut state = RegimeOverlayState::default();
        state.apply_evaluation("ZEC", None, off_evaluation(), None, T0);
        let held = [zec(3.0, 70.7)]; // $212.10
        state.sync_exit_records(&held, &managed, &limits(), T0);
        assert!(state.assets["ZEC"].exit.is_some());
        // One $25 exit went through before the owner excluded ZEC.
        state.record_execution("ZEC", OverlayActionKind::Exit, 25.0, 70.7, false, T0);
        let held = [zec(3.0 - 25.0 / 70.7, 70.7)];
        assert_eq!(
            state.plan_actions(&held, &managed, &limits())[0].stage,
            2,
            "a pending exit stage for ZEC"
        );

        // Excluded: the pending exit is gone at once, and the record is
        // dropped at the next sync, with a log line saying so.
        assert!(state.plan_actions(&held, &config, &limits()).is_empty());
        let events = state.sync_exit_records(&held, &config, &limits(), T0);
        assert_eq!(events.len(), 1);
        assert!(events[0].contains("ZEC: excluded from the overlay"));
        assert!(events[0].contains("exited $25.00"));
        assert!(state.assets["ZEC"].exit.is_none());
        assert_eq!(state.retry_after("ZEC"), None);

        // Back on: no re-entry towards the old sleeve, with or without a
        // record (a record from before the exclusion is never acted on).
        state.apply_evaluation("ZEC", None, on_evaluation(), None, T0 + DAY_SECONDS);
        assert!(state.plan_actions(&[], &config, &limits()).is_empty());
        state.assets.get_mut("ZEC").unwrap().exit = Some(RegimeExitRecord {
            mode: "live".into(),
            exchange: "binance".into(),
            pre_exit_value_usd: 212.1,
            ..RegimeExitRecord::default()
        });
        assert!(
            !state.plan_actions(&[], &managed, &limits()).is_empty(),
            "a managed ZEC would be re-bought"
        );
        assert!(state.plan_actions(&[], &config, &limits()).is_empty());
        assert!(
            state
                .venue_minimum_held_actions(&[], &config, &limits())
                .is_empty()
        );
        state.sync_exit_records(&[], &config, &limits(), T0);
        assert!(state.assets["ZEC"].exit.is_none());

        // Lifting the exclusion hands ZEC back: an `off` holding is then
        // recorded afresh from what is held at that time.
        state.apply_evaluation("ZEC", None, off_evaluation(), None, T0 + 2.0 * DAY_SECONDS);
        let events = state.sync_exit_records(&held, &managed, &limits(), T0);
        assert!(events[0].contains("recorded pre-exit sleeve"));
        let record = state.assets["ZEC"].exit.as_ref().unwrap();
        assert!((record.pre_exit_value_usd - (212.1 - 25.0)).abs() < 1e-6);
        assert_eq!(record.exit_orders, 0);
    }

    #[test]
    fn an_empty_or_unrelated_exclusion_list_changes_nothing() {
        let holdings = vec![zec(3.0, 70.7), sol(0.8, 71.25)];
        let run = |config: &RegimeOverlayConfig| {
            let mut state = RegimeOverlayState::default();
            state.apply_evaluation("ZEC", None, off_evaluation(), None, T0);
            state.apply_evaluation("SOL", None, off_evaluation(), None, T0);
            let events = state.sync_exit_records(&holdings, config, &limits(), T0);
            let actions = state.plan_actions(&holdings, config, &limits());
            (events, actions, state)
        };
        for mode in [RegimeOverlayMode::Paper, RegimeOverlayMode::Live] {
            let default = enabled(mode.clone());
            assert!(
                default.excluded_assets.is_empty(),
                "nothing excluded by default"
            );
            let baseline = run(&default);
            assert_eq!(baseline.1.len(), 2, "both holdings are exited");
            assert_eq!(run(&excluding(mode.clone(), &[])), baseline);
            assert_eq!(run(&excluding(mode.clone(), &["", "  "])), baseline);
            assert_eq!(run(&excluding(mode.clone(), &["DOGE"])), baseline);
        }
        // An omitted key parses as empty.
        let omitted: RegimeOverlayConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert!(omitted.excluded_assets.is_empty());
    }

    #[test]
    fn excluded_assets_config_is_normalised_and_fails_safe() {
        let mut parsed: RegimeOverlayConfig = serde_yaml::from_str(
            "enabled: true\nmode: live\nexcluded_assets: [zec, ' ZEC ', Btc, '', 1INCH]\n",
        )
        .unwrap();
        parsed.normalise();
        assert_eq!(parsed.excluded_assets, vec!["ZEC", "BTC", "1INCH"]);
        assert!(parsed.config_errors.is_empty());
        assert!(parsed.is_live(), "a valid list keeps the mode");

        // A pair, a symbol or an overlong code is refused and reported, and
        // the overlay drops to paper so it cannot sell the coin live.
        for bad in ["ZEC/USDT", "ZEC-USDT", "Z EC", &"A".repeat(33)] {
            let mut config = RegimeOverlayConfig {
                mode: RegimeOverlayMode::Live,
                excluded_assets: vec!["SOL".into(), bad.to_string()],
                ..RegimeOverlayConfig::default()
            };
            config.normalise();
            assert_eq!(config.excluded_assets, vec!["SOL"], "{bad}");
            assert_eq!(config.mode, RegimeOverlayMode::Paper, "{bad}");
            assert_eq!(config.config_errors.len(), 1);
            assert!(config.config_errors[0].starts_with("excluded_assets:"));
        }
        // The list is bounded.
        let mut long = RegimeOverlayConfig {
            mode: RegimeOverlayMode::Live,
            excluded_assets: (0..=MAX_EXCLUDED_ASSETS)
                .map(|index| format!("C{index}"))
                .collect(),
            ..RegimeOverlayConfig::default()
        };
        long.normalise();
        assert_eq!(long.excluded_assets.len(), MAX_EXCLUDED_ASSETS);
        assert_eq!(long.mode, RegimeOverlayMode::Paper);
        assert!(long.config_errors[0].contains(&format!("C{MAX_EXCLUDED_ASSETS}")));
    }

    #[test]
    fn the_runtime_exclusion_list_is_validated_strictly() {
        assert_eq!(
            validate_excluded_assets(&["zec".into(), "ZEC".into(), " sol ".into()]),
            Ok(vec!["ZEC".to_string(), "SOL".to_string()])
        );
        assert_eq!(validate_excluded_assets(&[]), Ok(Vec::new()));
        for bad in ["", "  ", "ZEC/USDT", "ZEC_1", "ZÉC", &"A".repeat(33)] {
            let error = validate_excluded_assets(&["SOL".into(), bad.to_string()]).unwrap_err();
            assert!(error.contains("is not a base-asset code"), "{bad}: {error}");
        }
        let too_many = (0..=MAX_EXCLUDED_ASSETS)
            .map(|index| format!("C{index}"))
            .collect::<Vec<_>>();
        assert!(
            validate_excluded_assets(&too_many)
                .unwrap_err()
                .contains("at most 64")
        );
        assert_eq!(
            validate_excluded_assets(&too_many[..MAX_EXCLUDED_ASSETS])
                .unwrap()
                .len(),
            MAX_EXCLUDED_ASSETS
        );
    }
}
