//! The holdings Gail works with when OctoBot does not tell all of them.
//!
//! OctoBot can fail to answer, leave out a venue it has not loaded yet, or
//! give no prices. What a reading misses must not look as if it were not held,
//! because the limits of a purchase are worked out from the holdings:
//!
//! * After a failed reading the last known holdings stay, marked as old.
//! * What was last known on a venue that a reading misses counts in the limits,
//!   and a coin held there is not bought anywhere. Sales, cash and values use
//!   the venues that answered.
//! * After a restart nothing is bought until every configured venue was read
//!   once.
//! * A coin without a value keeps its last known price. If no coin has a
//!   value, every coin counts as a position.
//!
//! A purchase is planned minutes before it is ordered. Right before the order
//! the holdings are read again, and [`purchase_now`] applies every limit that
//! came from the holdings once more:
//!
//! | Purchase                   | Limit               | Decided in                         |
//! |----------------------------|---------------------|------------------------------------|
//! | advised, or its shadow     | number of positions | `DecisionEngine::decide_market`    |
//! | reviewed                   | number of positions | `DecisionEngine::decide_market`    |
//! | reviewed                   | not held yet        | `is_discovery_candidate`           |
//! | sized by quant             | number of positions | `DecisionEngine::decide_market`    |
//! | sized by quant             | its size            | `quant::evaluate_universe`         |
//! | the trend rule's           | its size            | `RegimeOverlayState::plan_actions` |
//! | all, an operator's as well | unknown venues      | [`HoldingsGaps::purchase_block`]   |
//!
//! The maker grid and the BGB fee float order from their own loops and do not
//! come through here.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use super::octobot::{CurrencyBalance, normalize_exchange_name};
use super::state::is_cash_asset;
use super::*;

/// What a reading of the holdings misses.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HoldingsGaps {
    /// The last attempt to read them failed. They are from `read_at`, or not
    /// known at all.
    pub old: bool,
    pub read_at: Option<f64>,
    /// Why OctoBot could not read them from the exchanges when it was last
    /// asked to. It goes on listing the amounts it had, of every venue.
    pub not_refreshed: Option<String>,
    /// OctoBot gave no coin a value.
    pub without_values: bool,
    /// Venues the reading does not list, as they were last read.
    pub missing_venues: BTreeMap<String, MissingVenue>,
    /// Configured venues that were not read since the start.
    pub unread_venues: BTreeSet<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MissingVenue {
    pub read_at: f64,
    pub currencies: HashMap<String, CurrencyBalance>,
}

/// The same for the trading status, without amounts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HoldingsStatus {
    pub read_at: Option<f64>,
    pub old: bool,
    /// Why OctoBot could not read them from the exchanges, if it could not.
    pub not_refreshed: Option<String>,
    pub without_values: bool,
    /// Venues that are not listed, with the time they were last read. `None`:
    /// not since the start, so nothing is bought.
    pub venues_not_listed: BTreeMap<String, Option<f64>>,
}

impl HoldingsGaps {
    /// Holdings that could not be read, with nothing known from before.
    fn unknown() -> Self {
        Self {
            old: true,
            ..Self::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.mark().is_none()
    }

    /// The amounts are not from now.
    pub(super) fn is_old(&self) -> bool {
        self.old || self.not_refreshed.is_some()
    }

    /// For records that rest on these holdings, so that a later analysis can
    /// leave them out. `None` for a complete new reading.
    pub fn mark(&self) -> Option<String> {
        let unlisted = !self.missing_venues.is_empty() || !self.unread_venues.is_empty();
        let marks: Vec<_> = [
            (self.is_old(), "old"),
            (unlisted, "venue_missing"),
            (self.without_values, "without_values"),
        ]
        .into_iter()
        .filter_map(|(set, name)| set.then_some(name))
        .collect();
        (!marks.is_empty()).then(|| marks.join(","))
    }

    /// Why no purchase of `asset` may go out anywhere now.
    pub(super) fn purchase_block(&self, asset: &str) -> Option<String> {
        if !self.unread_venues.is_empty() {
            let venues: Vec<_> = self.unread_venues.iter().cloned().collect();
            return Some(format!(
                "the holdings on {} were not read since the start",
                venues.join(", ")
            ));
        }
        self.missing_venues
            .iter()
            .find(|(_, venue)| amount(&venue.currencies, asset) > 0.0)
            .map(|(name, _)| {
                format!("{asset} was held on {name}, and OctoBot does not list that venue now")
            })
    }

    /// What an advisor should know about the list of holdings.
    pub(super) fn prompt_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if self.old {
            lines.push(match self.read_at {
                Some(at) => format!(
                    "These holdings are old: they could not be read now and are from {}.",
                    utc(at)
                ),
                None => "The holdings could not be read and are not known.".to_string(),
            });
        } else if self.not_refreshed.is_some() {
            let since = self
                .read_at
                .map(|at| format!(" They are from {}.", utc(at)));
            lines.push(format!(
                "These holdings are old: OctoBot could not read them from the exchanges now.{}",
                since.unwrap_or_default()
            ));
        }
        if self.without_values {
            lines.push("No current values: they use earlier prices or are missing.".to_string());
        }
        for (name, venue) in &self.missing_venues {
            let mut coins: Vec<_> = held(&venue.currencies)
                .map(|(asset, _)| advisor::plain_name(&asset))
                .collect();
            coins.sort();
            lines.push(format!(
                "Not listed below: the holdings on {}, last read {}: {}",
                advisor::plain_name(name),
                utc(venue.read_at),
                if coins.is_empty() {
                    "none".to_string()
                } else {
                    coins.join(", ")
                }
            ));
        }
        for name in &self.unread_venues {
            lines.push(format!(
                "Not listed below: the holdings on {}, not known.",
                advisor::plain_name(name)
            ));
        }
        lines
    }
}

pub(super) fn utc(at: f64) -> String {
    crate::model_rotation::format_unix_rfc3339(at.max(0.0) as u64)
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite() && *value > 0.0)
}

fn balance<'a>(
    currencies: &'a HashMap<String, CurrencyBalance>,
    asset: &str,
) -> Option<&'a CurrencyBalance> {
    currencies
        .iter()
        .find(|(name, _)| name.trim().eq_ignore_ascii_case(asset.trim()))
        .map(|(_, balance)| balance)
}

fn amount(currencies: &HashMap<String, CurrencyBalance>, asset: &str) -> f64 {
    balance(currencies, asset)
        .and_then(|balance| positive(Some(balance.total)))
        .unwrap_or(0.0)
}

/// The coins held, cash left out.
fn held(
    currencies: &HashMap<String, CurrencyBalance>,
) -> impl Iterator<Item = (String, &CurrencyBalance)> + Clone {
    currencies
        .iter()
        .filter(|(asset, balance)| !is_cash_asset(asset) && positive(Some(balance.total)).is_some())
        .map(|(asset, balance)| (asset.trim().to_ascii_uppercase(), balance))
}

impl OctobotPortfolio {
    /// Coins that are economically held, on the venues that are not listed as
    /// well. A coin without a value is taken for unvalued dust, unless no coin
    /// has a value: then they are missing.
    pub fn open_positions(&self) -> BTreeSet<String> {
        let missing = self.gaps.missing_venues.values();
        let coins = held(&self.currencies)
            .chain(missing.flat_map(|venue| held(&venue.currencies)))
            .collect::<Vec<_>>();
        let no_values = coins
            .iter()
            .all(|(_, balance)| positive(balance.value_usd).is_none());
        coins
            .into_iter()
            .filter(|(_, balance)| {
                no_values || positive(balance.value_usd).is_some_and(|value| value > 0.01)
            })
            .map(|(asset, _)| asset)
            .collect()
    }

    /// The price behind the coin's value.
    fn price(&self, asset: &str) -> Option<f64> {
        let missing = self.gaps.missing_venues.values();
        std::iter::once(&self.currencies)
            .chain(missing.map(|venue| &venue.currencies))
            .filter_map(|currencies| balance(currencies, asset))
            .find_map(|balance| Some(positive(balance.value_usd)? / positive(Some(balance.total))?))
    }

    /// The venue as it was last read.
    fn venue(&self, name: &str) -> Option<MissingVenue> {
        if let Some(venue) = self.gaps.missing_venues.get(name) {
            return Some(venue.clone());
        }
        let (_, currencies) = self
            .exchange_currencies
            .iter()
            .find(|(listed, _)| listed.eq_ignore_ascii_case(name))?;
        let mut currencies = currencies.clone();
        for (asset, balance) in &mut currencies {
            balance.value_usd = positive(balance.value_usd)
                .or_else(|| self.price(asset).map(|price| balance.total * price));
        }
        Some(MissingVenue {
            read_at: self.gaps.read_at.unwrap_or_else(now_ts),
            currencies,
        })
    }

    /// Fill in what this reading misses and `last` still knew. `venues` are
    /// those it should list.
    fn completed(mut self, last: Option<&Self>, venues: &BTreeSet<String>) -> Self {
        let without_values = {
            let mut coins = held(&self.currencies).peekable();
            coins.peek().is_some()
                && coins.all(|(_, balance)| positive(balance.value_usd).is_none())
        };
        for (asset, balance) in &mut self.currencies {
            if positive(Some(balance.total)).is_some() && positive(balance.value_usd).is_none() {
                let price = last.and_then(|last| last.price(asset));
                balance.value_usd = price
                    .map(|price| balance.total * price)
                    .or(balance.value_usd);
            }
        }
        let mut gaps = HoldingsGaps {
            read_at: Some(now_ts()),
            without_values,
            ..HoldingsGaps::default()
        };
        for name in venues {
            let mut listed = self.exchange_currencies.keys();
            if listed.any(|venue| venue.eq_ignore_ascii_case(name)) {
                continue;
            }
            match last.and_then(|last| last.venue(name)) {
                Some(venue) => {
                    gaps.missing_venues.insert(name.clone(), venue);
                }
                None => {
                    gaps.unread_venues.insert(name.clone());
                }
            }
        }
        self.gaps = gaps;
        self
    }
}

impl TradingState {
    /// Keep a new reading as the current holdings.
    ///
    /// It should list the configured venues (`target_exchanges`). If none are
    /// configured, these are the venues that were read before, which the state
    /// file remembers.
    fn holdings_read(
        &mut self,
        mut read: OctobotPortfolio,
        config: &TradingConfig,
    ) -> OctobotPortfolio {
        // Without any amount, not even cash, a venue was not read.
        read.exchange_currencies.retain(|_, currencies| {
            let mut balances = currencies.values();
            balances.any(|balance| positive(Some(balance.total)).is_some())
        });
        let configured: BTreeSet<String> = self
            .config_overrides
            .as_ref()
            .and_then(|overrides| overrides.target_exchanges.as_ref())
            .unwrap_or(&config.target_exchanges)
            .iter()
            .filter_map(|name| normalize_exchange_name(name))
            .collect();
        self.venues_read.extend(
            read.exchange_currencies
                .keys()
                .map(|name| name.to_ascii_lowercase()),
        );
        if !configured.is_empty() {
            self.venues_read.retain(|name| configured.contains(name));
        }
        let venues = if configured.is_empty() {
            &self.venues_read
        } else {
            &configured
        };
        let last = self.current_portfolio.as_ref();
        let mut read = read.completed(last, venues);
        if self.holdings_not_refreshed.is_some() {
            read.gaps.not_refreshed = self.holdings_not_refreshed.clone();
            read.gaps.read_at = last.and_then(|last| last.gaps.read_at);
        }
        self.current_portfolio = Some(read.clone());
        read
    }

    pub(super) fn holdings_status(&self) -> HoldingsStatus {
        let Some(portfolio) = &self.current_portfolio else {
            return HoldingsStatus::default();
        };
        let gaps = &portfolio.gaps;
        let missing = gaps.missing_venues.iter();
        let unread = gaps.unread_venues.iter();
        HoldingsStatus {
            read_at: gaps.read_at,
            old: gaps.is_old(),
            not_refreshed: gaps.not_refreshed.clone(),
            without_values: gaps.without_values,
            venues_not_listed: missing
                .map(|(name, venue)| (name.clone(), Some(venue.read_at)))
                .chain(unread.map(|name| (name.clone(), None)))
                .collect(),
        }
    }

    /// One warning for each venue the holdings miss.
    fn warn_of_missing_venues(&mut self) {
        for (name, read_at) in self.holdings_status().venues_not_listed {
            let message = match read_at {
                Some(at) => format!(
                    "OctoBot does not list {name}: its holdings of {} still count, and no coin held there is bought",
                    utc(at)
                ),
                None => format!(
                    "OctoBot has not listed {name} since the start: nothing is bought until its holdings were read"
                ),
            };
            self.log_skip(
                "warn",
                "holdings",
                message,
                json!({ "exchange": name, "last_read_at": read_at }),
            );
        }
    }
}

/// Have OctoBot read the holdings from the exchanges. If one venue fails, it
/// goes on listing the old amounts of all of them and does not say so. The
/// readings that follow are marked for that until a refresh ends well.
pub(super) async fn refresh(
    octobot: &OctobotClient,
    state: &SharedTradingState,
) -> Result<(), String> {
    let result = octobot.refresh_portfolio().await;
    let mut current = state.0.lock().await;
    let failure = result.clone().err();
    if failure.is_some()
        && let Some(portfolio) = current.current_portfolio.as_mut()
    {
        portfolio.gaps.not_refreshed = failure.clone();
    }
    current.holdings_not_refreshed = failure;
    result
}

/// Two marks ([`HoldingsGaps::mark`]) as one.
pub(super) fn both_marks(one: Option<&str>, other: Option<&str>) -> Option<String> {
    let marks = one.into_iter().chain(other);
    let names: BTreeSet<_> = marks.flat_map(|mark| mark.split(',')).collect();
    let names: Vec<_> = names.into_iter().collect();
    (!names.is_empty()).then(|| names.join(","))
}

/// Read the holdings and keep them. On an error the last known ones stay and
/// are marked as old. Every reading that Gail plans or checks an order on
/// comes through here.
pub(super) async fn read(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    config: &TradingConfig,
) -> Result<OctobotPortfolio, String> {
    let reading = octobot.get_portfolio().await;
    let mut current = state.0.lock().await;
    match reading {
        Ok(portfolio) => Ok(current.holdings_read(portfolio, config)),
        Err(error) => {
            if let Some(portfolio) = current.current_portfolio.as_mut() {
                portfolio.gaps.old = true;
            }
            Err(error)
        }
    }
}

/// The holdings an evaluation works with: a new reading, or the last known
/// ones if it failed. Warns once about whatever is missing.
pub(super) async fn read_for_evaluation(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    config: &TradingConfig,
) -> OctobotPortfolio {
    let reading = read(octobot, state, config).await;
    let mut current = state.0.lock().await;
    let portfolio = match reading {
        Ok(portfolio) => portfolio,
        Err(error) => {
            warn!("trading: portfolio fetch failed: {}", error);
            current.log_warn("eval", format!("Portfolio fetch failed: {error}"));
            current
                .current_portfolio
                .clone()
                .unwrap_or_else(|| OctobotPortfolio {
                    gaps: HoldingsGaps::unknown(),
                    ..OctobotPortfolio::default()
                })
        }
    };
    if let Some(error) = &portfolio.gaps.not_refreshed {
        current.log_skip(
            "warn",
            "holdings",
            format!(
                "OctoBot could not read the holdings from the exchanges and lists old ones: {error}"
            ),
            json!({ "last_read_at": portfolio.gaps.read_at }),
        );
    }
    current.warn_of_missing_venues();
    portfolio
}

/// How much of a purchase of `amount_usd` may still go out by `holdings`, which
/// were read just now, or why none of it may. `floor_usd`: less is dust.
pub(super) fn purchase_now(
    state: &TradingState,
    config: &TradingConfig,
    decision: &TradeDecision,
    holdings: &OctobotPortfolio,
    amount_usd: f64,
    floor_usd: f64,
) -> Result<f64, String> {
    let asset = symbol_base_asset(&decision.symbol)
        .unwrap_or_default()
        .to_ascii_uppercase();
    if let Some(reason) = holdings.gaps.purchase_block(&asset) {
        return Err(reason);
    }
    if decision.override_applied {
        return Ok(amount_usd);
    }
    if decision.regime_overlay.is_some() {
        let wanted = regime_overlay::reentry_usd_now(state, config, decision, holdings, &asset);
        return if wanted > 0.0 {
            Ok(amount_usd.min(wanted))
        } else {
            Err(format!("the trend rule wants no more {asset} now"))
        };
    }
    let price = positive(decision.reference_price);
    let mut positions = holdings.open_positions();
    if let Some(balance) = balance(&holdings.currencies, &asset)
        .filter(|balance| positive(Some(balance.total)).is_some())
        .filter(|balance| positive(balance.value_usd).is_none())
        && price.is_none_or(|price| balance.total * price > 0.01)
    {
        // Held, although OctoBot gives this coin no value.
        positions.insert(asset.clone());
    }
    let limit = decision::max_open_positions(state, config);
    if positions.len() >= limit {
        return Err(format!(
            "max open positions reached ({}/{limit})",
            positions.len()
        ));
    }
    if decision.reviewed {
        let market = MarketSnapshot {
            symbol: decision.symbol.clone(),
            price: price.unwrap_or_default(),
            ..MarketSnapshot::default()
        };
        if held_beyond_dust(&market, holdings, floor_usd) {
            return Err(format!("{asset} is held already"));
        }
    }
    if decision
        .sized_on_holding
        .is_some_and(|before| amount(&holdings.currencies, &asset) > before)
    {
        return Err(format!(
            "more {asset} is held than when its size was worked out"
        ));
    }
    Ok(amount_usd)
}

/// How much of the coin is held, for a size that depends on it.
pub(super) fn held_amount(holdings: Option<&OctobotPortfolio>, symbol: &str) -> f64 {
    symbol_base_asset(symbol)
        .zip(holdings)
        .map_or(0.0, |(asset, holdings)| amount(&holdings.currencies, asset))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coin(total: f64, value_usd: Option<f64>) -> CurrencyBalance {
        CurrencyBalance {
            free: total,
            locked: 0.0,
            total,
            value_usd,
        }
    }

    /// (venue, coin, amount, value).
    fn reading(entries: &[(&str, &str, f64, Option<f64>)]) -> OctobotPortfolio {
        let mut portfolio = OctobotPortfolio::default();
        for (venue, asset, total, value_usd) in entries {
            let all = portfolio.currencies.entry(asset.to_string()).or_default();
            all.free += total;
            all.total += total;
            all.value_usd = value_usd.map(|value| all.value_usd.unwrap_or(0.0) + value);
            let venue = portfolio.exchange_currencies.entry(venue.to_string());
            venue
                .or_default()
                .insert(asset.to_string(), coin(*total, None));
        }
        portfolio
    }

    fn venues(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn a_missing_venue_keeps_what_was_last_known() {
        let both = venues(&["near", "far"]);
        let first = reading(&[
            ("near", "AAA", 1.0, Some(10.0)),
            ("far", "AAA", 3.0, Some(30.0)),
            ("far", "BBB", 2.0, Some(8.0)),
            ("far", "USDT", 5.0, Some(5.0)),
        ])
        .completed(None, &both);
        assert_eq!(first.gaps.mark(), None);
        assert!(first.gaps.is_empty() && first.gaps.read_at.is_some());

        let near = || reading(&[("near", "AAA", 1.0, Some(20.0))]);
        let second = near().completed(Some(&first), &both);
        // And again, from the second reading.
        let third = near().completed(Some(&second), &both);
        for (reading, since) in [(&second, &first), (&third, &first)] {
            let far = &reading.gaps.missing_venues["far"];
            assert_eq!(Some(far.read_at), since.gaps.read_at);
            assert_eq!(far.currencies["AAA"].total, 3.0);
            assert_eq!(far.currencies["AAA"].value_usd, Some(30.0));
            assert_eq!(far.currencies["BBB"].value_usd, Some(8.0));
            assert_eq!(reading.gaps.mark().as_deref(), Some("venue_missing"));
            assert_eq!(reading.open_positions(), venues(&["AAA", "BBB"]));
            // What can be sold or spent is only what the venue near has.
            assert_eq!(reading.currencies["AAA"].total, 1.0);
            assert!(!reading.currencies.contains_key("BBB"));
            assert!(reading.gaps.purchase_block("aaa").is_some());
            assert!(reading.gaps.purchase_block("BBB").is_some());
            assert_eq!(reading.gaps.purchase_block("CCC"), None);
            let lines = reading.gaps.prompt_lines();
            assert!(lines[0].starts_with("Not listed below: the holdings on far, last read"));
            assert!(lines[0].ends_with(": AAA, BBB"), "{lines:?}");
        }
        // No longer configured: forgotten.
        let without = near().completed(Some(&second), &venues(&["near"]));
        assert!(without.gaps.is_empty());
        // Never read: nothing may be bought.
        let unread = near().completed(None, &both);
        assert_eq!(unread.gaps.unread_venues, venues(&["far"]));
        assert!(unread.gaps.purchase_block("CCC").is_some());
    }

    /// Only cash is an amount as well. A venue that never had any is not
    /// expected either.
    #[test]
    fn a_venue_without_any_amount_is_not_listed() {
        let mut state = TradingState::new(10, 10);
        let mut config = TradingConfig::default();
        let far = |coins: f64, cash: f64| {
            reading(&[
                ("near", "USDT", 5.0, Some(5.0)),
                ("far", "AAA", coins, Some(coins * 10.0)),
                ("far", "USDT", cash, Some(cash)),
            ])
        };
        let never = state.holdings_read(far(0.0, 0.0), &config);
        assert_eq!(never.gaps.mark(), None);
        assert_eq!(state.venues_read, venues(&["near"]));

        for (coins, cash) in [(3.0, 1.0), (0.0, 31.0)] {
            let listed = state.holdings_read(far(coins, cash), &config);
            assert_eq!(listed.gaps.mark(), None);
        }
        let empty = state.holdings_read(far(0.0, 0.0), &config);
        assert_eq!(empty.gaps.mark().as_deref(), Some("venue_missing"));
        let last = &empty.gaps.missing_venues["far"].currencies;
        assert_eq!(last["USDT"].total, 31.0);

        // The account was emptied for good: no longer configured.
        config.target_exchanges = vec!["near".to_string()];
        let without = state.holdings_read(far(0.0, 0.0), &config);
        assert_eq!(without.gaps.mark(), None);
    }

    #[test]
    fn two_marks_become_one() {
        let marks = [None, Some("old"), Some("venue_missing,without_values")];
        let both: Vec<_> = marks
            .iter()
            .flat_map(|one| marks.map(|other| both_marks(*one, other)))
            .collect();
        let all = Some("old,venue_missing,without_values");
        let [none, old, two] = marks;
        assert_eq!(
            both.iter().map(Option::as_deref).collect::<Vec<_>>(),
            [none, old, two, old, old, all, two, all, two]
        );
    }

    #[test]
    fn a_coin_keeps_its_last_price_and_dust_stays_dust() {
        let near = venues(&["near"]);
        let first = reading(&[
            ("near", "AAA", 2.0, Some(20.0)),
            ("near", "DUST", 5.0, None),
        ])
        .completed(None, &near);
        assert_eq!(first.open_positions(), venues(&["AAA"]));
        assert!(first.gaps.is_empty(), "one coin without a price is normal");

        let second = reading(&[("near", "AAA", 3.0, Some(0.0)), ("near", "DUST", 5.0, None)])
            .completed(Some(&first), &near);
        assert_eq!(second.currencies["AAA"].value_usd, Some(30.0));
        assert_eq!(second.currencies["DUST"].value_usd, None);
        assert_eq!(second.open_positions(), venues(&["AAA"]));
        assert_eq!(second.gaps.mark().as_deref(), Some("without_values"));

        // No price from before either: each coin counts.
        let blind = reading(&[
            ("near", "AAA", 3.0, None),
            ("near", "DUST", 5.0, None),
            ("near", "USDT", 9.0, Some(9.0)),
        ])
        .completed(None, &near);
        assert_eq!(blind.open_positions(), venues(&["AAA", "DUST"]));
        // Cash alone misses nothing.
        let cash = reading(&[("near", "USDT", 9.0, None)]).completed(None, &near);
        assert!(cash.gaps.is_empty() && cash.open_positions().is_empty());
    }

    /// Quant sizes a purchase by what is already held.
    #[test]
    fn a_size_that_depends_on_the_holding_is_dropped_when_that_grew() {
        let state = TradingState::new(10, 10);
        let config = TradingConfig::default();
        let decision = TradeDecision {
            action: TradeAction::Buy,
            exchange: "near".to_string(),
            symbol: "AAA/USDT".to_string(),
            reference_price: Some(10.0),
            sized_on_holding: Some(1.0),
            ..TradeDecision::hold("")
        };
        let now = |total: f64| {
            let holdings = reading(&[("near", "AAA", total, Some(total * 10.0))]);
            purchase_now(&state, &config, &decision, &holdings, 5.0, 1.0)
        };
        assert_eq!(now(1.0), Ok(5.0));
        assert_eq!(now(0.5), Ok(5.0));
        assert!(now(1.5).unwrap_err().contains("more AAA is held"));
        assert_eq!(
            held_amount(Some(&reading(&[("near", "AAA", 1.0, None)])), "aaa/USDT"),
            1.0
        );
        assert_eq!(held_amount(None, "AAA/USDT"), 0.0);
    }

    /// An ordinary reading looks as before in the API.
    #[test]
    fn a_complete_reading_adds_nothing_to_the_json() {
        let full = reading(&[("near", "AAA", 1.0, Some(10.0))]).completed(None, &venues(&["near"]));
        assert!(json!(full).get("gaps").is_none());
        let old: OctobotPortfolio = serde_json::from_value(json!(full)).unwrap();
        assert!(old.gaps.is_empty());
    }
}
