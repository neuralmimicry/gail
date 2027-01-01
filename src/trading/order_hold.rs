//! No order before the holdings show what the last one did.
//!
//! An order planned on holdings that miss an earlier order may sell or buy the
//! same thing twice. So after an order request further orders wait:
//!
//! * After a clear answer (accepted with an order id, or proven not created)
//!   only orders of the same coin on the same venue wait.
//! * After any other one (a timeout, an error, no id) every order on the venue
//!   waits, because OctoBot itself is in doubt.
//!
//! They wait until OctoBot has read the holdings from the exchanges again at
//! the start of a later cycle and either the coin's holding has moved the way
//! the order would move it, or a second such reading, a full cycle later, shows
//! no change; and no market order of that coin is open there. An order planned
//! on holdings from before that reading waits as well. What waits is planned
//! anew in the next cycle.
//!
//! After an unclear answer the orders of other coins that waited go first. A
//! coin that the venue refuses every time would otherwise be tried again as
//! soon as its wait ends, and keep the others waiting for ever.
//!
//! The rule only holds orders back. It lives in memory: after a restart every
//! order waits for one new reading.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::octobot::OctobotOrder;
use super::*;

/// Cycles in which an order that waited can go before the one it waited for.
/// Two, because a review of the trend rule may run only every second cycle.
const TURNS: u32 = 2;

/// Refusals in a row after which one line says so. SPECULATIVE: an operating
/// choice, not a measured value. It only decides when the line appears.
const REFUSALS: u32 = 3;

/// The last order request for one coin on one venue.
#[derive(Debug)]
struct OrderRequest {
    side: String,
    /// Whether it was created is not known, or not known yet.
    unclear: bool,
    since: f64,
    /// The coin's holding on the venue just before, if it was known.
    held_before: Option<f64>,
    /// Orders of the coin that were open on the venue before. None of them can
    /// be the one requested, whatever its type.
    open_before: BTreeSet<String>,
    /// New readings of this venue since.
    readings: u32,
    /// Why no reading settles it yet.
    open_point: String,
    /// The reading that shows what the request did.
    settled_by: Option<u64>,
    /// The other coins whose orders waited for this request and had no turn
    /// since, with the cycles in which they could go.
    held_up: BTreeMap<String, u32>,
}

#[derive(Debug, Default)]
pub struct OrderHold {
    /// Number of the last new reading, counted from 1.
    reading: u64,
    /// The first reading any order may be planned on.
    first: u64,
    restarted_at: f64,
    /// By venue in lower case and coin in upper case.
    requests: BTreeMap<(String, String), OrderRequest>,
    /// Sales of the trend rule that wait now.
    trend_sales: BTreeSet<(String, String)>,
    /// Why the last attempt to read the holdings failed.
    failure: Option<String>,
    /// Orders that were refused, in a row, by venue, coin and side: how many
    /// and since when. An accepted order of the same kind ends the row.
    refusals: BTreeMap<(String, String, String), (u32, f64)>,
}

/// Orders that wait, for the trading status and the log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaitingOrders {
    /// `None` after a restart: every venue.
    pub exchange: Option<String>,
    /// The coin of the last order there.
    pub coin: Option<String>,
    /// Orders of every coin wait, not only of `coin`.
    pub every_coin: bool,
    pub since: f64,
    pub reason: String,
    /// Sales the trend rule wants now and that wait here.
    pub trend_sales: Vec<String>,
}

impl WaitingOrders {
    fn line(&self) -> String {
        let what = match (&self.exchange, &self.coin) {
            (Some(exchange), Some(coin)) if self.every_coin => {
                format!("Every order on {exchange} waits (last order: {coin})")
            }
            (Some(exchange), Some(coin)) => format!("Orders of {coin} on {exchange} wait"),
            _ => "Every order waits".to_string(),
        };
        let since = crate::model_rotation::format_unix_rfc3339(self.since.max(0.0) as u64);
        let mut line = format!("{what} since {since}: {}", self.reason);
        if !self.trend_sales.is_empty() {
            line.push_str(&format!(
                "; the trend rule's sale of {} is among them",
                self.trend_sales.join(", ")
            ));
        }
        line
    }
}

fn key(exchange: &str, symbol: &str) -> (String, String) {
    (
        exchange.trim().to_ascii_lowercase(),
        symbol_base_asset(symbol)
            .unwrap_or(symbol)
            .to_ascii_uppercase(),
    )
}

impl OrderHold {
    /// What was ordered just before a restart is not known.
    pub(super) fn after_restart() -> Self {
        Self {
            first: 1,
            restarted_at: now_ts(),
            ..Self::default()
        }
    }

    /// The reading that an order planned now is based on.
    pub(super) fn reading(&self) -> u64 {
        self.reading
    }

    /// An order request is about to be sent. Until it is answered it counts as
    /// unclear. `open_orders`: as they were last listed.
    pub(super) fn requested(
        &mut self,
        exchange: &str,
        symbol: &str,
        side: &str,
        holdings: Option<&OctobotPortfolio>,
        open_orders: &[OctobotOrder],
    ) {
        let key = key(exchange, symbol);
        let request = OrderRequest {
            side: side.to_string(),
            unclear: true,
            since: now_ts(),
            // An old amount would seem to move with the next reading.
            held_before: holdings
                .filter(|holdings| !holdings.gaps.is_old())
                .and_then(|holdings| held(holdings, &key)),
            open_before: open_orders
                .iter()
                .filter(|order| self::key(&order.exchange, &order.symbol) == key)
                .map(|order| order.id.clone())
                .collect(),
            readings: 0,
            open_point: "the holdings were not read again yet".to_string(),
            settled_by: None,
            held_up: BTreeMap::new(),
        };
        self.requests.insert(key, request);
    }

    /// The request was accepted with an order id, or it was refused and no
    /// order exists. Returns a line for the log when the same order has been
    /// refused [`REFUSALS`] times in a row.
    pub(super) fn answered(
        &mut self,
        exchange: &str,
        symbol: &str,
        refused: Option<&str>,
    ) -> Option<String> {
        let key = key(exchange, symbol);
        let request = self.requests.get_mut(&key)?;
        request.unclear = false;
        let side = request.side.clone();
        let (venue, coin) = key;
        let row = (venue.clone(), coin.clone(), side.clone());
        let Some(reason) = refused else {
            self.refusals.remove(&row);
            return None;
        };
        let (count, since) = self.refusals.entry(row).or_insert((0, request.since));
        *count += 1;
        (*count == REFUSALS).then(|| {
            let since = crate::model_rotation::format_unix_rfc3339(since.max(0.0) as u64);
            format!(
                "Every {side} order of {coin} on {venue} has been refused since {since}, {count} in a row. The last reason: {reason}"
            )
        })
    }

    /// Why an order planned on reading `planned_on` must wait. `trend_sale`:
    /// it is a sale of the trend rule, which is named while it waits.
    pub(super) fn check(
        &mut self,
        exchange: &str,
        symbol: &str,
        planned_on: u64,
        trend_sale: bool,
    ) -> Option<String> {
        let key = key(exchange, symbol);
        let reason = self.reason(&key, planned_on);
        let (venue, coin) = &key;
        let waits_for_itself = self.requests.get(&key).is_some_and(OrderRequest::waits);
        for ((exchange, ordered), request) in &mut self.requests {
            if exchange != venue || ordered == coin || !(request.unclear && request.waits()) {
                continue;
            }
            if reason.is_none() {
                request.held_up.remove(coin);
            } else if !waits_for_itself {
                request.held_up.insert(coin.clone(), 0);
            }
        }
        if reason.is_some() && trend_sale {
            self.trend_sales.insert(key);
        }
        reason
    }

    fn reason(&self, (exchange, coin): &(String, String), planned_on: u64) -> Option<String> {
        if self.reading < self.first {
            return Some("the holdings were not read since the restart".to_string());
        }
        let mut first = self.first;
        for ((venue, ordered), request) in &self.requests {
            if venue != exchange || !(request.unclear || ordered == coin) {
                continue;
            }
            match request.settled_by {
                Some(_) if ordered == coin && request.waits() => {
                    return Some(request.reason(ordered));
                }
                Some(reading) => first = first.max(reading),
                None => return Some(request.reason(ordered)),
            }
        }
        (planned_on < first)
            .then(|| "it was planned before the holdings were read again".to_string())
    }

    /// Everything that waits now, whatever it was planned on.
    pub fn waiting(&self) -> Vec<WaitingOrders> {
        let trend_sales = |wanted: &dyn Fn(&(String, String)) -> bool| {
            let sales = self.trend_sales.iter().filter(|sale| wanted(*sale));
            sales.map(|(_, coin)| coin.clone()).collect::<Vec<_>>()
        };
        if self.reading < self.first {
            return vec![WaitingOrders {
                exchange: None,
                coin: None,
                every_coin: true,
                since: self.restarted_at,
                reason: match &self.failure {
                    Some(error) => format!("the holdings could not be read since then: {error}"),
                    None => "the holdings were not read since the restart".to_string(),
                },
                trend_sales: trend_sales(&|_| true),
            }];
        }
        self.requests
            .iter()
            .filter(|(_, request)| request.waits())
            .map(|((exchange, coin), request)| WaitingOrders {
                exchange: Some(exchange.clone()),
                coin: Some(coin.clone()),
                every_coin: request.holds_the_venue(),
                since: request.since,
                reason: request.reason(coin),
                trend_sales: trend_sales(&|(venue, sold)| {
                    venue == exchange && (request.holds_the_venue() || sold == coin)
                }),
            })
            .collect()
    }

    /// The holdings were read from the exchanges again, then the open orders.
    fn read(&mut self, holdings: &OctobotPortfolio, open_orders: &[OctobotOrder]) {
        self.reading += 1;
        self.failure = None;
        let held_venues: BTreeSet<String> = self
            .requests
            .iter()
            .filter(|(_, request)| request.holds_the_venue())
            .map(|((exchange, _), _)| exchange.clone())
            .collect();
        for (key, request) in &mut self.requests {
            if request.settled_by.is_some() {
                // In the cycle that ends here they could go.
                if !held_venues.contains(&key.0) {
                    request.held_up.retain(|_, turns| {
                        *turns += 1;
                        *turns < TURNS
                    });
                }
                continue;
            }
            let Some(now) = held(holdings, key) else {
                request.open_point = "the new holdings do not list the venue".to_string();
                continue;
            };
            request.readings += 1;
            let moved = request.held_before.is_some_and(|before| {
                if request.side == "buy" {
                    now > before
                } else {
                    now < before
                }
            });
            let open = open_orders.iter().any(|order| {
                self::key(&order.exchange, &order.symbol) == *key
                    && !rests(&order.order_type)
                    && !request.open_before.contains(&order.id)
            });
            if open {
                request.open_point = "a market order of the coin is still open".to_string();
            } else if moved || request.readings >= 2 {
                request.settled_by = Some(self.reading);
            } else {
                request.open_point = "the new holdings do not show it yet".to_string();
            }
        }
        let mut trend_sales = std::mem::take(&mut self.trend_sales);
        trend_sales.retain(|sale| self.reason(sale, self.reading).is_some());
        self.trend_sales = trend_sales;
    }

    fn not_read(&mut self, error: String) {
        for request in self.requests.values_mut() {
            request.open_point = format!("the holdings could not be read again: {error}");
        }
        self.failure = Some(error);
    }
}

impl OrderRequest {
    /// Orders of its own coin wait.
    fn waits(&self) -> bool {
        self.settled_by.is_none() || !self.held_up.is_empty()
    }

    /// Orders of every coin wait.
    fn holds_the_venue(&self) -> bool {
        self.unclear && self.settled_by.is_none()
    }

    fn reason(&self, coin: &str) -> String {
        let answer = if self.unclear {
            "had no clear answer"
        } else {
            "was answered"
        };
        let open_point = if self.settled_by.is_none() {
            self.open_point.clone()
        } else {
            let first: Vec<_> = self.held_up.keys().cloned().collect();
            format!(
                "the orders that waited for it go first: {}",
                first.join(", ")
            )
        };
        format!("the last {} of {coin} {answer} and {open_point}", self.side)
    }
}

/// Whether an open order of this type (`SELL LIMIT`, `STOP LOSS`) can stay open
/// for days. Gail trades at market, so such an order is somebody else's. An
/// unknown type may be Gail's.
fn rests(order_type: &str) -> bool {
    let order_type = order_type.to_ascii_lowercase().replace('_', " ");
    ["limit", "stop", "take profit"]
        .iter()
        .any(|resting| order_type.contains(resting))
}

/// The holding of the coin on the venue, or `None` if the venue is not listed.
fn held(holdings: &OctobotPortfolio, (exchange, coin): &(String, String)) -> Option<f64> {
    let (_, balances) = holdings
        .exchange_currencies
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(exchange))?;
    Some(
        balances
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(coin))
            .map_or(0.0, |(_, balance)| balance.total),
    )
}

/// At the start of a cycle: have the holdings read from the exchanges again,
/// and warn about every wait that this does not end.
pub(super) async fn read_holdings_again(
    octobot: &OctobotClient,
    state: &SharedTradingState,
    config: &TradingConfig,
) {
    // Without this OctoBot answers from its memory.
    let refreshed = holdings::refresh(octobot, state).await;
    if state.0.lock().await.order_hold.waiting().is_empty() {
        return;
    }
    // The trading status shows the reason, so it names no answer of OctoBot.
    let reading = async {
        refreshed.map_err(|kind| format!("OctoBot's refresh failed: {kind}"))?;
        let holdings = holdings::read(octobot, state, config).await;
        let holdings = holdings.map_err(|_| "OctoBot gave no holdings")?;
        let open_orders = octobot.get_open_orders().await;
        let open_orders = open_orders.map_err(|_| "OctoBot gave no list of open orders")?;
        Ok::<_, String>((holdings, open_orders))
    }
    .await;
    let mut current = state.0.lock().await;
    match reading {
        Ok((holdings, open_orders)) => {
            current.order_hold.read(&holdings, &open_orders);
        }
        Err(error) => current.order_hold.not_read(error),
    }
    for waiting in current.order_hold.waiting() {
        current.log_skip("warn", "execute", waiting.line(), json!(waiting));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn holdings(exchange: &str, asset: &str, total: f64) -> OctobotPortfolio {
        let balance = octobot::CurrencyBalance {
            total,
            ..Default::default()
        };
        OctobotPortfolio {
            exchange_currencies: HashMap::from([(
                exchange.to_string(),
                HashMap::from([(asset.to_string(), balance)]),
            )]),
            ..Default::default()
        }
    }

    fn open_order(exchange: &str, symbol: &str, order_type: &str) -> OctobotOrder {
        OctobotOrder {
            id: "1".to_string(),
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            side: "sell".to_string(),
            order_type: order_type.to_string(),
            amount: 1.0,
            price: None,
            status: "open".to_string(),
            timestamp: None,
        }
    }

    /// `side` AAA on "venue" while ten are held, then `readings` new readings.
    fn after(
        side: &str,
        clear: bool,
        now: &OctobotPortfolio,
        open: &[OctobotOrder],
        readings: usize,
    ) -> OrderHold {
        let mut hold = OrderHold::default();
        hold.requested(
            "Venue",
            "AAA/USDT",
            side,
            Some(&holdings("venue", "AAA", 10.0)),
            &[],
        );
        if clear {
            hold.answered("venue", "aaa/USDT", None);
        }
        for _ in 0..readings {
            hold.read(now, open);
        }
        hold
    }

    #[test]
    fn a_request_is_settled_by_what_the_holdings_show() {
        let none: &[OctobotOrder] = &[];
        let market: &[OctobotOrder] = &[open_order("venue", "AAA/USDT", "SELL MARKET")];
        let unknown: &[OctobotOrder] = &[open_order("venue", "AAA/USDT", "UNKNOWN")];
        let others: &[OctobotOrder] = &[
            open_order("venue", "AAA/USDT", "SELL LIMIT"),
            open_order("venue", "AAA/USDT", "STOP LOSS"),
            open_order("venue", "AAA/USDT", "TRAILING STOP"),
            open_order("venue", "AAA/USDT", "TAKE PROFIT"),
            open_order("venue", "AAA/USDT", "take_profit"),
            open_order("venue", "BBB/USDT", "SELL MARKET"),
            open_order("elsewhere", "AAA/USDT", "SELL MARKET"),
        ];
        let sold = holdings("venue", "AAA", 9.0);
        let same = holdings("venue", "AAA", 10.0);
        let more = holdings("venue", "AAA", 11.0);
        let gone = holdings("venue", "USDT", 50.0);
        let elsewhere = holdings("elsewhere", "AAA", 9.0);
        // (side, new holdings, open orders, first reading that settles it)
        let cases = [
            ("sell", &sold, none, Some(1)),
            ("sell", &gone, none, Some(1)),
            ("sell", &sold, others, Some(1)),
            ("sell", &same, none, Some(2)),
            ("sell", &more, none, Some(2)),
            ("buy", &more, none, Some(1)),
            ("buy", &sold, none, Some(2)),
            ("sell", &sold, market, None),
            ("sell", &same, market, None),
            ("sell", &sold, unknown, None),
            ("sell", &elsewhere, none, None),
        ];
        for (index, (side, now, open, settled)) in cases.into_iter().enumerate() {
            for (clear, readings) in [false, true]
                .into_iter()
                .flat_map(|clear| (0..4).map(move |readings| (clear, readings)))
            {
                let case = format!("case {index}, clear {clear}, {readings} readings");
                let mut hold = after(side, clear, now, open, readings);
                let latest = hold.reading();
                let unsettled = settled.is_none_or(|settled| readings < settled);
                let mut waits =
                    |exchange, symbol| hold.check(exchange, symbol, latest, false).is_some();
                assert_eq!(waits("VENUE", "AAA/USDC"), unsettled, "{case}");
                assert_eq!(waits("venue", "BBB/USDT"), unsettled && !clear, "{case}");
                assert!(!waits("another", "AAA/USDT"), "{case}");
                assert_eq!(hold.waiting().len(), usize::from(unsettled), "{case}");
            }
        }
    }

    /// A stop order placed by hand can be listed as a market order.
    #[test]
    fn an_order_that_was_open_before_is_not_the_one_requested() {
        let order = |id: &str, symbol: &str| OctobotOrder {
            id: id.to_string(),
            ..open_order("venue", symbol, "SELL MARKET")
        };
        let before = [order("by hand", "AAA/USDT"), order("other", "BBB/USDT")];
        let sold = holdings("venue", "AAA", 9.0);
        for (now, waits) in [
            (vec![order("by hand", "AAA/USDT")], false),
            (vec![order("new", "AAA/USDT")], true),
            (
                vec![order("by hand", "AAA/USDT"), order("new", "AAA/USDT")],
                true,
            ),
            (vec![order("other", "AAA/USDT")], true),
        ] {
            let mut hold = OrderHold::default();
            hold.requested("venue", "AAA/USDT", "sell", None, &before);
            hold.read(&sold, &now);
            hold.read(&sold, &now);
            assert_eq!(!hold.waiting().is_empty(), waits, "{now:?}");
        }
    }

    #[test]
    fn an_order_planned_on_older_holdings_waits() {
        for clear in [false, true] {
            let mut hold = after("sell", clear, &holdings("venue", "AAA", 9.0), &[], 1);
            let mut old = |symbol, reading| hold.check("venue", symbol, reading, false);
            assert_eq!(old("AAA/USDT", 1), None);
            assert!(old("AAA/USDT", 0).unwrap().contains("planned before"));
            assert_eq!(old("BBB/USDT", 0).is_some(), !clear);
        }
    }

    /// Coins that are refused every time are always tried first. The last coin
    /// still gets its turn, and so does everyone after that.
    #[test]
    fn a_refused_coin_does_not_keep_the_others_waiting() {
        let nothing = holdings("venue", "USDT", 50.0);
        for refused in 1..=4 {
            let mut hold = OrderHold::default();
            let mut sent = vec![Vec::new(); refused + 1];
            for cycle in 1..=60 {
                if cycle > 1 {
                    hold.read(&nothing, &[]);
                }
                for (coin, sent) in sent.iter_mut().enumerate() {
                    let symbol = format!("C{coin}/USDT");
                    let latest = hold.reading();
                    if hold.check("venue", &symbol, latest, false).is_some() {
                        continue;
                    }
                    sent.push(cycle);
                    hold.requested("venue", &symbol, "sell", None, &[]);
                    if coin == refused {
                        hold.answered("venue", &symbol, Some("refused"));
                    }
                }
            }
            let latest = 1 + 2 * refused;
            assert_eq!(sent[refused][0], latest, "{sent:?}");
            for cycles in &sent {
                let mut gaps = cycles.windows(2).map(|pair| pair[1] - pair[0]);
                assert!(gaps.all(|gap| gap <= latest), "{sent:?}");
                assert!(cycles.last().unwrap() + latest > 60, "{sent:?}");
            }
        }
    }

    /// An order that waited and is not wanted any more holds nothing up for
    /// longer than two cycles.
    #[test]
    fn a_turn_that_is_not_used_ends() {
        let same = holdings("venue", "AAA", 10.0);
        let mut hold = after("buy", false, &same, &[], 0);
        assert!(hold.check("venue", "BBB/USDT", 0, false).is_some());
        for (reading, waits) in [(1, true), (2, true), (3, true), (4, false)] {
            hold.read(&same, &[]);
            let reason = hold.check("venue", "AAA/USDT", reading, false);
            assert_eq!(reason.is_some(), waits, "reading {reading}: {reason:?}");
            let waiting = hold.waiting();
            assert_eq!(waiting.len(), usize::from(waits));
            if reading >= 2 && waits {
                assert!(reason.unwrap().ends_with("go first: BBB"));
                assert!(!waiting[0].every_coin);
            }
        }
    }

    #[test]
    fn after_a_restart_every_order_waits_for_one_reading() {
        let mut hold = OrderHold::after_restart();
        assert!(hold.check("venue", "AAA/USDT", 0, true).is_some());
        hold.not_read("no answer".to_string());
        let waiting = hold.waiting();
        assert_eq!(waiting.len(), 1);
        let line = waiting[0].line();
        assert!(line.starts_with("Every order waits since 20"), "{line}");
        assert!(
            line.contains("no answer; the trend rule's sale of AAA"),
            "{line}"
        );
        hold.read(&holdings("venue", "AAA", 9.0), &[]);
        assert!(hold.waiting().is_empty() && hold.trend_sales.is_empty());
        assert_eq!(hold.check("venue", "AAA/USDT", 1, false), None);
        assert!(hold.check("venue", "AAA/USDT", 0, false).is_some());
    }

    #[test]
    fn a_waiting_trend_sale_is_named_only_where_it_waits() {
        let same = holdings("venue", "AAA", 10.0);
        let mut unclear = after("buy", false, &same, &[], 0);
        assert!(unclear.check("venue", "BBB/USDT", 0, true).is_some());
        assert_eq!(unclear.waiting()[0].trend_sales, ["BBB"]);
        let line = unclear.waiting()[0].line();
        assert!(
            line.contains("Every order on venue waits (last order: AAA)"),
            "{line}"
        );
        assert!(
            line.ends_with("the trend rule's sale of BBB is among them"),
            "{line}"
        );

        let mut clear = after("buy", true, &same, &[], 0);
        assert!(clear.check("venue", "BBB/USDT", 0, true).is_none());
        assert!(clear.waiting()[0].trend_sales.is_empty());
        let line = clear.waiting()[0].line();
        assert!(line.contains("Orders of AAA on venue wait since"), "{line}");
    }
}
