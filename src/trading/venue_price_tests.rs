//! Every price comes from the public list of the venue the order would go to,
//! and without a current one nothing happens. All prices are made up.

use super::*;
use wiremock::matchers::path_regex;

/// The price at which OctoBot's candle stands still in these tests.
const STANDING: f64 = 100.0;
const PAIR: &str = "AAA/USDT";
/// More markets than a pass reads at the same time, and more than the failures
/// after which a venue is left alone.
const MANY: [&str; 9] = [
    "CCC/USDT", "DDD/USDT", "EEE/USDT", "FFF/USDT", "GGG/USDT", "HHH/USDT", "III/USDT", "JJJ/USDT",
    "KKK/USDT",
];

const BINANCE_LIST: &str = "/api/v3/ticker/24hr";
const BITGET_LIST: &str = "/api/v2/spot/market/tickers";

/// A price on a venue's list and how old the list says it is, in seconds.
type Row = (f64, Option<f64>);

/// What one venue's list answers.
#[derive(Clone)]
struct List {
    rows: Vec<(&'static str, Row)>,
    status: u16,
    retry_after: Option<&'static str>,
}

impl List {
    fn of(rows: &[(&'static str, Row)]) -> Self {
        Self {
            rows: rows.to_vec(),
            status: 200,
            retry_after: None,
        }
    }

    fn failing(status: u16, retry_after: Option<&'static str>) -> Self {
        Self {
            rows: Vec::new(),
            status,
            retry_after,
        }
    }

    fn answer(&self, body: Value) -> ResponseTemplate {
        let answer = ResponseTemplate::new(self.status).set_body_json(body);
        match self.retry_after {
            Some(value) => answer.insert_header("retry-after", value),
            None => answer,
        }
    }
}

fn milliseconds(age: f64) -> u64 {
    ((now_ts() - age) * 1_000.0) as u64
}

/// An OctoBot whose current candle stands still, and both venues' lists.
struct Venues {
    server: MockServer,
    lists: Arc<Mutex<[List; 2]>>,
    octobot: OctobotClient,
}

impl Venues {
    async fn new(binance: List, bitget: List) -> Self {
        let server = MockServer::start().await;
        let lists = Arc::new(Mutex::new([binance, bitget]));
        let pairs = json!([&[PAIR, "BBB/USDT"][..], &MANY[..]].concat());
        let venue = |name: &str| {
            json!({"name": name, "exchange_id": format!("{name}-id"), "enabled": true,
                "symbols": pairs.clone()})
        };
        // A day and two hours of closed candles and the current one, which does
        // not move any more.
        let hours = 0..27;
        let now = now_ts();
        let candles = json!({"candles": {
            "time": hours.clone().map(|hour| now - f64::from(26 - hour) * 3_600.0).collect::<Vec<_>>(),
            "close": hours.clone().map(|_| STANDING).collect::<Vec<_>>(),
            "high": hours.clone().map(|_| STANDING + 1.0).collect::<Vec<_>>(),
            "low": hours.clone().map(|_| STANDING - 1.0).collect::<Vec<_>>(),
            "volume": hours.map(|_| 1.0).collect::<Vec<_>>(),
        }});
        for (route, body) in [
            ("/api/exchanges", json!([venue("binance"), venue("bitget")])),
            ("/api/get_all_symbols/binance", pairs.clone()),
            ("/api/get_all_symbols/bitget", pairs.clone()),
            (
                "/api/market/ticker",
                json!({"last": STANDING, "timestamp": now}),
            ),
        ] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path_regex("^/dashboard/currency_price_graph_update/"))
            .respond_with(ResponseTemplate::new(200).set_body_json(candles))
            .mount(&server)
            .await;
        let list = lists.clone();
        Mock::given(method("GET"))
            .and(path(BINANCE_LIST))
            .respond_with(move |_: &Request| {
                let list = list.lock().unwrap()[0].clone();
                let rows = list.rows.iter().map(|(pair, (price, age))| {
                    let mut row = json!({"symbol": pair.replace('/', ""),
                        "lastPrice": price.to_string(), "openPrice": "50", "highPrice": "130",
                        "lowPrice": "40", "volume": "7", "quoteVolume": "700"});
                    if let Some(age) = age {
                        row["closeTime"] = json!(milliseconds(*age));
                    }
                    row
                });
                list.answer(json!(rows.collect::<Vec<_>>()))
            })
            .mount(&server)
            .await;
        let list = lists.clone();
        Mock::given(method("GET"))
            .and(path(BITGET_LIST))
            .respond_with(move |_: &Request| {
                let list = list.lock().unwrap()[1].clone();
                let rows = list.rows.iter().map(|(pair, (price, age))| {
                    let mut row = json!({"symbol": pair.replace('/', ""),
                        "lastPr": price.to_string(), "open": "50", "high24h": "130",
                        "low24h": "40", "baseVolume": "7", "quoteVolume": "700"});
                    if let Some(age) = age {
                        row["ts"] = json!(milliseconds(*age).to_string());
                    }
                    row
                });
                list.answer(json!({"code": "00000", "data": rows.collect::<Vec<_>>()}))
            })
            .mount(&server)
            .await;
        let endpoints = ["binance", "bitget"].map(|venue| (venue.to_string(), server.uri()));
        let tickers = VenueTickerClient::new(
            true,
            &HashMap::from(endpoints),
            300.0,
            5.0,
            venue_tickers::DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        let octobot =
            OctobotClient::new(&server.uri(), None, 5.0).with_market_screen(&[], Some(tickers));
        Self {
            server,
            lists,
            octobot,
        }
    }

    /// The list of `venue` from now on.
    fn set(&self, venue: &str, list: List) {
        self.lists.lock().unwrap()[usize::from(venue == "bitget")] = list;
    }

    async fn price(&self, venue: &str) -> Result<f64, String> {
        let snapshot = self.octobot.get_market_snapshot(venue, PAIR).await;
        snapshot.map(|snapshot| snapshot.price)
    }

    /// How often a venue was asked for its list.
    async fn asked(&self, list: &str) -> usize {
        let requests = self.server.received_requests().await.unwrap();
        let asked = requests.iter().filter(|request| request.url.path() == list);
        asked.count()
    }
}

/// The candle stands still, the market does not. Each read asks the venue, and
/// the 24h figures belong to the same row as the price.
#[tokio::test]
async fn a_price_moves_with_the_venue_while_the_candle_stands_still() {
    for (venue, list) in [("binance", BINANCE_LIST), ("bitget", BITGET_LIST)] {
        let now = |price: f64| List::of(&[(PAIR, (price, Some(0.0)))]);
        let venues = Venues::new(now(101.0), now(101.0)).await;
        assert_eq!(venues.price(venue).await, Ok(101.0));
        venues.set(venue, now(125.0));
        let asked_from = now_ts();
        let snapshot = venues.octobot.get_market_snapshot(venue, PAIR).await;
        let snapshot = snapshot.unwrap();
        assert_eq!(snapshot.price, 125.0, "{venue}");
        assert_eq!(snapshot.price_change_pct_24h, Some(150.0), "{venue}");
        assert_eq!(snapshot.high_24h, Some(130.0), "{venue}");
        assert_eq!(snapshot.low_24h, Some(40.0), "{venue}");
        assert_eq!(snapshot.volume_24h, Some(7.0), "{venue}");
        assert_eq!(snapshot.quote_volume_24h(), Some(700.0), "{venue}");
        let stated_at = snapshot.microstructure.venue_observed_at.unwrap();
        assert!((stated_at - asked_from).abs() < 5.0, "{venue}");
        assert_eq!(venues.asked(list).await, 2, "{venue}");
    }
}

/// Whatever is wrong with a venue's price, there is none then. OctoBot and the
/// other venue both state one, and neither takes its place.
#[tokio::test]
async fn nothing_takes_the_place_of_a_missing_price() {
    let other = ("BBB/USDT", (3.0, Some(0.0)));
    let cases = [
        ("not on the list", List::of(&[other]), "no price"),
        (
            "no time",
            List::of(&[other, (PAIR, (101.0, None))]),
            "no price",
        ),
        ("old", List::of(&[(PAIR, (101.0, Some(610.0)))]), "old"),
        (
            "far ahead of our clock",
            List::of(&[(PAIR, (101.0, Some(-90.0)))]),
            "in the future",
        ),
        ("an error", List::failing(500, None), "HTTP 500"),
        ("an empty list", List::of(&[]), "no usable tickers"),
    ];
    for (venue, sound) in [("binance", "bitget"), ("bitget", "binance")] {
        for (case, list, reason) in &cases {
            let fine = || List::of(&[(PAIR, (102.0, Some(0.0)))]);
            let venues = Venues::new(fine(), fine()).await;
            venues.set(venue, list.clone());
            let error = venues.price(venue).await.expect_err(case);
            assert!(error.contains(reason), "{venue}, {case}: {error}");
            assert_eq!(venues.price(sound).await, Ok(102.0), "{venue}, {case}");
        }
    }
}

/// The same coin costs something else on the other venue.
#[tokio::test]
async fn each_venue_prices_its_own_market() {
    let list = |price: f64| List::of(&[(PAIR, (price, Some(0.0)))]);
    let venues = Venues::new(list(103.0), list(104.0)).await;
    let both = [("binance", 103.0), ("bitget", 104.0)];
    for (venue, price) in both {
        assert_eq!(venues.price(venue).await, Ok(price), "{venue}");
    }
    let targets = both.map(|(venue, _)| (venue.to_string(), PAIR.to_string()));
    let mut found = venues
        .octobot
        .get_market_snapshots_for_targets(&targets)
        .await
        .into_iter()
        .map(|snapshot| (snapshot.exchange, snapshot.price))
        .collect::<Vec<_>>();
    found.sort_by(|left, right| left.0.cmp(&right.0));
    assert_eq!(found, both.map(|(venue, price)| (venue.to_string(), price)));
}

/// A price that is old within the limit counts, and so does one a little ahead
/// of our clock.
#[tokio::test]
async fn a_price_within_the_limits_counts() {
    for age in [590.0, 30.0, -5.0, -50.0] {
        let venues = Venues::new(List::of(&[(PAIR, (101.0, Some(age)))]), List::of(&[])).await;
        assert_eq!(venues.price("binance").await, Ok(101.0), "{age} s old");
    }
}

/// A pass reads each list once, however many markets it has. The next one
/// reads it again, and so does a question about one market.
#[tokio::test]
async fn a_pass_reads_each_list_once_and_the_next_one_again() {
    let pairs = [PAIR, "BBB/USDT"];
    let list = |price: f64| List::of(&pairs.map(|pair| (pair, (price, Some(0.0)))));
    let venues = Venues::new(list(101.0), list(102.0)).await;
    let all = ["binance", "bitget"]
        .into_iter()
        .flat_map(|venue| pairs.map(|pair| (venue.to_string(), pair.to_string())))
        .collect::<Vec<_>>();
    let prices = |snapshots: Vec<MarketSnapshot>| {
        let mut prices = snapshots.iter().map(|one| one.price).collect::<Vec<_>>();
        prices.sort_by(f64::total_cmp);
        prices
    };
    let (octobot, mut passes) = (&venues.octobot, 0);
    for price in [101.0, 111.0] {
        venues.set("binance", list(price));
        venues.set("bitget", list(price + 1.0));
        let expected = [price, price, price + 1.0, price + 1.0];
        let named = octobot.get_market_snapshots_for_targets(&all).await;
        assert_eq!(prices(named), expected);
        let every = octobot.get_all_market_snapshots(&[], &[], 100).await;
        assert_eq!(prices(every), expected);
        passes += 2;
        for list in [BINANCE_LIST, BITGET_LIST] {
            assert_eq!(venues.asked(list).await, passes, "{list}");
        }
    }
    venues.price("binance").await.unwrap();
    assert_eq!(venues.asked(BINANCE_LIST).await, passes + 1);
}

/// A venue that turns us away is left alone. Until then there is no price, and
/// the other venue goes on.
#[tokio::test]
async fn a_venue_that_turns_us_away_is_left_alone() {
    for status in [429, 418, 500] {
        let list = List::of(&[(PAIR, (101.0, Some(0.0)))]);
        let venues = Venues::new(List::failing(status, Some("120")), list.clone()).await;
        let error = venues.price("binance").await.unwrap_err();
        assert!(error.contains(&format!("HTTP {status}")), "{error}");
        venues.set("binance", list);
        let targets = [("binance".to_string(), PAIR.to_string())];
        for _ in 0..3 {
            let error = venues.price("binance").await.unwrap_err();
            assert!(error.contains("not asked again yet: HTTP"), "{error}");
            let pass = venues.octobot.get_market_snapshots_for_targets(&targets);
            assert!(pass.await.is_empty(), "HTTP {status}");
        }
        assert_eq!(venues.asked(BINANCE_LIST).await, 1, "HTTP {status}");
        assert_eq!(venues.price("bitget").await, Ok(101.0));
    }
}

/// A missing price says nothing about OctoBot: the market is asked about again
/// in the next pass.
#[tokio::test]
async fn a_missing_price_does_not_shut_a_market_out() {
    let old = List::of(&[(PAIR, (101.0, Some(700.0)))]);
    let venues = Venues::new(old.clone(), old).await;
    let targets = [("binance".to_string(), PAIR.to_string())];
    for _ in 0..6 {
        let pass = venues.octobot.get_market_snapshots_for_targets(&targets);
        assert!(pass.await.is_empty());
        let pass = venues.octobot.get_all_market_snapshots(&[], &[], 100);
        assert!(pass.await.is_empty());
    }
    venues.set("binance", List::of(&[(PAIR, (101.0, Some(0.0)))]));
    let found = venues.octobot.get_all_market_snapshots(&[], &[], 100).await;
    assert_eq!(found.len(), 1);
    assert_eq!(
        (found[0].exchange.as_str(), found[0].price),
        ("binance", 101.0)
    );
}

/// Every market in `MANY` has only an old price, and `PAIR` a current one. Both
/// venues state the same.
async fn many_without_a_price() -> Venues {
    let mut rows = MANY.map(|pair| (pair, (5.0, Some(700.0)))).to_vec();
    rows.push((PAIR, (101.0, Some(0.0))));
    Venues::new(List::of(&rows), List::of(&rows)).await
}

/// A market that comes after many without a price is found in the same pass.
#[tokio::test]
async fn markets_without_a_price_do_not_cost_the_others_theirs() {
    for venue in ["binance", "bitget"] {
        let venues = many_without_a_price().await;
        let targets = MANY
            .into_iter()
            .chain([PAIR])
            .map(|pair| (venue.to_string(), pair.to_string()))
            .collect::<Vec<_>>();
        let pass = venues.octobot.get_market_snapshots_for_targets(&targets);
        let found = pass.await;
        assert_eq!(found.len(), 1, "{venue}");
        assert_eq!((found[0].symbol.as_str(), found[0].price), (PAIR, 101.0));
        assert_eq!(venues.octobot.price_gaps().await.len(), MANY.len());
    }
}

/// It is no failure of OctoBot either, which would close the venue for a while.
#[tokio::test]
async fn a_missing_price_is_no_failure_of_octobot() {
    for venue in ["binance", "bitget"] {
        let venues = many_without_a_price().await;
        // Nothing succeeds here that could hide a failure.
        let targets = MANY.map(|pair| (venue.to_string(), pair.to_string()));
        let pass = venues.octobot.get_market_snapshots_for_targets(&targets);
        assert!(pass.await.is_empty(), "{venue}");
        assert_eq!(venues.octobot.price_gaps().await.len(), MANY.len());
        let circuits = venues.octobot.exchange_circuit_snapshot().await;
        assert!(circuits.contains_key(venue), "{circuits:?}");
        for (name, circuit) in circuits {
            let state = (circuit.consecutive_failures, circuit.opened_until);
            assert_eq!(state, (0, None), "{venue}: {name}");
        }
    }
}

// -- orders -----------------------------------------------------------------

type Breaks = (&'static str, fn(&mut Script));

/// What can be wrong with the venue's list just before an order.
const BROKEN: [Breaks; 4] = [
    ("an error", |script| script.price_list.status = 500),
    ("an old price", |script| {
        script.price_ages = HashMap::from([(QUIET, Some(610.0)), (TOP, Some(610.0))]);
    }),
    ("a price without a time", |script| {
        script.price_ages = HashMap::from([(QUIET, None), (TOP, None)]);
    }),
    ("no price", |script| {
        script.prices.remove(QUIET);
        script.prices.remove(TOP);
    }),
];

/// OctoBot goes on stating these prices, whatever the venue says.
fn octobot_stands_still(world: &World) {
    world.script().octobot_prices = HashMap::from([(TOP, 100.0), (QUIET, 10.0)]);
}

async fn paper_orders(world: &World) -> u64 {
    let current = world.state.0.lock().await;
    current.paper_qualification.validated_intents
}

/// The price rises by a tenth after the second round. The order step sees it,
/// although OctoBot and the list read before do not show it.
#[tokio::test]
async fn an_order_is_checked_at_a_price_asked_for_right_before_it() {
    let world = World::new(wants(QUIET)).await;
    octobot_stands_still(&world);
    world.when_decided(|script| {
        script.prices.insert(QUIET, 11.0);
    });
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    assert!(log.contains("immediate price-drift"), "{log}");

    // The next cycle decides at the new price, and that one holds.
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
    let current = world.state.0.lock().await;
    let order = current.outcome_ledger.observations.back().unwrap();
    assert_eq!(order.entry_price, 11.0);
}

/// Without a price right before it there is no purchase, neither for real nor
/// on paper, and without one for the second round there is no second answer.
#[tokio::test]
async fn nothing_is_bought_without_a_current_price() {
    for (live, decided) in [(true, true), (true, false), (false, true), (false, false)] {
        for (case, breaks) in BROKEN {
            let world = World::with(wants(QUIET), |config| {
                config.live_execution_enabled = live;
                config.live_execution_auto_gate_enabled = live;
            })
            .await;
            octobot_stands_still(&world);
            let on_paper = paper_orders(&world).await;
            if decided {
                world.when_decided(breaks);
            } else {
                world.when_asked(breaks);
            }
            world.evaluate().await;
            let log = world.log().await;
            let case = format!("{case}, live {live}, decided {decided}: {log}");
            let second_question = !log.contains("dropped: no current price");
            assert_eq!(second_question, decided, "{case}");
            assert_eq!(world.orders().await, Vec::<String>::new(), "{case}");
            assert_eq!(paper_orders(&world).await, on_paper, "{case}");
            assert!(
                world
                    .state
                    .0
                    .lock()
                    .await
                    .outcome_ledger
                    .observations
                    .is_empty()
            );
            assert!(log.contains("no current price"), "{case}");
        }
    }
    // The same cycle with a sound list buys on paper.
    let world = World::with(wants(QUIET), |config| {
        config.live_execution_enabled = false;
        config.live_execution_auto_gate_enabled = false;
    })
    .await;
    let on_paper = paper_orders(&world).await;
    world.evaluate().await;
    assert!(
        paper_orders(&world).await > on_paper,
        "{}",
        world.log().await
    );
}

/// A sale that is already planned waits, too. OctoBot's own value of the
/// holding does not take the place of a price.
#[tokio::test]
async fn nothing_is_sold_without_a_current_price() {
    for (case, breaks) in BROKEN {
        let world = World::with(all(Answer::hold()), trend_overlay).await;
        octobot_stands_still(&world);
        world.set_portfolio(holding("TOP", 0.4, 40.0));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        let planned = world.plan_trend().await;
        assert_eq!(planned.len(), 1, "{case}: {}", world.log().await);
        let sound = world.script().prices.clone();
        breaks(&mut world.script());
        world.order_trend(planned.clone()).await;
        let log = world.log().await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{case}: {log}");
        assert!(log.contains("no current price"), "{case}: {log}");
        // The venue is left alone for a while after an error; the others go out
        // as soon as the list is right again.
        if world.script().price_list.status == 200 {
            world.script().prices = sound;
            world.script().price_ages.clear();
            world.order_trend(planned).await;
            let log = world.log().await;
            assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}: {log}");
        }
    }
}

/// An order by the operator needs a price as well.
#[tokio::test]
async fn an_operator_override_needs_a_current_price() {
    let world = World::new(all(Answer::hold())).await;
    octobot_stands_still(&world);
    world.state.0.lock().await.pending_override = Some(operator_buys_top());
    world.when_asked(|script| script.price_list.status = 500);
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    assert!(log.contains("no current price"), "{log}");
}

/// The advisors read one price of a coin, the venue's.
#[tokio::test]
async fn the_advisors_see_the_price_of_the_venue_alone() {
    let world = World::new(all(Answer::hold())).await;
    world.script().octobot_prices = HashMap::from([(TOP, 77.0), (QUIET, 7.7)]);
    world.evaluate().await;
    let mut asked = 0;
    for advisor in &world._advisors {
        for request in advisor.received_requests().await.unwrap() {
            let text = String::from_utf8_lossy(&request.body).into_owned();
            if !text.contains("target_symbol") {
                continue;
            }
            asked += 1;
            assert!(text.contains("binance/TOP/USDT: price=100.0000"), "{text}");
            assert!(text.contains("binance/QUIET/USDT: price=10.0000"), "{text}");
            assert!(!text.contains("77.0") && !text.contains("7.70"), "{text}");
        }
    }
    assert!(asked >= 3, "{asked}");
}

/// A market without a price is left out of the cycle, and the status says why
/// for as long as that lasts.
#[tokio::test]
async fn the_status_names_each_market_without_a_price_and_the_reason() {
    let world = World::new(wants(QUIET)).await;
    octobot_stands_still(&world);
    let missing = async || {
        let current = world.state.0.lock().await;
        json!(current.status_snapshot(true))["markets_without_price"].clone()
    };
    world.script().price_ages.insert(QUIET, Some(900.0));
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    let status = missing().await;
    assert_eq!(status.as_object().unwrap().len(), 1, "{status}");
    // Both times: when the venue answered, and the time it gives its price.
    let gap = &status["binance/QUIET/USDT"];
    assert!(gap["reason"].as_str().unwrap().contains("old"), "{status}");
    let [answered, stated] =
        ["fetched_at", "venue_observed_at"].map(|time| gap[time].as_f64().unwrap());
    assert!((now_ts() - answered).abs() < 30.0, "{status}");
    assert!((answered - stated - 900.0).abs() < 30.0, "{status}");
    assert!(
        log.contains("Evaluation: left out 1 market(s) without a current price from their venue"),
        "{log}"
    );
    assert!(log.contains("[answer of the venue: 20"), "{log}");
    assert!(log.contains(", time of its price: 20"), "{log}");

    world.script().price_ages.clear();
    world.evaluate().await;
    assert_eq!(missing().await, json!({}));
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
}
