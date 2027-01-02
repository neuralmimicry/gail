//! Orders that follow advice, end to end: the evaluation loop, and the fresh
//! look at a review's choice, against a mock OctoBot, a mock venue and three
//! mock advisors. All prices, balances and answers are made up.

use std::sync::atomic::Ordering::SeqCst;
use std::{collections::VecDeque, sync::Mutex};

use serde_json::Value;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

#[path = "second_round_tests.rs"]
mod second_round_tests;
#[path = "venue_price_tests.rs"]
mod venue_price_tests;

use super::one_order_tests::serve;
use super::tests::tests::qualify_fixture_for_live;
use super::*;
use crate::config::{GailConfig, ProviderProfile};
use state::TradeOverride;

/// How long Gail waits for OctoBot and for prices here: long enough that a busy
/// machine is not taken for a lost answer.
const PATIENCE_SECONDS: f64 = 30.0;

/// The market the loop ranks first when nobody recommends anything.
const TOP: &str = "TOP/USDT";
/// A quieter market.
const QUIET: &str = "QUIET/USDT";

/// OctoBot asks the exchanges for the holdings.
const REFRESH: &str = "POST /api/refresh_portfolio";
/// OctoBot tells the holdings it knows.
const HOLDINGS: &str = "GET /api/portfolio";
/// An order. A server error leaves it open whether it was created.
const ORDER: &str = "POST /api/orders";
/// The orders that are open now.
const OPEN_ORDERS: &str = "GET /api/orders";
/// OctoBot's page with the value of each coin.
const PAGE: &str = "GET /portfolio";

/// Every pair of the tests, on the venue that is there.
const ALL_PAIRS: [&str; 3] = ["Binance BTC/USDT", "Binance QUIET/USDT", "Binance TOP/USDT"];

#[derive(Clone)]
struct Answer {
    action: &'static str,
    target: Option<String>,
    confidence: f64,
    risk: f64,
    reasoning: &'static str,
}

impl Answer {
    fn new(action: &'static str, target: &str, confidence: f64, risk: f64) -> Self {
        Self {
            action,
            target: Some(target.to_string()),
            confidence,
            risk,
            reasoning: "test",
        }
    }

    fn hold() -> Self {
        Self {
            action: "hold",
            target: None,
            confidence: 0.8,
            risk: 0.3,
            reasoning: "test",
        }
    }
}

/// What an advisor does with one question.
#[derive(Clone)]
enum Reply {
    Say(Answer),
    /// One server error. Gail asks again after it.
    FailOnce,
    /// A server error, now and every time from then on.
    Fail,
    /// No answer while the test runs.
    Silence,
}

type Hook = Box<dyn FnOnce() + Send>;

/// The venue's public price list.
#[derive(Clone, Copy)]
struct PriceList {
    status: u16,
    /// The `Retry-After` header.
    retry_after: Option<u32>,
}

/// What the mock services answer; a test may change it at any time.
struct Script {
    /// What the venue's list says.
    prices: HashMap<&'static str, f64>,
    /// How old the list says a price is, in seconds; `None` leaves its time
    /// out. A market that is not here has a price of now.
    price_ages: HashMap<&'static str, Option<f64>>,
    price_list: PriceList,
    /// What OctoBot says, where that is not the venue's price.
    octobot_prices: HashMap<&'static str, f64>,
    portfolio: Value,
    answers: [Answer; 3],
    /// What each advisor does with its next questions. After that it gives its
    /// place in `answers`.
    next: [VecDeque<Reply>; 3],
    answer_delay: Duration,
    /// Runs once, when an advisor is next asked about the market.
    when_asked: Option<Hook>,
    /// Runs once, between a decision of a second round and its order.
    when_decided: Option<Hook>,
    /// OctoBot requests that end in a server error, as "METHOD path".
    failing: HashSet<&'static str>,
    /// Every order of this market fails, with this status.
    refused: Option<(&'static str, u16)>,
    /// OctoBot lists a new order but does not answer with its id.
    unnamed: bool,
    /// How OctoBot accepts an order: 200, or 202 while it has not seen it
    /// filled.
    accepted: u16,
    open_orders: Vec<Value>,
    /// The page with the values, or 404.
    page: Option<String>,
    /// OctoBot's page with the pairs it trades: its status and the markets.
    trading_page: (u16, Vec<&'static str>),
}

/// OctoBot's text when it refuses an order.
const REFUSED: &str = "No order today. Nothing was sent to the exchange";

/// What a server error says. It must not reach the trading status.
const DETAILS: &str = "account 4711, signature=abc";

/// `body`, or a server error while OctoBot is to fail this request.
fn answer(script: &Arc<Mutex<Script>>, request: &'static str, body: Value) -> ResponseTemplate {
    if script.lock().unwrap().failing.contains(request) {
        ResponseTemplate::new(500).set_body_string(DETAILS)
    } else {
        ResponseTemplate::new(200).set_body_json(body)
    }
}

struct World {
    script: Arc<Mutex<Script>>,
    venue: MockServer,
    _advisors: Vec<MockServer>,
    _storage: tempfile::TempDir,
    config: TradingConfig,
    state: SharedTradingState,
    gail: GailService,
    services: LoopServices,
}

fn cash_only() -> Value {
    json!({
        "USDT": {"free": 1000, "total": 1000, "value_usd": 1000,
            "exchanges": {"binance": {"free": 1000, "total": 1000, "value_usd": 1000}}},
        "total_value_usd": 1000
    })
}

fn holding(asset: &str, amount: f64, value_usd: f64) -> Value {
    let balance = json!({"free": amount, "total": amount, "value_usd": value_usd});
    let mut portfolio = cash_only();
    portfolio[asset] = balance.clone();
    portfolio[asset]["exchanges"] = json!({ "binance": balance });
    portfolio["total_value_usd"] = json!(1000.0 + value_usd);
    portfolio
}

/// OctoBot's page with the pairs it trades, each as "venue SYMBOL".
pub(super) fn pairs_page(markets: &[&str]) -> String {
    let link = |market: &&str| {
        let (venue, symbol) = market.split_once(' ').unwrap();
        let symbol = symbol.replace('/', "%2F");
        format!(
            r#"<a href="/symbol_market_status?exchange_id={venue}-id&amp;symbol={symbol}">{venue} : NEUTRAL</a>"#
        )
    };
    markets.iter().map(link).collect::<Vec<_>>().join("\n")
}

async fn mount_octobot(server: &MockServer, script: &Arc<Mutex<Script>>) {
    let symbols = json!(["BTC/USDT", QUIET, TOP]);
    for (route, body) in [
        (
            "/api/first_exchange_details",
            json!({"exchange_name": "binance", "exchange_id": "binance-id"}),
        ),
        (
            "/api/exchanges",
            json!([{"name": "binance", "exchange_id": "binance-id", "enabled": true,
                "symbols": symbols.clone()}]),
        ),
        ("/api/get_all_symbols/binance", symbols),
        ("/api/trades", json!([])),
    ] {
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }
    let trading_page = script.clone();
    Mock::given(method("GET"))
        .and(path("/trading"))
        .respond_with(move |_: &Request| {
            let (status, markets) = trading_page.lock().unwrap().trading_page.clone();
            ResponseTemplate::new(status).set_body_string(pairs_page(&markets))
        })
        .mount(server)
        .await;
    let refresh = script.clone();
    Mock::given(method("POST"))
        .and(path("/api/refresh_portfolio"))
        .respond_with(move |_: &Request| answer(&refresh, REFRESH, json!("Portfolio(s) refreshed")))
        .mount(server)
        .await;
    let portfolio = script.clone();
    Mock::given(method("GET"))
        .and(path("/api/portfolio"))
        .respond_with(move |_: &Request| {
            let holdings = portfolio.lock().unwrap().portfolio.clone();
            answer(&portfolio, HOLDINGS, holdings)
        })
        .mount(server)
        .await;
    let page = script.clone();
    Mock::given(method("GET"))
        .and(path("/portfolio"))
        .respond_with(move |_: &Request| {
            let script = page.lock().unwrap();
            match &script.page {
                _ if script.failing.contains(PAGE) => ResponseTemplate::new(500),
                // An address: the page comes from there.
                Some(page) if page.starts_with("http://") => {
                    ResponseTemplate::new(302).insert_header("location", page.as_str())
                }
                Some(page) => ResponseTemplate::new(200).set_body_string(page.clone()),
                None => ResponseTemplate::new(404),
            }
        })
        .mount(server)
        .await;
    let prices = script.clone();
    Mock::given(method("GET"))
        .and(path("/api/market/ticker"))
        .respond_with(move |request: &Request| {
            let symbol = request
                .url
                .query_pairs()
                .find_map(|(key, value)| (key == "symbol").then(|| value.into_owned()))
                .unwrap_or_default();
            let script = prices.lock().unwrap();
            let own = script.octobot_prices.get(symbol.as_str());
            match own.or_else(|| script.prices.get(symbol.as_str())) {
                Some(price) => ResponseTemplate::new(200)
                    .set_body_json(json!({"symbol": symbol, "last": price, "timestamp": now_ts()})),
                None => ResponseTemplate::new(404),
            }
        })
        .mount(server)
        .await;
    let order = script.clone();
    Mock::given(method("POST"))
        .and(path("/api/orders"))
        .respond_with(move |request: &Request| {
            let mut script = order.lock().unwrap();
            let sent = String::from_utf8_lossy(&request.body).into_owned();
            if let Some((_, status)) = script.refused.filter(|(symbol, _)| sent.contains(symbol)) {
                return ResponseTemplate::new(status).set_body_json(json!({"error": REFUSED}));
            }
            if script.unnamed {
                script.open_orders = vec![json!({
                    "id": "listed", "exchange": "binance", "symbol": QUIET,
                    "side": "buy", "type": "BUY MARKET", "amount": 2.5,
                    "status": "open", "timestamp": now_ts()
                })];
                return ResponseTemplate::new(200).set_body_json(json!({"status": "queued"}));
            }
            if script.failing.contains(ORDER) {
                return ResponseTemplate::new(500).set_body_string(DETAILS);
            }
            ResponseTemplate::new(script.accepted)
                .set_body_json(json!({"id": "test-order", "status": "submitted"}))
        })
        .mount(server)
        .await;
    let open = script.clone();
    Mock::given(method("GET"))
        .and(path("/api/orders"))
        .respond_with(move |_: &Request| {
            let orders = open.lock().unwrap().open_orders.clone();
            answer(&open, OPEN_ORDERS, json!(orders))
        })
        .mount(server)
        .await;
}

/// The venues' public price lists, with the same prices: TOP is liquid and
/// rises, QUIET is not.
async fn mount_venue_statistics(server: &MockServer, script: &Arc<Mutex<Script>>) {
    for (route, names) in [
        (
            "/api/v3/ticker/24hr",
            ["lastPrice", "openPrice", "closeTime"],
        ),
        ("/api/v2/spot/market/tickers", ["lastPr", "open", "ts"]),
    ] {
        let script = script.clone();
        let answer = move |_: &Request| {
            let script = script.lock().unwrap();
            let [last, open, time] = names;
            let row = |symbol: &str, opened: f64, volume: f64| {
                let price = script.prices.get(symbol)?;
                let mut row = json!({"symbol": symbol.replace('/', ""), last: price.to_string(),
                    open: opened.to_string(), "quoteVolume": volume.to_string()});
                if let Some(age) = script.price_ages.get(symbol).copied().unwrap_or(Some(0.0)) {
                    row[time] = json!(((now_ts() - age) * 1_000.0) as u64);
                }
                Some(row)
            };
            let rows = [
                row("BTC/USDT", 49_900.0, 1_500_000_000.0),
                row(TOP, 94.0, 900_000_000.0),
                row(QUIET, 9.9, 5_000_000.0),
            ];
            let list = json!(rows.into_iter().flatten().collect::<Vec<_>>());
            let list = match time {
                "ts" => json!({"code": "00000", "data": list}),
                _ => list,
            };
            let PriceList {
                status,
                retry_after,
            } = script.price_list;
            let answer = ResponseTemplate::new(status).set_body_json(list);
            match retry_after {
                Some(seconds) => answer.insert_header("retry-after", seconds.to_string().as_str()),
                None => answer,
            }
        };
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(answer)
            .mount(server)
            .await;
    }
}

async fn mount_advisor(server: &MockServer, script: &Arc<Mutex<Script>>, index: usize) {
    let model = format!("advisor-{index}");
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": model.clone()}]})),
        )
        .mount(server)
        .await;
    let script = script.clone();
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &Request| {
            let completion = |content: String| {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "test", "object": "chat.completion", "model": model.clone(),
                    "choices": [{"index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                }))
            };
            // A health check, not a question about the market.
            if !String::from_utf8_lossy(&request.body).contains("target_symbol") {
                return completion("READY".to_string());
            }
            let (reply, delay, hook) = {
                let mut script = script.lock().unwrap();
                let usual = Reply::Say(script.answers[index].clone());
                let reply = script.next[index].pop_front().unwrap_or(usual);
                if matches!(reply, Reply::Fail) {
                    script.next[index].push_front(Reply::Fail);
                }
                (reply, script.answer_delay, script.when_asked.take())
            };
            if let Some(hook) = hook {
                hook();
            }
            let answer = match reply {
                Reply::Say(answer) => answer,
                Reply::FailOnce | Reply::Fail => return ResponseTemplate::new(500),
                Reply::Silence => {
                    return ResponseTemplate::new(500).set_delay(Duration::from_secs(3_600));
                }
            };
            let content = json!({
                "action": answer.action, "confidence": answer.confidence,
                "reasoning": answer.reasoning, "suggested_amount_usd": null,
                "risk_score": answer.risk, "risk_flags": [], "target_symbol": answer.target
            });
            completion(content.to_string()).set_delay(delay)
        })
        .mount(server)
        .await;
}

impl World {
    /// A build that passed its paper window and may trade live.
    async fn new(answers: [Answer; 3]) -> Self {
        Self::with(answers, |_| {}).await
    }

    async fn with(answers: [Answer; 3], adjust: impl FnOnce(&mut TradingConfig)) -> Self {
        let script = Arc::new(Mutex::new(Script {
            prices: HashMap::from([("BTC/USDT", 50_000.0), (TOP, 100.0), (QUIET, 10.0)]),
            price_ages: HashMap::new(),
            price_list: PriceList {
                status: 200,
                retry_after: None,
            },
            octobot_prices: HashMap::new(),
            portfolio: cash_only(),
            answers,
            next: Default::default(),
            answer_delay: Duration::ZERO,
            when_asked: None,
            when_decided: None,
            failing: HashSet::new(),
            refused: None,
            unnamed: false,
            accepted: 200,
            open_orders: Vec::new(),
            page: None,
            trading_page: (200, ALL_PAIRS.to_vec()),
        }));
        let venue = MockServer::start().await;
        mount_octobot(&venue, &script).await;
        mount_venue_statistics(&venue, &script).await;

        let storage = tempfile::tempdir().unwrap();
        let file = |name: &str| storage.path().join(name).display().to_string();
        let mut gail = GailConfig::default();
        gail.storage.metrics_path = file("metrics.json");
        gail.storage.adaptive_schema_path = file("adaptive.json");
        gail.storage.api_issues_path = file("issues.json");
        gail.storage.llm_ledger_path = file("ledger.jsonl");
        gail.storage.trainer_output_path = file("training");
        let mut advisors = Vec::new();
        for index in 0..3 {
            let server = MockServer::start().await;
            mount_advisor(&server, &script, index).await;
            gail.providers.push(ProviderProfile {
                name: format!("Advisor{index}"),
                provider_type: "openai".to_string(),
                model: Some(format!("advisor-{index}")),
                base_url: Some(format!("{}/v1", server.uri())),
                api_key: Some("test-key".to_string()),
                weight: 1.0,
                ..ProviderProfile::default()
            });
            advisors.push(server);
        }

        let mut config = TradingConfig {
            enabled: true,
            octobot_base_url: venue.uri(),
            data_path: file("state.json"),
            live_execution_enabled: true,
            advisor_early_quorum: 3,
            ..TradingConfig::default()
        };
        adjust(&mut config);
        let state = SharedTradingState::new(1_000, 100);
        qualify_fixture_for_live(&state, &config).await;
        let service = GailService::new(gail).await.expect("service");
        let venue_tickers = VenueTickerClient::new(
            true,
            &HashMap::from(["binance", "bitget"].map(|name| (name.to_string(), venue.uri()))),
            120.0,
            PATIENCE_SECONDS,
            venue_tickers::DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
        );
        let quorum = config.advisor_early_quorum;
        let services = LoopServices {
            octobot: OctobotClient::new(&venue.uri(), None, PATIENCE_SECONDS)
                .with_market_screen(&[], Some(venue_tickers.clone())),
            venue_tickers,
            venue_assets: VenueAssetClient::disabled(),
            venue_candles: VenueCandleClient::disabled(),
            refiner: RefinerClient::new("http://127.0.0.1:9", None, 1.0),
            fuzzy_engine: Arc::new(FuzzyEngine::new()),
            advisor: TradingAdvisor::new(service.clone(), 30.0, 60.0, quorum, 8),
            decision_engine: Arc::new(DecisionEngine::new(config.fuzzy_weight)),
            market_data_lake: None,
        };
        Self {
            gail: service,
            services,
            script,
            venue,
            _advisors: advisors,
            _storage: storage,
            config,
            state,
        }
    }

    fn script(&self) -> std::sync::MutexGuard<'_, Script> {
        self.script.lock().unwrap()
    }

    /// One cycle of the evaluation loop, with the second round if it names a
    /// candidate.
    async fn evaluate(&self) {
        let candidate = self.first_round().await;
        self.second_rounds(candidate.into_iter().collect()).await;
    }

    /// An evaluation alone.
    async fn first_round(&self) -> Option<second_round::Candidate> {
        let data_path = PathBuf::from(&self.config.data_path);
        run_single_evaluation(
            &self.config,
            &self.state,
            EvaluationServices {
                services: self.services.borrowed(),
                data_path: &data_path,
                primary_advisory_task: &mut None,
            },
        )
        .await
    }

    /// A finished review hands its choices to the loop.
    async fn finish_review(&self, kind: MaintenanceKind, decisions: Vec<TradeDecision>) {
        let candidates = self.review_candidates(kind, decisions).await;
        self.second_rounds(candidates).await;
    }

    async fn review_candidates(
        &self,
        kind: MaintenanceKind,
        decisions: Vec<TradeDecision>,
    ) -> Vec<second_round::Candidate> {
        complete_maintenance_review(
            Ok(MaintenanceReviewResult {
                kind,
                decisions,
                model_fingerprint: self.services.advisor.qualification_fingerprint(),
            }),
            &self.config,
            &self.state,
            self.services.borrowed(),
        )
        .await
    }

    /// Start a second round about the first of `candidates`, as the loop does.
    async fn start_second_round(
        &self,
        candidates: Vec<second_round::Candidate>,
    ) -> second_round::SecondRounds {
        let config = Arc::new(self.config.clone());
        let mut rounds = second_round::SecondRounds::new();
        for candidate in candidates {
            rounds
                .offer(candidate, &config, &self.state, &self.services)
                .await;
        }
        rounds
    }

    /// Wait for the second answer and act on it.
    async fn end_second_round(&self, rounds: &mut second_round::SecondRounds) {
        let finished = rounds.wait_ready().await;
        let services = self.services.borrowed();
        let order = second_round::settle(finished, &self.config, &self.state, services).await;
        let hook = self.script().when_decided.take();
        if let Some(hook) = hook {
            hook();
        }
        if let Some(order) = order {
            order
                .place(services.octobot, &self.state, &self.config)
                .await;
        }
    }

    async fn second_rounds(&self, candidates: Vec<second_round::Candidate>) {
        let mut rounds = self.start_second_round(candidates).await;
        if rounds.is_pending() {
            self.end_second_round(&mut rounds).await;
        }
    }

    /// The orders OctoBot received, as "side SYMBOL".
    async fn orders(&self) -> Vec<String> {
        self.venue
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.method.as_str() == "POST")
            .filter(|request| request.url.path() == "/api/orders")
            .map(|request| {
                let text = String::from_utf8_lossy(&request.body).to_ascii_uppercase();
                let side = if text.contains("SELL") { "sell" } else { "buy" };
                let symbol = ["BTC/USDT", QUIET, TOP]
                    .into_iter()
                    .find(|symbol| text.contains(symbol))
                    .unwrap_or("?");
                format!("{side} {symbol}")
            })
            .collect()
    }

    /// The last order OctoBot received.
    async fn last_order(&self) -> Value {
        let requests = self.venue.received_requests().await.unwrap_or_default();
        let mut orders = requests.iter().rev();
        let order = orders.find(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/api/orders"
        });
        order.map_or(Value::Null, |request| request.body_json().unwrap())
    }

    /// The size of each order OctoBot received, in USD.
    async fn order_sizes(&self) -> Vec<f64> {
        self.venue
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.method.as_str() == "POST")
            .filter(|request| request.url.path() == "/api/orders")
            .map(|request| request.body_json::<Value>().unwrap()["amount_usd"].clone())
            .map(|size| size.as_f64().unwrap())
            .collect()
    }

    /// The daily close of `asset` is above its mean, or not.
    async fn set_trend(&self, asset: &str, up: bool) {
        let signal = if up {
            quantitative::regime::RegimeSignal::On
        } else {
            quantitative::regime::RegimeSignal::Off
        };
        let close = self
            .script()
            .prices
            .get(format!("{asset}/USDT").as_str())
            .copied();
        self.state.0.lock().await.regime_overlay.apply_evaluation(
            asset,
            Some("binance".to_string()),
            quantitative::regime::RegimeEvaluation {
                signal,
                as_of: Some(now_ts() - 3_600.0),
                close,
                completed_bars: 60,
                ..Default::default()
            },
            None,
            now_ts(),
        );
    }

    /// The orders the trend overlay wants now.
    async fn plan_trend(&self) -> Vec<TradeDecision> {
        plan_portfolio_pruning_cycle(&self.config, &self.state, self.services.borrowed(), false)
            .await
    }

    /// Hand trend orders to the loop.
    async fn order_trend(&self, planned: Vec<TradeDecision>) {
        let kind = MaintenanceKind::Pruning {
            signal_review: false,
        };
        self.finish_review(kind, planned).await;
    }

    async fn log(&self) -> String {
        self.state
            .0
            .lock()
            .await
            .activity_log
            .iter()
            .map(|entry| format!("{}: {}\n", entry.category, entry.message))
            .collect()
    }

    /// The market the last evaluation decided about.
    async fn evaluated_market(&self) -> String {
        self.state
            .0
            .lock()
            .await
            .activity_log
            .iter()
            .filter(|entry| entry.message.starts_with("Evaluated "))
            .filter_map(|entry| {
                entry.context["decisions"][0]["symbol"]
                    .as_str()
                    .map(str::to_string)
            })
            .next_back()
            .unwrap_or_default()
    }
}

/// What a review chose `age` seconds ago, at the price of that moment.
fn review_choice(action: TradeAction, symbol: &str, price: f64, age: f64) -> TradeDecision {
    let mut choice = TradeDecision::hold("chosen by a review");
    choice.action = action;
    choice.exchange = "binance".to_string();
    choice.symbol = symbol.to_string();
    choice.amount_usd = 10.0;
    choice.confidence = 0.9;
    choice.blended_signal = 0.8;
    choice.reference_price = Some(price);
    choice.created_at = now_ts() - age;
    choice.market_fetched_at = Some(now_ts() - age);
    choice.economics.expected_net_edge_bps = 150.0;
    choice.economics.required_net_edge_bps = 15.0;
    choice.economics.estimated_round_trip_cost_bps = 44.0;
    choice
}

fn all(answer: Answer) -> [Answer; 3] {
    [answer.clone(), answer.clone(), answer]
}

// -- the evaluation loop ----------------------------------------------------

#[tokio::test]
async fn the_loop_buys_the_coin_its_advisors_named_once() {
    let world = World::new(all(Answer::new(
        "strong_buy",
        "binance/QUIET/USDT",
        0.9,
        0.2,
    )))
    .await;
    world.evaluate().await;
    assert_eq!(world.evaluated_market().await, QUIET);
    assert_eq!(
        world.orders().await,
        ["buy QUIET/USDT"],
        "{}",
        world.log().await
    );
    assert_eq!(world.state.0.lock().await.evaluation_count, 1);

    // The same advice again within the lease is no second order.
    world.evaluate().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    assert_eq!(world.state.0.lock().await.evaluation_count, 2);
}

/// Three moderate votes for one coin are too weak to choose the market, so the
/// loop looks at the coin it ranks first. Their advice must not buy that one.
#[tokio::test]
async fn advice_for_one_coin_never_buys_the_coin_ranked_first() {
    let world = World::new(all(Answer::new("buy", QUIET, 0.75, 0.65))).await;
    world.evaluate().await;
    assert_eq!(world.evaluated_market().await, TOP);
    assert_eq!(world.orders().await, Vec::<String>::new());
    let log = world.log().await;
    assert!(
        log.contains(
            "3 recommendation(s) do not count towards binance/TOP/USDT: no advisor may move a coin it did not name (they said buy QUIET/USDT, buy QUIET/USDT, buy QUIET/USDT)"
        ),
        "{log}"
    );
}

/// The same three votes for the coin that is ranked first do count.
#[tokio::test]
async fn advisors_who_disagree_on_the_coin_do_not_add_up() {
    let named = |target: &str| Answer::new("strong_buy", target, 0.9, 0.2);
    let agreed = World::new(all(named(TOP))).await;
    agreed.evaluate().await;
    assert_eq!(agreed.orders().await, ["buy TOP/USDT"]);

    // One vote each for three coins: the average of the round still says
    // strong buy, the advice about any one of them does not.
    let split = World::new([named(TOP), named(QUIET), named("BTC/USDT")]).await;
    split.evaluate().await;
    assert_eq!(split.orders().await, Vec::<String>::new());
    let log = split.log().await;
    assert!(log.contains("2 recommendation(s) do not count"), "{log}");
}

/// How many convinced advisors of three it takes. An advisor who says hold
/// thins the signal out, but does not count as disagreement: two convinced
/// ones are enough, and even one, if it is certain enough to cover the costs.
#[tokio::test]
async fn advisors_who_hold_do_not_stop_the_convinced_ones() {
    let convinced = |confidence: f64, risk: f64| Answer::new("strong_buy", QUIET, confidence, risk);
    for (answers, orders) in [
        (
            [convinced(0.9, 0.2), convinced(0.9, 0.2), Answer::hold()],
            vec!["buy QUIET/USDT"],
        ),
        (
            [convinced(1.0, 0.0), Answer::hold(), Answer::hold()],
            vec!["buy QUIET/USDT"],
        ),
        (
            [convinced(0.9, 0.2), Answer::hold(), Answer::hold()],
            vec![],
        ),
    ] {
        let world = World::with(answers, |config| config.estimated_fee_bps = 20.0).await;
        world.evaluate().await;
        assert_eq!(world.orders().await, orders, "{}", world.log().await);
    }
}

/// Without news the advisors are asked all the same, and their advice counts:
/// Refiner may miss or refuse the collection (404) or wait for its database
/// (503).
#[tokio::test]
async fn a_round_without_news_still_orders() {
    for (status, error) in [(404, "index_not_found"), (503, "rag_metadata_unavailable")] {
        let service = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/rag/query"))
            .respond_with(ResponseTemplate::new(status).set_body_json(json!({"error": error})))
            .expect(1..)
            .mount(&service)
            .await;
        let mut world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
        world.services.refiner = RefinerClient::new(&service.uri(), None, 1.0);
        world.evaluate().await;
        assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{status}");
        let requests = service.received_requests().await.unwrap();
        assert!(
            requests
                .iter()
                .all(|request| request.url.path() == "/api/rag/query")
        );
    }
}

/// How long advice stays valid in the tests with a slower round. The order has
/// this long to follow in real time, so it must be ample for a busy machine.
const SLOW_ROUND_ADVICE_LIMIT: Duration = Duration::from_secs(10);

/// The round takes longer than advice stays valid. Its age counts from the
/// end of the round, against the price fetched at execution.
#[tokio::test]
async fn a_slow_round_is_as_fresh_as_its_end() {
    let world = World::with(all(Answer::new("strong_buy", QUIET, 0.9, 0.2)), |config| {
        config.advisory_ttl_seconds = SLOW_ROUND_ADVICE_LIMIT.as_secs_f64();
    })
    .await;
    world.script().answer_delay = SLOW_ROUND_ADVICE_LIMIT + Duration::from_secs(1);
    world.evaluate().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
}

/// A warning about the gate means that it stopped an order.
#[tokio::test]
async fn a_hold_over_the_risk_gate_is_no_warning() {
    let hold = Answer {
        risk: 0.8,
        ..Answer::hold()
    };
    let world = World::new(all(hold)).await;
    world.evaluate().await;
    let log = world.log().await;
    assert!(log.contains("No order to gate"), "{log}");
    assert!(!log.contains("Execution gated"), "{log}");
}

#[tokio::test]
async fn a_risk_score_over_the_gate_leaves_a_shadow_and_no_order() {
    let world = World::new(all(Answer::new("buy", QUIET, 0.98, 0.8))).await;
    world.evaluate().await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    let log = world.log().await;
    assert!(
        log.contains("Execution gated: Consensus risk too high"),
        "{log}"
    );
}

// -- a review's choice ------------------------------------------------------

#[tokio::test]
async fn an_old_review_choice_is_ordered_only_after_a_fresh_round() {
    let world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
    // Chosen 16 minutes ago at another price: worthless as it is.
    let choice = review_choice(TradeAction::Buy, QUIET, 9.0, 961.0);
    execute_if_warranted(
        &world.services.octobot,
        &choice,
        &world.state,
        &world.config,
        None,
    )
    .await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    assert!(world.log().await.contains("advisory expired"));

    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(
        world.orders().await,
        ["buy QUIET/USDT"],
        "{}",
        world.log().await
    );
    let current = world.state.0.lock().await;
    let order = current.outcome_ledger.observations.back().unwrap();
    let path = order.path.as_ref().unwrap();
    assert!(
        path.decision_age_seconds < world.config.advisory_ttl_seconds,
        "the age counts from the second round: {path:?}"
    );
    assert!((order.entry_price - 10.0).abs() < 1e-9, "today's price");
}

#[tokio::test]
async fn a_slow_fresh_round_is_as_fresh_as_its_end() {
    let world = World::with(all(Answer::new("strong_buy", QUIET, 0.9, 0.2)), |config| {
        config.advisory_ttl_seconds = SLOW_ROUND_ADVICE_LIMIT.as_secs_f64();
    })
    .await;
    world.script().answer_delay = SLOW_ROUND_ADVICE_LIMIT + Duration::from_secs(1);
    let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
}

/// Every way a fresh look can fail to support the choice, with its reason.
#[tokio::test]
async fn a_choice_the_fresh_look_does_not_support_is_dropped_with_the_reason() {
    type Change = fn(&mut Script);
    let cases: [(&str, Change, &str); 6] = [
        (
            "the advisors changed their mind",
            |script| script.answers = all(Answer::hold()),
            "the second round says hold",
        ),
        (
            "the advisors now want to sell it",
            |script| script.answers = all(Answer::new("strong_sell", QUIET, 0.9, 0.2)),
            "the second round says",
        ),
        (
            "the advisors now name another coin",
            |script| script.answers = all(Answer::new("strong_buy", TOP, 0.9, 0.2)),
            "the second round says hold",
        ),
        (
            "only one advisor still names it",
            |script| {
                let named = |target: &str| Answer::new("strong_buy", target, 0.9, 0.2);
                script.answers = [named(QUIET), named(TOP), named(TOP)];
            },
            "second",
        ),
        (
            "there is no price",
            |script| {
                script.prices.remove(QUIET);
            },
            "no current price",
        ),
        (
            "it was bought meanwhile",
            |script| script.portfolio = holding("QUIET", 10.0, 100.0),
            "held or excluded",
        ),
    ];
    for (case, change, reason) in cases {
        let world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
        change(&mut world.script());
        let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
        world
            .finish_review(MaintenanceKind::Discovery, vec![choice])
            .await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{case}");
        let log = world.log().await;
        assert!(
            log.contains("Discovery choice buy binance/QUIET/USDT dropped: ")
                && log.contains(reason),
            "{case}: {log}"
        );
    }
}

#[tokio::test]
async fn the_risk_gate_judges_the_fresh_round() {
    let world = World::with(all(Answer::new("strong_buy", QUIET, 0.98, 0.8)), |config| {
        config.token_discovery_min_composite_score = 0.2
    })
    .await;
    let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    let log = world.log().await;
    let current = world.state.0.lock().await;
    let shadows = &current.evidence.shadow_outcomes.observations;
    assert_eq!(shadows.len(), 1, "the order the gate stopped: {log}");
    assert_eq!(shadows[0].source, "gated_shadow");
}

#[tokio::test]
async fn one_coin_chosen_twice_is_one_order() {
    let world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
    let choice = || review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice(), choice()])
        .await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    // The loop and another review follow at once.
    world.evaluate().await;
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice()])
        .await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
}

#[tokio::test]
async fn a_confirmed_choice_still_respects_the_venue_minimum() {
    let mut world = World::with(all(Answer::new("strong_buy", QUIET, 0.9, 0.2)), |config| {
        config.micro_trade_max_usd = 5.0;
    })
    .await;
    world.services.octobot = world.services.octobot.clone().with_venue_order_rules(
        venue_order_rules::VenueOrderRules::new(
            false,
            &HashMap::new(),
            &HashMap::from([("binance".to_string(), 10.0)]),
            1.0,
        ),
    );
    let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    let log = world.log().await;
    assert!(log.contains("below the venue minimum order size"), "{log}");
}

#[tokio::test]
async fn pruning_sells_only_what_is_still_held() {
    let sell = || review_choice(TradeAction::Sell, QUIET, 10.0, 961.0);
    let kind = MaintenanceKind::Pruning {
        signal_review: true,
    };
    let world = World::with(all(Answer::new("strong_sell", QUIET, 0.9, 0.2)), |config| {
        config.portfolio_pruning_min_composite_score = 0.3
    })
    .await;
    world.finish_review(kind, vec![sell()]).await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    let log = world.log().await;
    assert!(log.contains("not held"), "{log}");

    world.script().portfolio = holding("QUIET", 2.0, 20.0);
    world.finish_review(kind, vec![sell()]).await;
    assert_eq!(
        world.orders().await,
        ["sell QUIET/USDT"],
        "{}",
        world.log().await
    );
}

/// The review's own minimum score applies to the second round as well.
#[tokio::test]
async fn a_choice_whose_fresh_score_is_too_low_is_dropped() {
    let pruning = MaintenanceKind::Pruning {
        signal_review: true,
    };
    let cases = [
        (MaintenanceKind::Discovery, TradeAction::Buy, "strong_buy"),
        (pruning, TradeAction::Sell, "strong_sell"),
    ];
    for (kind, action, answer) in cases {
        for (minimum, ordered) in [(0.2, true), (0.99, false)] {
            let world = World::with(all(Answer::new(answer, QUIET, 0.9, 0.2)), |config| {
                config.token_discovery_min_composite_score = minimum;
                config.portfolio_pruning_min_composite_score = minimum;
            })
            .await;
            if matches!(action, TradeAction::Sell) {
                world.script().portfolio = holding("QUIET", 2.0, 20.0);
            }
            let choice = review_choice(action.clone(), QUIET, 10.0, 961.0);
            world.finish_review(kind, vec![choice]).await;
            let log = world.log().await;
            assert_eq!(world.orders().await.len(), usize::from(ordered), "{log}");
            assert_eq!(log.contains("is below 0.990"), !ordered, "{log}");
        }
    }
}

#[test]
fn a_plan_stops_on_pause_override_and_another_model() {
    let mut state = TradingState::new(10, 10);
    let model = Some("model-a");
    assert_eq!(plan_stopped(&state, model, model), None);
    assert_eq!(plan_stopped(&state, None, None), None);
    for running in [Some("model-b"), None] {
        assert_eq!(
            plan_stopped(&state, model, running),
            Some("the trading model changed")
        );
    }
    state.pending_override = Some(operator_buys_top());
    assert_eq!(
        plan_stopped(&state, model, model),
        Some("an operator override is pending")
    );
    state.paused = true;
    assert_eq!(
        plan_stopped(&state, model, model),
        Some("trading was paused")
    );
}

fn operator_buys_top() -> TradeOverride {
    TradeOverride {
        action: TradeAction::Buy,
        exchange: Some("binance".to_string()),
        symbol: Some(TOP.to_string()),
        amount_usd: Some(10.0),
        reason: None,
        issued_at: now_ts(),
        issued_by: "operator".to_string(),
    }
}

/// An operator override that arrives while a review is asking its advisors
/// belongs to the evaluation loop: the review neither uses it nor orders.
#[tokio::test]
async fn an_override_arriving_mid_review_waits_for_the_loop() {
    let world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
    let arrive = |world: &World| {
        let state = world.state.clone();
        world.script().when_asked = Some(Box::new(move || {
            futures::executor::block_on(state.0.lock()).pending_override =
                Some(operator_buys_top());
        }));
    };

    // While discovery scores its candidates ...
    arrive(&world);
    let planned =
        plan_non_portfolio_discovery_cycle(&world.config, &world.state, world.services.borrowed())
            .await;
    assert!(world.state.0.lock().await.pending_override.is_some());
    if let Some(choice) = &planned {
        assert!(!choice.override_applied);
        assert_ne!(choice.symbol, TOP, "the override's coin");
    }

    // ... and while its choice is being confirmed.
    world.state.0.lock().await.pending_override = None;
    arrive(&world);
    let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(world.orders().await, Vec::<String>::new());
    assert!(world.state.0.lock().await.pending_override.is_some());
    let log = world.log().await;
    assert!(
        log.contains("stopped during the second round: an operator override is pending"),
        "{log}"
    );

    // The loop then attempts it, once.
    world.script().answers = all(Answer::hold());
    world.evaluate().await;
    world.evaluate().await;
    assert_eq!(
        world.orders().await,
        ["buy TOP/USDT"],
        "{}",
        world.log().await
    );
    assert!(world.state.0.lock().await.pending_override.is_none());
}

// -- the age limits ---------------------------------------------------------

/// No order, live or on paper, uses advice or a price older than its limit.
#[tokio::test]
async fn nothing_older_than_its_limit_reaches_an_order() {
    let limits = TradingConfig::default();
    let (advice, price) = (
        limits.advisory_ttl_seconds,
        limits.market_snapshot_ttl_seconds,
    );
    let cases = [
        (0.0, 0.0, None),
        (advice - 5.0, price - 5.0, None),
        (advice + 1.0, 0.0, Some("advisory expired")),
        (0.0, price + 1.0, Some("source market snapshot expired")),
        (advice + 1.0, price + 1.0, Some("advisory expired")),
    ];
    for live in [true, false] {
        for (advice_age, price_age, refusal) in cases {
            let world = World::with(all(Answer::hold()), |config| {
                config.live_execution_enabled = live;
                config.live_execution_auto_gate_enabled = live;
            })
            .await;
            let mut decision = review_choice(TradeAction::Buy, QUIET, 10.0, advice_age);
            decision.market_fetched_at = Some(now_ts() - price_age);
            let outcome = execute_if_warranted(
                &world.services.octobot,
                &decision,
                &world.state,
                &world.config,
                None,
            )
            .await;
            let case = format!("live {live}, advice {advice_age} s, price {price_age} s");
            let log = world.log().await;
            match refusal {
                Some(reason) => {
                    assert!(matches!(outcome, ExecutionOutcome::NotExecuted), "{case}");
                    assert!(log.contains(reason), "{case}: {log}");
                    assert_eq!(world.orders().await, Vec::<String>::new(), "{case}");
                }
                None if live => assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{case}"),
                None => {
                    assert!(matches!(outcome, ExecutionOutcome::Paper { .. }), "{case}");
                    assert_eq!(world.orders().await, Vec::<String>::new(), "{case}");
                }
            }
        }
    }
}

// -- no second order before the holdings show the first ---------------------

const WAITS: &str = "Trade held until the next cycle";

fn holdings(coins: &[(&str, f64, f64)]) -> Value {
    let mut all = cash_only();
    for (asset, amount, value_usd) in coins {
        all[*asset] = holding(asset, *amount, *value_usd)[*asset].clone();
    }
    all
}

/// The trend rule may trade, and no other limit on repeated orders is left.
fn trend_overlay(config: &mut TradingConfig) {
    config.quantitative.regime_overlay = quantitative::regime::RegimeOverlayConfig {
        enabled: true,
        mode: quantitative::regime::RegimeOverlayMode::Live,
        exit_order_max_usd: 50.0,
        ..Default::default()
    };
    config.execution_lease_seconds = 0.0;
    config.min_trade_interval_seconds = 0;
}

async fn waiting_orders(world: &World) -> Vec<order_hold::WaitingOrders> {
    let current = world.state.0.lock().await;
    current.status_snapshot(true).waiting_orders
}

/// The warnings about orders that wait.
async fn warnings(world: &World) -> Vec<String> {
    let current = world.state.0.lock().await;
    let entries = current.activity_log.iter();
    entries
        .filter(|entry| entry.level == "warn" && entry.message.contains("rder"))
        .filter(|entry| entry.message.contains(" since 20"))
        .map(|entry| entry.message.clone())
        .collect()
}

/// A clear purchase of one coin does not hold up the sale of another.
#[tokio::test]
async fn after_a_clear_order_only_its_own_coin_waits() {
    let world = World::with(
        all(Answer::new("strong_buy", QUIET, 0.9, 0.2)),
        trend_overlay,
    )
    .await;
    world.script().portfolio = holding("TOP", 0.4, 40.0);
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    let sent = ["buy QUIET/USDT", "sell TOP/USDT"];
    assert_eq!(world.orders().await, sent, "{}", world.log().await);
    assert!(waiting_orders(&world).await.iter().all(|w| !w.every_coin));

    // The same coin again, while the holdings do not show the first purchase.
    let again = review_choice(TradeAction::Buy, QUIET, 10.0, 0.0);
    world
        .finish_review(MaintenanceKind::Discovery, vec![again])
        .await;
    let log = world.log().await;
    assert_eq!(world.orders().await, sent, "{log}");
    assert!(
        log.contains(&format!(
            "{WAITS}: buy binance/QUIET/USDT: the last buy of QUIET was answered and the holdings were not read again yet"
        )),
        "{log}"
    );

    world.script().portfolio = holding("QUIET", 2.5, 25.0);
    world.script().answers = all(Answer::hold());
    world.evaluate().await;
    let waiting = waiting_orders(&world).await;
    assert!(waiting.is_empty(), "{waiting:?}: {}", world.log().await);
    assert_eq!(warnings(&world).await, Vec::<String>::new());
}

/// An unclear purchase holds up the whole venue. The trend rule's sale waits
/// there, and every cycle says so until the holdings are read.
#[tokio::test]
async fn after_an_unclear_order_the_venue_waits_and_every_cycle_says_so() {
    let world = World::with(
        all(Answer::new("strong_buy", QUIET, 0.9, 0.2)),
        trend_overlay,
    )
    .await;
    world.script().portfolio = holding("TOP", 0.4, 40.0);
    world.script().failing.insert(ORDER);
    world.evaluate().await;
    world.script().answers = all(Answer::hold());
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
    assert!(
        log.contains(&format!("{WAITS}: sell binance/TOP/USDT")),
        "{log}"
    );
    let since = waiting_orders(&world).await[0].since;

    let broken = [
        (REFRESH, "OctoBot's refresh failed: HTTP 500;"),
        (REFRESH, "OctoBot's refresh failed: HTTP 500;"),
        (HOLDINGS, "OctoBot gave no holdings;"),
        (OPEN_ORDERS, "OctoBot gave no list of open orders;"),
    ];
    for (cycle, (broken, kind)) in broken.into_iter().enumerate() {
        world.script().failing = HashSet::from([broken]);
        world.evaluate().await;
        // Everything works again when the sale is due: too late.
        world.script().failing.clear();
        world.order_trend(world.plan_trend().await).await;
        assert_eq!(world.orders().await, ["buy QUIET/USDT"]);

        let warnings = warnings(&world).await;
        assert_eq!(warnings.len(), cycle + 1, "{warnings:?}");
        let last = &warnings[cycle];
        assert!(
            last.starts_with("Every order on binance waits (last order: QUIET) since 20")
                && last.contains("the last buy of QUIET had no clear answer")
                && last.contains(&format!("could not be read again: {kind}"))
                && last.ends_with("the trend rule's sale of TOP is among them"),
            "{last}"
        );
        let waiting = waiting_orders(&world).await;
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].exchange.as_deref(), Some("binance"));
        assert_eq!(waiting[0].coin.as_deref(), Some("QUIET"));
        assert!(waiting[0].every_coin && waiting[0].since == since);
        assert_eq!(waiting[0].trend_sales, ["TOP"]);
        assert!(!json!(waiting).to_string().contains(DETAILS));
    }

    world.script().portfolio = holdings(&[("TOP", 0.4, 40.0), ("QUIET", 2.5, 25.0)]);
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    assert_eq!(
        world.orders().await,
        ["buy QUIET/USDT", "sell TOP/USDT"],
        "{}",
        world.log().await
    );
    // The venue is free again. Only the first coin waits, for the sale.
    let warnings = warnings(&world).await;
    assert_eq!(warnings.len(), 5);
    assert!(
        warnings[4].starts_with("Orders of QUIET on binance wait since 20")
            && warnings[4].ends_with("the orders that waited for it go first: TOP"),
        "{}",
        warnings[4]
    );
}

/// The advisors want QUIET in every cycle and it never gets a clear answer.
/// Advised orders come before the review of the trend rule, so QUIET is always
/// tried first. The sale of TOP goes out in the third cycle at the latest, or
/// in the fourth if the review runs only every second cycle.
#[tokio::test]
async fn a_coin_without_a_clear_answer_does_not_keep_a_sale_waiting() {
    let cases: [(&[usize], usize, &[usize]); 3] = [
        (&[1, 2, 3, 4, 5, 6], 3, &[1, 4, 6]),
        (&[1, 3, 5], 3, &[1, 4, 6]),
        (&[2, 4, 6], 4, &[1, 5]),
    ];
    for (reviews, sale, tries) in cases {
        let world = World::with(
            all(Answer::new("strong_buy", QUIET, 0.9, 0.2)),
            trend_overlay,
        )
        .await;
        world.script().portfolio = holding("TOP", 0.4, 40.0);
        world.script().refused = Some((QUIET, 500));
        let count = async |order: &str| {
            let orders = world.orders().await;
            orders.iter().filter(|sent| *sent == order).count()
        };
        let (mut tried, mut sold) = (Vec::new(), Vec::new());
        for cycle in 1..=6 {
            let before = count("buy QUIET/USDT").await;
            world.evaluate().await;
            if count("buy QUIET/USDT").await > before {
                tried.push(cycle);
            }
            if !reviews.contains(&cycle) {
                continue;
            }
            let before = count("sell TOP/USDT").await;
            world.set_trend("TOP", false).await;
            world.order_trend(world.plan_trend().await).await;
            if count("sell TOP/USDT").await > before {
                sold.push(cycle);
                world.script().portfolio = cash_only();
            }
        }
        let log = world.log().await;
        assert_eq!(sold, [sale], "reviews {reviews:?}: {log}");
        assert_eq!(tried, tries, "reviews {reviews:?}: {log}");
    }
}

/// The advisors want QUIET in every cycle and OctoBot refuses it every time.
/// That is no order without an answer: only QUIET waits, nothing is booked and
/// no lease stays. The third refusal in a row gets one line of its own.
#[tokio::test]
async fn a_refused_order_holds_up_nothing_else_and_does_not_go_unnoticed() {
    for (status, cycles) in [(400, 12), (422, 8)] {
        let world = World::with(
            all(Answer::new("strong_buy", QUIET, 0.9, 0.2)),
            trend_overlay,
        )
        .await;
        world.script().portfolio = holding("TOP", 0.4, 40.0);
        world.script().refused = Some((QUIET, status));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        world.order_trend(world.plan_trend().await).await;
        let log = world.log().await;
        let sent = ["buy QUIET/USDT", "sell TOP/USDT"];
        assert_eq!(world.orders().await, sent, "HTTP {status}: {log}");
        world.script().portfolio = cash_only();

        for cycle in 2..=cycles {
            world.evaluate().await;
            let orders = world.orders().await;
            let refused = orders
                .iter()
                .filter(|sent| *sent == "buy QUIET/USDT")
                .count();
            let log = world.log().await;
            let each = log.matches("buy order refused, no order exists: binance/QUIET/USDT");
            assert_eq!(each.count(), refused, "HTTP {status}, cycle {cycle}: {log}");
            let rows: Vec<_> = log
                .lines()
                .filter(|line| line.contains("in a row"))
                .collect();
            assert_eq!(
                rows.len(),
                usize::from(refused >= 3),
                "cycle {cycle}: {log}"
            );
            for row in rows {
                assert!(
                    row.starts_with(
                        "execute: Every buy order of QUIET on binance has been refused since 20"
                    ) && row.contains(", 3 in a row. ")
                        && row.contains(REFUSED),
                    "{row}"
                );
            }
            assert!(!log.contains("acknowledgement was uncertain"), "{log}");
            let current = world.state.0.lock().await;
            assert!(current.in_flight_order_intents.is_empty(), "{log}");
            // The stand-in gives every order the same id, and the history
            // lists an id once; the recent trades count each.
            assert_eq!(current.recent_trades.len(), 1, "only the sale: {log}");
        }
        let orders = world.orders().await;
        assert!(orders.len() >= 1 + 3, "HTTP {status}: {orders:?}");
        assert!(waiting_orders(&world).await.iter().all(|w| !w.every_coin));

        // The first accepted order ends the row.
        world.script().refused = None;
        for _ in 0..2 {
            world.evaluate().await;
        }
        let log = world.log().await;
        assert_eq!(world.state.0.lock().await.recent_trades.len(), 2, "{log}");
        // So the next line comes after three more refusals, not before.
        world.script().refused = Some((QUIET, status));
        let before = world.orders().await.len();
        for cycle in 1..=8 {
            world.evaluate().await;
            let refused = world.orders().await.len() - before;
            let log = world.log().await;
            assert_eq!(
                log.matches(", 3 in a row. ").count(),
                1 + usize::from(refused >= 3),
                "HTTP {status}, cycle {cycle}, {refused} refused: {log}"
            );
        }
        let orders = world.orders().await;
        assert!(orders.len() >= before + 3, "HTTP {status}: {orders:?}");
    }
}

/// A sale names the quantity, worked out from the holding that was read right
/// before it. A purchase names only the amount.
#[tokio::test]
async fn a_sale_names_its_quantity_and_a_purchase_its_amount() {
    // (held, its value, what is sold of it at most 50 USD a time)
    for (held, value, quantity) in [
        // All of it.
        (0.4, 40.0, 0.4),
        // The first stage of a larger holding.
        (0.8, 80.0, 0.5),
        // OctoBot values it lower than the market does. The market decides.
        (0.4, 38.0, 0.4),
    ] {
        let case = format!("{held} for {value}");
        let world = World::with(all(Answer::hold()), trend_overlay).await;
        world.set_portfolio(holding("TOP", held, value));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        world.order_trend(world.plan_trend().await).await;
        let order = world.last_order().await;
        let log = world.log().await;
        assert_eq!(order["side"], "sell", "{case}: {log}");
        let named = order["quantity"].as_f64().unwrap();
        assert_eq!(named, quantity, "{case}: {order}");
        let amount_usd = order["amount_usd"].as_f64().unwrap();
        assert!((named * 100.0 - amount_usd).abs() < 0.0101, "{case}");
    }
    let world = World::new(wants(QUIET)).await;
    world.evaluate().await;
    let order = world.last_order().await;
    assert_eq!(order["side"], "buy", "{}", world.log().await);
    assert!(order["quantity"].is_null(), "{order}");
}

/// The price moves between the plan and the order. A sale that was sized on the
/// holding keeps its quantity.
#[tokio::test]
async fn a_sale_keeps_its_quantity_when_the_price_moves() {
    // The trend rule plans at 100 USD: all of a holding, and the first stage.
    for (held, quantity) in [(0.4, 0.4), (0.8, 0.5)] {
        for price in [99.9, 110.0] {
            let world = World::with(all(Answer::hold()), trend_overlay).await;
            world.set_portfolio(holding("TOP", held, held * 100.0));
            world.evaluate().await;
            world.set_trend("TOP", false).await;
            let planned = world.plan_trend().await;
            world.set_portfolio(holding("TOP", held, held * price));
            world.script().prices.insert(TOP, price);
            world.order_trend(planned).await;
            let order = world.last_order().await;
            let case = format!("{held} at {price}: {order}, {}", world.log().await);
            assert_eq!(order["side"], "sell", "{case}");
            assert_eq!(order["quantity"].as_f64(), Some(quantity), "{case}");
        }
    }
    // A review sells all of a holding. The price rises after the second round.
    let world = World::with(all(Answer::new("strong_sell", QUIET, 0.9, 0.2)), |config| {
        config.portfolio_pruning_min_composite_score = 0.3
    })
    .await;
    world.set_portfolio(holding("QUIET", 2.0, 20.0));
    world.when_decided(|script| {
        script.portfolio = holding("QUIET", 2.0, 22.0);
        script.prices.insert(QUIET, 11.0);
    });
    let kind = MaintenanceKind::Pruning {
        signal_review: true,
    };
    let choice = review_choice(TradeAction::Sell, QUIET, 10.0, 961.0);
    world.finish_review(kind, vec![choice]).await;
    let order = world.last_order().await;
    let case = format!("{order}, {}", world.log().await);
    assert_eq!(order["side"], "sell", "{case}");
    assert_eq!(order["quantity"].as_f64(), Some(2.0), "{case}");
}

/// OctoBot accepts an order without its id. One that is then in the list may be
/// another one: the order is not booked, and the whole venue waits.
#[tokio::test]
async fn an_order_without_an_id_is_unclear() {
    let world = World::with(
        all(Answer::new("strong_buy", QUIET, 0.9, 0.2)),
        trend_overlay,
    )
    .await;
    world.script().portfolio = holding("TOP", 0.4, 40.0);
    world.script().unnamed = true;
    world.evaluate().await;
    let log = world.log().await;
    assert!(log.contains("acknowledgement was uncertain"), "{log}");
    assert!(world.state.0.lock().await.trade_history.is_empty());
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
    let waiting = waiting_orders(&world).await;
    assert!(waiting.len() == 1 && waiting[0].every_coin, "{waiting:?}");
    assert_eq!(waiting[0].trend_sales, ["TOP"]);
}

/// Without a request nothing waits. The holdings are read from the exchanges
/// once in each cycle, and if that fails no order waits for it either.
#[tokio::test]
async fn without_a_request_nothing_waits() {
    let world = World::new(all(Answer::hold())).await;
    for cycle in 1..=3 {
        if cycle == 3 {
            world.script().failing.insert(REFRESH);
        }
        world.evaluate().await;
        let requests = world.venue.received_requests().await.unwrap();
        let refreshes = requests
            .iter()
            .filter(|request| request.url.path() == "/api/refresh_portfolio");
        assert_eq!(refreshes.count(), cycle);
        assert!(waiting_orders(&world).await.is_empty());
        assert_eq!(warnings(&world).await, Vec::<String>::new());
    }
}

/// Two coins turn down and the answer to the first sale is lost. The second
/// waits without the delay of a failed attempt, and is sized anew.
#[tokio::test]
async fn a_trend_sale_that_waited_is_planned_anew() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    world.script().portfolio = holdings(&[("TOP", 0.4, 40.0), ("QUIET", 4.0, 40.0)]);
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.set_trend("QUIET", false).await;
    let planned = world.plan_trend().await;
    assert_eq!(planned.len(), 2, "{}", world.log().await);
    let first = format!("sell {}", planned[0].symbol);
    let second = format!("sell {}", planned[1].symbol);
    world.script().failing.insert(ORDER);
    world.order_trend(planned.clone()).await;
    assert_eq!(world.orders().await, [first.clone()]);

    // The first was filled after all, and part of the second coin is gone.
    world.script().failing.clear();
    world.script().portfolio = if planned[0].symbol == TOP {
        holdings(&[("QUIET", 3.0, 30.0)])
    } else {
        holdings(&[("TOP", 0.3, 30.0)])
    };
    world.evaluate().await;
    // What was planned on the older holdings stays out.
    world.order_trend(planned).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, [first.clone()], "{log}");
    assert!(log.contains("it was planned before the holdings were read again"));
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, [first, second], "{log}");
    assert!(world.order_sizes().await[1] <= 30.0, "today's holding");
}

/// A stop order was placed by hand and is listed as a market order while it
/// rests. The stages of a trend sale go out all the same.
#[tokio::test]
async fn an_order_placed_by_hand_does_not_hold_up_a_trend_sale() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    world.script().open_orders = vec![json!({
        "id": "by hand", "exchange": "binance", "symbol": TOP,
        "type": "SELL MARKET", "amount": "0.1", "price": "80"
    })];
    world.script().portfolio = holding("TOP", 0.6, 60.0);
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    world.script().portfolio = holding("TOP", 0.1, 10.0);
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["sell TOP/USDT"; 2], "{log}");
    assert_eq!(warnings(&world).await, Vec::<String>::new());
}

/// The case behind the rule. A repurchase is filled but its answer is lost.
/// The holdings cannot be read when the next one is planned, and can be read
/// again when it is ordered: the plan would buy the same coins twice.
#[tokio::test]
async fn a_filled_repurchase_is_not_repeated_from_old_holdings() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    let retry_delay_over = async || {
        let mut current = world.state.0.lock().await;
        current.regime_overlay.record_attempt("TOP", true, 0.0);
    };
    world.script().portfolio = holding("TOP", 0.2, 20.0);
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);
    world.script().portfolio = cash_only();
    world.evaluate().await;

    world.set_trend("TOP", true).await;
    world.script().failing.insert(ORDER);
    world.order_trend(world.plan_trend().await).await;
    let sent = ["sell TOP/USDT", "buy TOP/USDT"];
    assert_eq!(world.orders().await, sent, "{}", world.log().await);

    world.script().portfolio = holding("TOP", 0.2, 20.0);
    world.script().failing = HashSet::from([HOLDINGS]);
    world.evaluate().await;
    retry_delay_over().await;
    let planned = world.plan_trend().await;
    assert_eq!(planned.len(), 1, "the old holdings still call for it");
    world.script().failing.clear();
    world.order_trend(planned).await;
    assert_eq!(world.orders().await, sent, "{}", world.log().await);

    // Read again, the coins are there and nothing is left to buy.
    world.evaluate().await;
    retry_delay_over().await;
    assert!(world.plan_trend().await.is_empty());
}

/// The first order was never created. What waited for it goes after a full
/// cycle without a change.
#[tokio::test]
async fn an_order_never_created_holds_up_the_next_one_for_a_full_cycle() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    world.script().portfolio = holdings(&[("TOP", 0.4, 40.0), ("QUIET", 4.0, 40.0)]);
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.set_trend("QUIET", false).await;
    world.script().failing.insert(ORDER);
    world.order_trend(world.plan_trend().await).await;
    world.script().failing.clear();
    // The first new reading may simply be too early.
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await.len(), 1, "{log}");
    let warnings = warnings(&world).await;
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("the new holdings do not show it yet"));
    // The second one is a full cycle later.
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await.len(), 2, "{log}");
}

/// A restart forgets the holdings and what was ordered. The first reading is
/// a new one, no order goes out before it, and nothing is saved for this.
#[tokio::test]
async fn after_a_restart_the_first_order_waits_for_a_new_reading() {
    let mut world = World::new(all(Answer::new("strong_buy", QUIET, 0.9, 0.2))).await;
    let data_path = PathBuf::from(&world.config.data_path);
    world.script().failing.insert(ORDER);
    world.evaluate().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    world.state.persist(&data_path).await;
    let saved = std::fs::read_to_string(&data_path).unwrap();
    for name in ["order_hold", "waiting_orders", "holdings_reading"] {
        assert!(!saved.contains(name), "{name}");
    }

    world.state = SharedTradingState::new(1_000, 100);
    world.state.restore(&data_path).await;
    assert!(world.state.0.lock().await.current_portfolio.is_none());
    world.script().answers = all(Answer::new("strong_buy", TOP, 0.9, 0.2));
    world.script().failing = HashSet::from([REFRESH]);
    // Everything works again when the purchase is due: too late.
    world.when_decided(|script| script.failing.clear());
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
    assert!(log.contains(WAITS), "{log}");
    let warnings = warnings(&world).await;
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].starts_with("Every order waits since 20"));

    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(
        world.orders().await,
        ["buy QUIET/USDT", "buy TOP/USDT"],
        "{log}"
    );
}

/// Gail is replaced by another version while a sale is under way. The new one
/// reads the same state file. It sends nothing for that coin while the order is
/// open, nothing if it was filled, and one sale if it never was.
#[tokio::test]
async fn an_order_under_way_at_a_restart_is_not_repeated() {
    for (status, filled) in [(200, true), (202, true), (500, true), (500, false)] {
        let case = format!("HTTP {status}, filled in the end: {filled}");
        let mut world = World::with(all(Answer::hold()), trend_overlay).await;
        let data_path = PathBuf::from(&world.config.data_path);
        world.set_portfolio(holding("TOP", 0.4, 40.0));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        if status == 500 {
            world.script().refused = Some((TOP, 500));
        } else {
            world.script().accepted = status;
        }
        world.order_trend(world.plan_trend().await).await;
        assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}");

        // The order is at the venue, which holds the coins back for it.
        let mut held_back = holding("TOP", 0.4, 40.0);
        for balance in ["/TOP".to_string(), "/TOP/exchanges/binance".to_string()] {
            let balance = held_back.pointer_mut(&balance).unwrap();
            balance["free"] = json!(0.0);
            balance["locked"] = json!(0.4);
        }
        world.set_portfolio(held_back);
        world.script().refused = None;
        world.script().open_orders = vec![json!({
            "id": "under-way", "exchange": "binance", "symbol": TOP, "side": "sell",
            "type": "SELL MARKET", "amount": 0.4, "status": "open", "timestamp": now_ts()
        })];
        world.state.persist(&data_path).await;
        world.state = SharedTradingState::new(1_000, 100);
        world.state.restore(&data_path).await;
        let sell = async || {
            let mut current = world.state.0.lock().await;
            current.regime_overlay.record_attempt("TOP", true, 0.0);
            drop(current);
            world.set_trend("TOP", false).await;
            world.order_trend(world.plan_trend().await).await;
        };
        // Before the first reading, and after it.
        sell().await;
        for _ in 0..2 {
            world.evaluate().await;
            sell().await;
            let log = world.log().await;
            assert_eq!(world.orders().await.len(), 1, "{case}, open: {log}");
        }

        world.script().open_orders = Vec::new();
        world.set_portfolio(if filled {
            cash_only()
        } else {
            holding("TOP", 0.4, 40.0)
        });
        world.evaluate().await;
        sell().await;
        let log = world.log().await;
        let orders = world.orders().await.len();
        assert_eq!(orders, 1 + usize::from(!filled), "{case}: {log}");
    }
}

/// Mixed rounds of advice, alone and after an earlier request on the venue:
/// the rule may delay the same order, never add or enlarge one.
#[tokio::test]
async fn the_rule_only_holds_orders_back() {
    let vote = |action, target| Answer::new(action, target, 0.9, 0.2);
    let (top, quiet) = (vote("strong_buy", TOP), vote("strong_buy", QUIET));
    let sell = vote("strong_sell", TOP);
    let rounds = [
        all(top.clone()),
        all(quiet.clone()),
        all(sell.clone()),
        [top.clone(), top.clone(), quiet.clone()],
        [top.clone(), quiet.clone(), Answer::hold()],
        [quiet.clone(), quiet.clone(), sell.clone()],
        [sell.clone(), sell.clone(), quiet.clone()],
        all(Answer::hold()),
    ];
    let start = async |answers: &[Answer; 3]| {
        let world = World::new(answers.clone()).await;
        world.script().portfolio = holding("TOP", 0.5, 50.0);
        world
    };
    let sent = async |world: &World| (world.orders().await, world.order_sizes().await);
    let mut ordered = 0;
    for (number, answers) in rounds.iter().enumerate() {
        let free = start(answers).await;
        free.evaluate().await;
        let expected = sent(&free).await;
        let without = free.log().await;
        ordered += expected.0.len();

        for clear in [true, false] {
            let world = start(answers).await;
            {
                let mut current = world.state.0.lock().await;
                let hold = &mut current.order_hold;
                hold.requested("binance", "BTC/USDT", "sell", None, &[]);
                if clear {
                    hold.answered("binance", "BTC/USDT", None);
                }
            }
            world.evaluate().await;
            if !clear {
                assert_eq!(world.orders().await, Vec::<String>::new(), "round {number}");
                world.evaluate().await;
            }
            let log = world.log().await;
            assert_eq!(
                sent(&world).await,
                expected,
                "round {number}, {clear}: {log}\nwithout the rule: {without}"
            );
        }
    }
    assert!(ordered >= 3, "rounds that order: {ordered}");
}

// -- limits from the holdings, again right before a purchase ----------------

/// Coins by venue: (venue, coin, amount, value in USD).
fn book(entries: &[(&str, &str, f64, f64)]) -> Value {
    let mut all = json!({});
    for (venue, asset, amount, value_usd) in entries {
        let balance = json!({"free": amount, "total": amount, "value_usd": value_usd});
        assert!(all[asset].is_null(), "one venue for each coin");
        all[*asset] = balance.clone();
        all[*asset]["exchanges"] = json!({ *venue: balance });
    }
    all["total_value_usd"] = json!(entries.iter().map(|entry| entry.3).sum::<f64>());
    all
}

const CASH: (&str, &str, f64, f64) = ("binance", "USDT", 1000.0, 1000.0);
const FAR_CASH: (&str, &str, f64, f64) = ("bitget", "USDC", 500.0, 500.0);

/// The same holdings as OctoBot 3 lists them: amounts only, and the values on
/// a page. `valued` coins have one there, the others show 0.
fn on_a_page(portfolio: &Value, valued: &[&str]) -> (Value, Option<String>) {
    let mut amounts = portfolio.clone();
    let coins = amounts.as_object_mut().unwrap();
    coins.remove("total_value_usd");
    let mut rows = String::new();
    for (asset, coin) in coins {
        let coin = coin.as_object_mut().unwrap();
        let value = coin.remove("value_usd").unwrap();
        let value = if valued.contains(&asset.as_str()) {
            value
        } else {
            json!(0)
        };
        let amount = &coin["total"];
        rows.push_str(&format!(
            "<tr><td>{asset}</td><td>{amount}</td><td>{value}</td><td>{amount}</td><td>0</td></tr>"
        ));
        for balance in coin["exchanges"].as_object_mut().unwrap().values_mut() {
            balance.as_object_mut().unwrap().remove("value_usd");
        }
    }
    (amounts, Some(format!("<table>{rows}</table>")))
}

fn wants(symbol: &str) -> [Answer; 3] {
    all(Answer::new("strong_buy", symbol, 0.9, 0.2))
}

/// Nothing but the holdings limits a purchase: no lease and no pause between
/// orders.
fn unhurried(config: &mut TradingConfig) {
    config.execution_lease_seconds = 0.0;
    config.min_trade_interval_seconds = 0;
}

fn one_position(config: &mut TradingConfig) {
    unhurried(config);
    config.max_open_positions = 1;
}

/// The warnings that name a venue the holdings miss.
async fn venue_warnings(world: &World) -> Vec<String> {
    let current = world.state.0.lock().await;
    let entries = current.activity_log.iter();
    entries
        .filter(|entry| entry.level == "warn" && entry.category == "holdings")
        .map(|entry| entry.message.clone())
        .collect()
}

impl World {
    fn set_portfolio(&self, portfolio: Value) {
        self.script().portfolio = portfolio;
    }

    /// See [`on_a_page`].
    fn set_page(&self, (portfolio, page): (Value, Option<String>)) {
        let mut script = self.script();
        script.portfolio = portfolio;
        script.page = page;
    }

    /// Something changes between the decision of the second round and its order.
    fn when_decided(&self, change: impl FnOnce(&mut Script) + Send + 'static) {
        let script = self.script.clone();
        self.script().when_decided = Some(Box::new(move || change(&mut script.lock().unwrap())));
    }

    /// The holdings change while the advisors are first asked.
    fn when_asked(&self, change: impl FnOnce(&mut Script) + Send + 'static) {
        let script = self.script.clone();
        self.script().when_asked = Some(Box::new(move || change(&mut script.lock().unwrap())));
    }

    /// Hand a review's choice to the loop.
    async fn review_buys(&self, symbol: &str, price: f64) {
        let choice = review_choice(TradeAction::Buy, symbol, price, 0.0);
        self.finish_review(MaintenanceKind::Discovery, vec![choice])
            .await;
    }
}

/// OctoBot restarts and lists one venue only. What was held on the other one
/// still counts, and no coin held there is bought. Other coins are.
#[tokio::test]
async fn holdings_on_a_missing_venue_still_count() {
    let both = book(&[CASH, FAR_CASH, ("bitget", "TOP", 0.4, 40.0)]);
    let near = book(&[CASH]);

    // The limit on positions.
    let world = World::with(all(Answer::hold()), one_position).await;
    world.set_portfolio(both.clone());
    world.evaluate().await;
    world.set_portfolio(near.clone());
    world.script().answers = wants(QUIET);
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");

    // A coin held there: advised, chosen by a review, and by an operator.
    let world = World::with(all(Answer::hold()), unhurried).await;
    world.set_portfolio(both.clone());
    world.evaluate().await;
    assert_eq!(venue_warnings(&world).await, Vec::<String>::new());
    world.set_portfolio(near);
    world.script().answers = wants(TOP);
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    let reason = "TOP was held on bitget, and OctoBot does not list that venue now";
    assert!(
        log.contains(&format!(
            "Buy dropped by the holdings read just now: {reason}"
        )),
        "{log}"
    );
    world.review_buys(TOP, 100.0).await;
    world.state.0.lock().await.pending_override = Some(operator_buys_top());
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");

    // One warning in each of the two cycles, and the status.
    let warnings = venue_warnings(&world).await;
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        warnings[0].starts_with("OctoBot does not list bitget: its holdings of 20"),
        "{warnings:?}"
    );
    {
        let current = world.state.0.lock().await;
        let status = current.status_snapshot(true).holdings;
        assert!(!status.old && status.venues_not_listed["bitget"].is_some());
    }

    // Another coin is bought, and TOP once the venue is back.
    world.script().answers = wants(QUIET);
    world.evaluate().await;
    world.set_portfolio(both);
    world.script().answers = wants(TOP);
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(
        world.orders().await,
        ["buy QUIET/USDT", "buy TOP/USDT"],
        "{log}"
    );
    assert_eq!(venue_warnings(&world).await.len(), 3);
}

/// The trend rule does not buy back a coin that is held on a missing venue. It
/// has no retry delay for that: the next cycle with the venue plans it.
#[tokio::test]
async fn the_trend_rule_waits_for_a_missing_venue() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    world.set_portfolio(holding("TOP", 0.3, 30.0));
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    let far = |amount: f64| book(&[CASH, FAR_CASH, ("bitget", "TOP", amount, amount * 100.0)]);
    world.set_portfolio(far(0.1));
    world.evaluate().await;
    world.set_trend("TOP", true).await;
    let planned = world.plan_trend().await;
    assert_eq!(planned.len(), 1, "{}", world.log().await);

    world.set_portfolio(book(&[CASH]));
    // Planned before the venue went missing.
    world.order_trend(planned).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["sell TOP/USDT"], "{log}");
    world.evaluate().await;
    assert!(world.plan_trend().await.is_empty());

    world.set_portfolio(far(0.1));
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(
        world.orders().await,
        ["sell TOP/USDT", "buy TOP/USDT"],
        "{log}"
    );
    assert_eq!(world.order_sizes().await[1], 20.0);
}

/// A sale is not held up by a venue it has nothing to do with, and nothing is
/// planned to be sold on the missing one.
#[tokio::test]
async fn sales_use_the_venues_that_answer() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    let near = ("binance", "QUIET", 3.0, 30.0);
    world.set_portfolio(book(&[CASH, FAR_CASH, near, ("bitget", "TOP", 0.4, 40.0)]));
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.set_trend("QUIET", false).await;
    world.set_portfolio(book(&[CASH, near]));
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["sell QUIET/USDT"], "{log}");
}

/// OctoBot and Gail both restart, and OctoBot lists one venue first. Nothing
/// is bought before the other one was read, by an operator neither.
#[tokio::test]
async fn after_a_restart_every_known_venue_is_read_before_a_purchase() {
    let both = book(&[CASH, FAR_CASH]);
    // The venues are configured, or known from before the restart.
    for configured in [true, false] {
        let mut world = World::with(all(Answer::hold()), |config| {
            unhurried(config);
            if configured {
                config.target_exchanges = vec!["Binance".to_string(), "bitget".to_string()];
            }
        })
        .await;
        if !configured {
            world.set_portfolio(both.clone());
            world.evaluate().await;
        }
        let data_path = PathBuf::from(&world.config.data_path);
        world.state.persist(&data_path).await;
        world.state = SharedTradingState::new(1_000, 100);
        world.state.restore(&data_path).await;

        world.set_portfolio(book(&[CASH]));
        world.script().answers = wants(QUIET);
        world.evaluate().await;
        world.state.0.lock().await.pending_override = Some(operator_buys_top());
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
        assert!(log.contains("the holdings on bitget were not read since the start"));
        let warnings = venue_warnings(&world).await;
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(
            warnings[1].starts_with("OctoBot has not listed bitget since the start"),
            "{warnings:?}"
        );
        {
            let current = world.state.0.lock().await;
            let status = current.status_snapshot(true).holdings;
            assert_eq!(status.venues_not_listed["bitget"], None);
        }

        if configured {
            // It stays away for good: taken out by a runtime setting.
            world
                .state
                .0
                .lock()
                .await
                .config_overrides
                .get_or_insert_default()
                .target_exchanges = Some(vec!["binance".to_string()]);
        } else {
            world.set_portfolio(both.clone());
        }
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
        assert_eq!(venue_warnings(&world).await.len(), 2);
    }
}

/// The holdings fail, or only the page with the values does, or OctoBot lists
/// nothing. The positions stay, also right after the first failure.
#[tokio::test]
async fn a_failed_reading_does_not_empty_the_holdings() {
    for broken in [Some(HOLDINGS), Some(PAGE), None] {
        let world = World::with(all(Answer::hold()), one_position).await;
        world.set_page(on_a_page(&holding("TOP", 0.4, 40.0), &["TOP", "USDT"]));
        world.evaluate().await;
        match broken {
            Some(request) => {
                world.script().failing.insert(request);
            }
            None => world.set_page((json!({}), None)),
        }
        world.script().answers = wants(QUIET);
        for _ in 0..3 {
            world.evaluate().await;
            let log = world.log().await;
            assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
            let current = world.state.0.lock().await;
            assert_eq!(current.open_position_count(), 1, "{broken:?}");
            assert!(current.status_snapshot(true).holdings.old, "{broken:?}");
            drop(current);
            // The evaluation goes on with them and tells the advisors.
            let asked = world._advisors[0].received_requests().await.unwrap();
            let last = String::from_utf8_lossy(&asked.last().unwrap().body).into_owned();
            let old = "These holdings are old: they could not be read now and are from 20";
            assert!(last.contains(old), "{broken:?}: {last}");
        }
    }
}

/// OctoBot started a moment ago and its page shows no value yet. A coin with
/// an amount is held all the same.
#[tokio::test]
async fn a_coin_without_a_value_is_held() {
    let coin = holding("TOP", 0.4, 40.0);
    // No coin has a value: each one counts as a position.
    let world = World::with(wants(QUIET), one_position).await;
    world.set_page(on_a_page(&coin, &["USDT"]));
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");

    // It had a value before: its last price is used.
    let world = World::with(all(Answer::hold()), one_position).await;
    let two = holdings(&[("TOP", 0.4, 40.0), ("BTC", 1e-9, 0.000_05)]);
    world.set_page(on_a_page(&two, &["TOP", "BTC", "USDT"]));
    world.evaluate().await;
    world.set_page(on_a_page(&two, &["BTC", "USDT"]));
    world.script().answers = wants(QUIET);
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");

    // Other coins have a value and this one never had: for a purchase of the
    // same coin it still counts.
    let other = holdings(&[("TOP", 0.4, 40.0), ("BTC", 0.001, 50.0)]);
    let limits: [(usize, &[&str]); 2] = [(2, &[]), (3, &["buy TOP/USDT"])];
    for (limit, orders) in limits {
        let world = World::with(wants(TOP), |config| {
            unhurried(config);
            config.max_open_positions = limit;
        })
        .await;
        world.set_page(on_a_page(&other, &["BTC", "USDT"]));
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.orders().await, orders, "limit {limit}: {log}");
    }
}

/// The trend rule does not buy back a coin that is there without a value.
#[tokio::test]
async fn the_trend_rule_counts_a_coin_without_a_value() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    world.set_portfolio(holding("TOP", 0.3, 30.0));
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    world.set_portfolio(cash_only());
    world.evaluate().await;
    world.set_trend("TOP", true).await;
    assert_eq!(world.plan_trend().await.len(), 1);

    let back = holding("TOP", 0.3, 30.0);
    world.set_page(on_a_page(&back, &["USDT"]));
    world.evaluate().await;
    let planned = world.plan_trend().await;
    assert!(planned.is_empty(), "{planned:?}");
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);
}

/// The holdings fail when the cycle starts and can be read after the first
/// round. The purchase is planned on what is there then.
#[tokio::test]
async fn a_coin_named_without_holdings_is_bought_by_the_new_ones() {
    for (live, limit) in [(true, 1), (true, 2), (false, 1), (false, 2)] {
        let world = World::with(wants(QUIET), |config| {
            unhurried(config);
            config.max_open_positions = limit;
            config.live_execution_enabled = live;
            config.live_execution_auto_gate_enabled = live;
        })
        .await;
        world.set_portfolio(holding("TOP", 0.4, 40.0));
        world.script().failing.insert(HOLDINGS);
        world.when_asked(|script| script.failing.clear());
        let intents = |state: &TradingState| state.paper_qualification.validated_intents;
        let before = intents(&*world.state.0.lock().await);
        world.evaluate().await;

        let case = format!("live {live}, limit {limit}");
        let log = world.log().await;
        let orders = world.orders().await;
        let allowed = limit == 2;
        assert_eq!(orders.len(), usize::from(live && allowed), "{case}: {log}");
        let current = world.state.0.lock().await;
        // No paper order either, unless the new holdings allow it.
        let counted = intents(&current) - before;
        assert_eq!(counted, u64::from(!live && allowed), "{case}: {log}");
        let refused =
            "the second round says hold binance/QUIET/USDT: Max open positions reached (1/1)";
        assert_eq!(log.contains(refused), !allowed, "{case}: {log}");

        // Every record of this cycle says what it rests on.
        let old = Some("old".to_string());
        let sample = current.risk_gate.pending.back().unwrap();
        assert_eq!(sample.holdings, old, "{case}");
        let shadow = current.quant_migration.pending.back().unwrap();
        assert_eq!(shadow.holdings, old, "{case}");
        let entries = &mut current.activity_log.iter();
        let decided = entries.find(|entry| entry.message.starts_with("Evaluated "));
        assert_eq!(decided.unwrap().context["holdings_missed"], "old");
        let ledger = if live {
            &current.outcome_ledger
        } else {
            &current.evidence.shadow_outcomes
        };
        let markouts: Vec<_> = ledger.observations.iter().map(|m| &m.holdings).collect();
        assert_eq!(markouts, vec![&None; usize::from(allowed)], "{case}");
        drop(current);
        let asked = world._advisors[0].received_requests().await.unwrap();
        assert!(asked.iter().any(|request| {
            String::from_utf8_lossy(&request.body)
                .contains("The holdings could not be read and are not known.")
        }));
    }
}

/// The reverse: a good reading at the start and none for the second round, or
/// none at the purchase.
#[tokio::test]
async fn nothing_is_bought_if_the_holdings_fail_later() {
    for at_the_purchase in [false, true] {
        let world = World::with(wants(QUIET), unhurried).await;
        let fail = |script: &mut Script| {
            script.failing.insert(HOLDINGS);
        };
        if at_the_purchase {
            world.when_decided(fail);
        } else {
            world.when_asked(fail);
        }
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
        let dropped = log.contains("choice buy binance/QUIET/USDT dropped: holdings unavailable");
        assert_eq!(dropped, !at_the_purchase, "{log}");
        let current = world.state.0.lock().await;
        assert!(current.status_snapshot(true).holdings.old);
        assert_eq!(current.risk_gate.pending.back().unwrap().holdings, None);
    }
}

/// Something else was bought since the second round decided.
#[tokio::test]
async fn a_purchase_respects_what_was_bought_meanwhile() {
    // The limit on positions, for advised and reviewed purchases.
    for review in [false, true] {
        let world = World::with(wants(QUIET), one_position).await;
        world.when_decided(|script| script.portfolio = holding("TOP", 0.4, 40.0));
        if review {
            world.review_buys(QUIET, 10.0).await;
        } else {
            world.evaluate().await;
        }
        let log = world.log().await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
        assert!(log.contains("max open positions reached (1/1)"), "{log}");
    }
    // The same coin: a review buys only what is not held, with a value or not.
    for valued in [&["QUIET", "USDT"][..], &["USDT"]] {
        for (decided, refused) in [
            (true, "QUIET is held already"),
            (false, "discovery may not buy it any more"),
        ] {
            let world = World::with(wants(QUIET), unhurried).await;
            let (amounts, page) = on_a_page(&holding("QUIET", 4.0, 40.0), valued);
            let buys = move |script: &mut Script| {
                script.portfolio = amounts;
                script.page = page;
            };
            if decided {
                world.when_decided(buys);
            } else {
                world.when_asked(buys);
            }
            world.review_buys(QUIET, 10.0).await;
            let log = world.log().await;
            assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
            assert!(log.contains(refused), "{log}");
        }
    }
    // The advised purchase of a coin that is held already is allowed, as ever.
    let world = World::with(wants(QUIET), unhurried).await;
    world.when_decided(|script| script.portfolio = holding("QUIET", 4.0, 40.0));
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"], "{log}");
}

const BREAKS_OFF: &str = "HTTP/1.1 200 OK\r\ncontent-length: 900\r\n\r\n<table><tr>";
const AMOUNTS: &str =
    "HTTP/1.1 200 OK\r\ncontent-length: 28\r\n\r\n{\"TOP\":{\"free\":2,\"total\":2}}";
const VALUES: &str = "HTTP/1.1 200 OK\r\ncontent-length: 77\r\n\r\n<table><tr><td>TOP</td><td>2</td><td>40</td><td>2</td><td>0</td></tr></table>";
const NOT_FOUND: &str = "HTTP/1.1 404 Not Found\r\ncontent-length: 90\r\n\r\nNot";

/// The page with the values breaks off: that is no reading, and nothing is
/// bought on it.
#[tokio::test]
async fn a_page_that_breaks_off_is_no_reading() {
    let before = [CASH, ("binance", "TOP", 0.4, 40.0)];
    let bought = [before[0], before[1], ("binance", "BTC", 0.001, 50.0)];
    let (broken, pages) = serve(vec![(BREAKS_OFF, false); 40]).await;
    let unread = "USDT balance unavailable after portfolio refresh";
    for review in [false, true] {
        for (now, whole, sent, reason) in [
            (&before[..], true, &["buy QUIET/USDT"][..], ""),
            (&bought, true, &[], "max open positions reached (2/2)"),
            (&before, false, &[], unread),
            (&bought, false, &[], unread),
        ] {
            let case = format!("review {review}, {} coins, whole {whole}", now.len());
            let world = World::with(all(Answer::hold()), |config| {
                unhurried(config);
                config.max_open_positions = 2;
            })
            .await;
            // Gail knows the value of each coin it has read before.
            let valued = ["TOP", "BTC", "USDT"];
            world.set_page(on_a_page(&book(&before), &valued));
            world.evaluate().await;
            let (amounts, page) = on_a_page(&book(now), &valued);
            let page = if whole { page } else { Some(broken.clone()) };
            world.when_decided(move |script| {
                script.portfolio = amounts;
                script.page = page;
            });
            world.script().answers = wants(QUIET);
            if review {
                world.review_buys(QUIET, 10.0).await;
            } else {
                world.evaluate().await;
            }
            let log = world.log().await;
            assert_eq!(world.orders().await, sent, "{case}\n{log}");
            assert!(log.contains(reason), "{case}\n{log}");
        }
    }
    assert!(pages.load(SeqCst) > 0);
}

/// The same for each answer alone: no reading, and nothing else is asked.
/// Of a route that is not there the status is enough.
#[tokio::test]
async fn holdings_that_break_off_are_an_error() {
    for (answers, asked, read) in [
        (vec![BREAKS_OFF], 1, false),
        (vec![AMOUNTS, BREAKS_OFF], 2, false),
        (vec![AMOUNTS, VALUES, NOT_FOUND], 3, true),
    ] {
        let answers = answers.into_iter().map(|answer| (answer, false)).collect();
        let (address, requests) = serve(answers).await;
        let holdings = OctobotClient::new(&address, None, PATIENCE_SECONDS)
            .get_portfolio()
            .await;
        assert_eq!(holdings.is_ok(), read, "{holdings:?}");
        assert_eq!(requests.load(SeqCst), asked, "{holdings:?}");
        if let Ok(holdings) = holdings {
            assert_eq!(holdings.currencies["TOP"].value_usd, Some(40.0));
        }
    }
}

/// A repurchase of the trend rule is sized on the holdings of its plan. What
/// was bought since is taken off, and never added.
#[tokio::test]
async fn a_repurchase_takes_off_what_is_there_by_now() {
    let cases: [(f64, &[f64]); 4] = [(0.0, &[20.0]), (0.1, &[10.0]), (0.2, &[]), (0.3, &[])];
    for (bought, size) in cases {
        let world = World::with(all(Answer::hold()), trend_overlay).await;
        world.set_portfolio(holding("TOP", 0.2, 20.0));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        world.order_trend(world.plan_trend().await).await;
        world.set_portfolio(cash_only());
        world.evaluate().await;
        world.set_trend("TOP", true).await;
        let planned = world.plan_trend().await;
        assert_eq!(planned.len(), 1, "{}", world.log().await);
        assert_eq!(planned[0].amount_usd, 20.0);
        if bought > 0.0 {
            world.set_portfolio(holding("TOP", bought, bought * 100.0));
        }
        world.order_trend(planned).await;
        let log = world.log().await;
        assert_eq!(world.order_sizes().await[1..], *size, "{bought}: {log}");
        assert_eq!(
            log.contains("the trend rule wants no more TOP now"),
            size.is_empty()
        );
    }
}

/// Cycles with good readings: the orders and sizes are those of the version
/// before the checks, but for the last stage of a sale, which sells all that is
/// left instead of 99 % of it.
#[tokio::test]
async fn good_readings_change_no_order() {
    let counted = a_day_of_orders(false).await;
    // OctoBot's list of trades is no input of any decision: every fill twice
    // in it, and again under new ids in every cycle, changes nothing.
    assert_eq!(a_day_of_orders(true).await, counted);
}

/// Places the orders of some cycles, checks them, and returns what Gail
/// counted: trades, results, order attempts and the paper count.
async fn a_day_of_orders(listed_again: bool) -> [u64; 5] {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    let evaluate = async || {
        if listed_again {
            list_every_fill_again(&world).await;
        }
        world.evaluate().await;
    };
    let start = [("TOP", 0.6, 60.0), ("BTC", 0.001, 50.0)];
    world.set_page(on_a_page(&holdings(&start), &["TOP", "BTC", "USDT"]));
    evaluate().await;
    // Advised, chosen by a review, and staged sales and repurchases.
    world.script().answers = wants(QUIET);
    evaluate().await;
    let mut book = vec![("TOP", 0.6, 60.0), ("BTC", 0.001, 50.0)];
    let show = |coins: &[(&str, f64, f64)]| {
        let all = holdings(coins);
        world.set_page(on_a_page(&all, &["TOP", "BTC", "QUIET", "USDT"]));
    };
    book.push(("QUIET", 2.0, 20.0));
    show(&book);
    world.script().answers = all(Answer::hold());
    evaluate().await;
    for left in [(0.1, 10.0), (0.0, 0.0)] {
        world.set_trend("TOP", false).await;
        world.order_trend(world.plan_trend().await).await;
        book[0] = ("TOP", left.0, left.1);
        show(&book);
        evaluate().await;
    }
    for back in [(0.25, 25.0), (0.5, 50.0), (0.6, 60.0)] {
        world.set_trend("TOP", true).await;
        world.order_trend(world.plan_trend().await).await;
        book[0] = ("TOP", back.0, back.1);
        show(&book);
        evaluate().await;
    }
    book.pop();
    show(&book);
    evaluate().await;
    world.script().answers = wants(QUIET);
    world.review_buys(QUIET, 10.0).await;
    world.state.0.lock().await.pending_override = Some(operator_buys_top());
    evaluate().await;
    let orders: Vec<_> = world
        .orders()
        .await
        .into_iter()
        .zip(world.order_sizes().await)
        .collect();
    let expected = [
        ("buy QUIET/USDT", 14.57),
        ("sell TOP/USDT", 50.0),
        ("sell TOP/USDT", 10.0),
        ("buy TOP/USDT", 25.0),
        ("buy TOP/USDT", 25.0),
        ("buy TOP/USDT", 10.0),
        ("buy QUIET/USDT", 14.57),
        ("buy TOP/USDT", 10.0),
    ];
    let log = world.log().await;
    assert_eq!(
        orders,
        expected.map(|(order, size)| (order.to_string(), size)),
        "{log}"
    );
    assert!(!log.contains("Buy dropped"), "{log}");
    let current = world.state.0.lock().await;
    let imported = current
        .trade_history
        .iter()
        .filter(|trade| trade.source == TradeRecordSource::OctobotImported)
        .count();
    assert_eq!(imported > 50, listed_again, "{imported}");
    [
        current.trade_count,
        current.outcome_ledger.observations.len() as u64,
        current.evidence.live_attempts.len() as u64,
        current.paper_qualification.observed_evaluations,
        current.paper_qualification.validated_intents,
    ]
}

/// As OctoBot does it: each fill under the exchange's time, with the first
/// part of its amount, and under OctoBot's own time some seconds later. The
/// times differ a little between all rows, so none counts as known: as many
/// rows as there can be.
async fn list_every_fill_again(world: &World) {
    let orders = world.orders().await.into_iter();
    let orders: Vec<_> = orders.zip(world.order_sizes().await).collect();
    let mut current = world.state.0.lock().await;
    let start = current.trade_history.len();
    let mut rows = Vec::new();
    for (number, (order, amount_usd)) in orders.iter().enumerate() {
        let (side, symbol) = order.split_once(' ').unwrap();
        for (copy, seconds, part) in [("exchange", -1.0, 0.09), ("octobot", 9.0, 1.0)] {
            rows.extend(imported_trade_from_octobot(OctobotTrade {
                id: Some(format!("{start}-{number}-{copy}")),
                exchange: "binance".to_string(),
                symbol: symbol.to_string(),
                side: side.to_string(),
                amount: part,
                price: *amount_usd,
                cost: part * amount_usd,
                fee: None,
                timestamp: Some(now_ts() + seconds + 0.002 * (start + rows.len()) as f64),
            }));
        }
    }
    let listed = rows.len();
    assert_eq!(current.import_trade_history(rows), listed);
}

/// The pause between equal orders goes by the time of the fill. A start of
/// OctoBot lists old fills again under new ids: they stay as old as they are,
/// add no row, and do not hide a fill of just now.
#[tokio::test]
async fn a_fill_that_is_listed_again_keeps_its_time() {
    let octobot = MockServer::start().await;
    let listed = Arc::new(Mutex::new(Vec::<Value>::new()));
    let answer = listed.clone();
    Mock::given(method("GET"))
        .and(path("/api/trades"))
        .respond_with(move |_: &Request| {
            ResponseTemplate::new(200).set_body_json(json!(*answer.lock().unwrap()))
        })
        .mount(&octobot)
        .await;
    let client = OctobotClient::new(&octobot.uri(), None, 30.0);
    let storage = tempfile::tempdir().unwrap();
    let data_path = storage.path().join("state.json");
    let state = SharedTradingState::new(200, 100);
    let config = TradingConfig {
        min_trade_interval_seconds: 120,
        ..TradingConfig::default()
    };
    let began = now_ts();
    // One start of OctoBot: a fill that long ago, by the exchange's time and
    // by OctoBot's own, under ids that were never there before.
    let start = async |seconds_ago: f64, new_rows: usize, rows: usize| {
        let total = {
            let mut listed = listed.lock().unwrap();
            for later in [0.0, 9.0] {
                let id = format!("id-{}", listed.len());
                listed.push(json!({
                    "id": id, "exchange": "binance", "symbol": TOP, "side": "buy",
                    "type": "market", "amount": 1.0, "price": 100.0, "cost": 100.0,
                    "time": began - seconds_ago + later
                }));
            }
            listed.len()
        };
        let synced = sync_octobot_trade_history(&state, &client, &data_path).await;
        assert_eq!(synced.unwrap(), (total, new_rows, rows));
    };
    let claim = async || {
        let key = execution_intent_key("buy", "binance", TOP).unwrap();
        let claimed = claim_execution_intent(&state, &key, &config, false).await;
        release_execution_intent(&state, &key).await;
        claimed
    };

    for new_rows in [2, 0, 0] {
        start(1_000.0, new_rows, 2).await;
        claim()
            .await
            .expect("the fill is old, though it was imported just now");
    }
    start(60.0, 2, 4).await;
    let refused = claim().await.unwrap_err();
    assert!(refused.contains("equivalent order filled"), "{refused}");
    for _ in 0..120 {
        start(1_000.0, 0, 4).await;
    }
    let refused = claim().await.unwrap_err();
    assert!(refused.contains("equivalent order filled"), "{refused}");
    let current = state.0.lock().await;
    assert_eq!(current.recent_trades.len(), 4);
    assert_eq!((current.trade_count, current.last_trade_at), (0, None));
}

// -- a venue that is gone although the refresh ended well -------------------

/// What OctoBot lists while binance is gone: the other venue alone, or binance
/// without any amount.
fn without_binance() -> [Value; 2] {
    let empty = [("binance", "TOP", 0.0, 0.0), ("binance", "USDT", 0.0, 0.0)];
    [book(&[FAR_CASH]), book(&[FAR_CASH, empty[0], empty[1]])]
}

/// OctoBot can report a good refresh and no longer list a venue. That is no
/// reading of the venue: it settles neither a sale nor a purchase there,
/// however often it comes.
#[tokio::test]
async fn a_venue_that_is_gone_settles_no_order() {
    let cases = ["sell", "buy"].map(|side| without_binance().map(|gone| (side, gone)));
    for (side, gone) in cases.into_iter().flatten() {
        let world = World::with(all(Answer::hold()), trend_overlay).await;
        let here = holding("TOP", 0.6, 60.0);
        world.set_portfolio(here.clone());
        world.evaluate().await;
        if side == "sell" {
            world.set_trend("TOP", false).await;
        } else {
            world.script().answers = wants(QUIET);
        }
        let cycle = async || {
            world.evaluate().await;
            if side == "sell" {
                world.order_trend(world.plan_trend().await).await;
            }
            world.orders().await.len()
        };
        assert_eq!(cycle().await, 1, "{side}: {}", world.log().await);

        world.set_portfolio(gone);
        for _ in 0..3 {
            assert_eq!(cycle().await, 1, "{side}: {}", world.log().await);
            let waiting = waiting_orders(&world).await;
            assert_eq!(waiting.len(), 1, "{side}");
            let reason = &waiting[0].reason;
            assert!(reason.ends_with("do not list the venue"), "{reason}");
        }

        // Listed again and unchanged: from here two readings are needed.
        world.set_portfolio(here);
        assert_eq!(cycle().await, 1, "{side}: {}", world.log().await);
        assert_eq!(cycle().await, 2, "{side}: {}", world.log().await);
    }
}

/// The venue is gone when the holdings are read right before a purchase.
/// Nothing is bought there, because its cash is not known, and no coin that
/// was held there is bought on another venue.
#[tokio::test]
async fn nothing_is_bought_on_a_venue_that_is_gone() {
    let world = World::with(wants(QUIET), unhurried).await;
    let refused = async || {
        let log = world.log().await;
        assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
        log.matches("USDT balance unavailable after portfolio refresh")
            .count()
    };
    world.when_decided(|script| script.portfolio = book(&[FAR_CASH]));
    world.evaluate().await;
    assert_eq!(refused().await, 1, "advised");
    world.review_buys(QUIET, 10.0).await;
    assert_eq!(refused().await, 2, "chosen by a review");
    world.script().answers = all(Answer::hold());
    world.state.0.lock().await.pending_override = Some(operator_buys_top());
    world.evaluate().await;
    assert_eq!(refused().await, 3, "an operator's");

    let world = World::with(wants(TOP), unhurried).await;
    world.set_portfolio(book(&[CASH, FAR_CASH, ("bitget", "TOP", 0.4, 40.0)]));
    world.when_decided(|script| script.portfolio = book(&[CASH]));
    world.evaluate().await;
    let log = world.log().await;
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    assert!(log.contains("Buy dropped by the holdings read just now: TOP was held on bitget"));
}

/// A venue that is gone looks like a sale of everything on it. The trend rule
/// books none: no record begins, moves on or ends with it.
#[tokio::test]
async fn a_venue_that_is_gone_changes_no_trend_record() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    let record = async || {
        let current = world.state.0.lock().await;
        json!(current.regime_overlay.assets["TOP"].exit)
    };
    let here = holding("TOP", 0.6, 60.0);
    world.set_portfolio(here.clone());
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    for gone in without_binance() {
        world.set_portfolio(gone);
        world.evaluate().await;
        assert!(world.plan_trend().await.is_empty());
        assert_eq!(record().await, Value::Null);
    }

    // The first of two stages is sold, then the venue is gone.
    world.set_portfolio(here);
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let sold = record().await;
    assert_eq!(sold["pre_exit_quantity"], 0.6);
    assert_eq!(sold["exit_orders"], 1);
    let [unlisted, empty] = without_binance();
    for (up, gone) in [
        (false, unlisted.clone()),
        (false, empty.clone()),
        (true, unlisted),
        (true, empty),
    ] {
        world.set_portfolio(gone);
        world.evaluate().await;
        world.set_trend("TOP", up).await;
        world.order_trend(world.plan_trend().await).await;
        assert_eq!(record().await, sold, "{up}");
    }
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);

    // Back with what the first stage left: what it sold is bought again.
    world.set_portfolio(holding("TOP", 0.1, 10.0));
    world.evaluate().await;
    world.order_trend(world.plan_trend().await).await;
    let log = world.log().await;
    let orders = world.orders().await;
    assert_eq!(orders, ["sell TOP/USDT", "buy TOP/USDT"], "{log}");
    assert_eq!(world.order_sizes().await, [50.0, 25.0]);
}

/// Everything on a venue was sold. Its cash keeps it listed: the sale is seen
/// and the next purchase there goes out.
#[tokio::test]
async fn a_venue_with_only_cash_left_stays_listed() {
    let world = World::with(all(Answer::hold()), trend_overlay).await;
    let cash = |amount: f64| ("binance", "USDT", amount, amount);
    world.set_portfolio(book(&[FAR_CASH, cash(20.0), ("binance", "TOP", 0.4, 40.0)]));
    world.evaluate().await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    world.set_portfolio(book(&[FAR_CASH, cash(60.0)]));
    world.script().answers = wants(QUIET);
    world.evaluate().await;
    let log = world.log().await;
    let orders = world.orders().await;
    assert_eq!(orders, ["sell TOP/USDT", "buy QUIET/USDT"], "{log}");
    assert_eq!(venue_warnings(&world).await, Vec::<String>::new());
    let waiting = waiting_orders(&world).await;
    assert_eq!(waiting.len(), 1, "only the purchase just sent");
    assert_eq!(waiting[0].coin.as_deref(), Some("QUIET"));
}

// -- a refresh that fails while OctoBot goes on listing the old amounts ------

const NOT_REFRESHED: &str = "HTTP 500";

/// The refresh fails and OctoBot still lists the holdings it had. Whoever
/// wants a purchase, live or on paper, it does not go out, and it goes out in
/// the next cycle if the refresh works again.
#[tokio::test]
async fn nothing_is_bought_if_the_refresh_before_it_fails() {
    for kind in [
        "advised",
        "on paper",
        "quantitative",
        "reviewed",
        "operator",
        "trend",
    ] {
        let live = kind != "on paper";
        let world = World::with(all(Answer::hold()), |config| {
            trend_overlay(config);
            config.live_execution_enabled = live;
            config.live_execution_auto_gate_enabled = live;
        })
        .await;
        world.set_portfolio(holding("TOP", 0.2, 20.0));
        world.evaluate().await;
        if kind == "trend" {
            world.set_trend("TOP", false).await;
            world.order_trend(world.plan_trend().await).await;
            world.set_portfolio(cash_only());
            world.evaluate().await;
            world.set_trend("TOP", true).await;
        }
        world.script().answers = match kind {
            "operator" | "trend" => all(Answer::hold()),
            _ => wants(QUIET),
        };
        let bought = async || {
            let orders = world.orders().await;
            let current = world.state.0.lock().await;
            let on_paper = current.paper_qualification.validated_intents;
            let live = orders.iter().filter(|order| order.starts_with("buy "));
            live.count() as u64 + if kind == "on paper" { on_paper } else { 0 }
        };
        let attempt = async || match kind {
            "reviewed" => world.review_buys(QUIET, 10.0).await,
            "trend" => world.order_trend(world.plan_trend().await).await,
            "quantitative" => {
                let mut decision = review_choice(TradeAction::Buy, QUIET, 10.0, 0.0);
                decision.sized_on_holding = Some(0.0);
                let config = &world.config;
                let outcome = execute_if_warranted(
                    &world.services.octobot,
                    &decision,
                    &world.state,
                    config,
                    None,
                );
                outcome.await;
            }
            _ => {
                if kind == "operator" {
                    world.state.0.lock().await.pending_override = Some(operator_buys_top());
                }
                world.evaluate().await;
            }
        };

        let before = bought().await;
        // Both rounds still had a good reading.
        let from_the_loop = ["advised", "on paper"].contains(&kind);
        if from_the_loop {
            world.when_decided(|script| {
                script.failing.insert(REFRESH);
            });
        } else {
            world.script().failing.insert(REFRESH);
        }
        attempt().await;
        let log = world.log().await;
        assert_eq!(bought().await, before, "{kind}: {log}");
        let dropped = format!("Buy dropped: the holdings could not be refreshed: {NOT_REFRESHED}");
        assert_eq!(log.matches(&dropped).count(), 1, "{kind}: {log}");
        assert!(!log.contains("balance unavailable"), "{kind}: {log}");
        assert!(!log.contains(DETAILS), "{kind}: {log}");
        {
            let current = world.state.0.lock().await;
            let status = current.status_snapshot(true).holdings;
            assert!(status.old, "{kind}");
            assert_eq!(status.not_refreshed.as_deref(), Some(NOT_REFRESHED));
        }

        world.script().failing.clear();
        attempt().await;
        let log = world.log().await;
        assert_eq!(bought().await, before + 1, "{kind}: {log}");
        let current = world.state.0.lock().await;
        let status = current.status_snapshot(true).holdings;
        assert!(!status.old && status.not_refreshed.is_none(), "{kind}");
    }
}

/// The venue that failed may be another one, so a sale goes out on the amounts
/// that OctoBot still lists. It is marked, and those amounts settle no wait.
#[tokio::test]
async fn a_sale_goes_on_with_old_holdings_and_is_marked() {
    for (kind, broken) in [
        ("trend", true),
        ("trend", false),
        ("reviewed", true),
        ("reviewed", false),
    ] {
        let case = format!("{kind}, the refresh fails: {broken}");
        let trend = kind == "trend";
        let world = World::with(all(Answer::hold()), |config| {
            if trend {
                trend_overlay(config);
            }
            config.portfolio_pruning_min_composite_score = 0.3;
        })
        .await;
        let (asset, symbol, price, held) = if trend {
            ("TOP", TOP, 100.0, 0.4)
        } else {
            ("QUIET", QUIET, 10.0, 2.0)
        };
        world.set_portfolio(holding(asset, held, held * price));
        if trend {
            world.evaluate().await;
            world.set_trend(asset, false).await;
            let planned = world.plan_trend().await;
            assert_eq!(planned[0].holdings, None);
            if broken {
                world.script().failing.insert(REFRESH);
            }
            world.order_trend(planned).await;
        } else {
            world.script().answers = all(Answer::new("strong_sell", symbol, 0.9, 0.2));
            world.when_decided(move |script| {
                if broken {
                    script.failing.insert(REFRESH);
                }
            });
            let choice = review_choice(TradeAction::Sell, symbol, price, 961.0);
            let kind = MaintenanceKind::Pruning {
                signal_review: true,
            };
            world.finish_review(kind, vec![choice]).await;
            world.script().answers = all(Answer::hold());
        }
        world.script().failing.clear();

        let log = world.log().await;
        assert_eq!(
            world.orders().await,
            [format!("sell {symbol}")],
            "{case}: {log}"
        );
        {
            let current = world.state.0.lock().await;
            // The trend rule's orders are kept out of this ledger.
            let ledger = &current.outcome_ledger.observations;
            let marks: Vec<_> = ledger.iter().map(|sale| sale.holdings.as_deref()).collect();
            let mark = broken.then_some("old");
            assert_eq!(marks, vec![mark; usize::from(!trend)], "{case}: {log}");
            let mut entries = current.activity_log.iter();
            let warning = entries.find(|entry| {
                entry
                    .message
                    .starts_with("The sale goes on with old holdings")
            });
            assert_eq!(warning.is_some(), broken, "{case}: {log}");
            if let Some(warning) = warning {
                assert!(warning.message.ends_with(": HTTP 500"), "{case}");
                assert_eq!(warning.context["holdings"], "old", "{case}");
            }
        }

        // Less is there now. That is the sale only if the amount before it was
        // no old one.
        let left = held * 0.75;
        world.set_portfolio(holding(asset, left, left * price));
        world.evaluate().await;
        let waiting = waiting_orders(&world).await;
        assert_eq!(waiting.len(), usize::from(broken), "{case}: {waiting:?}");
        world.evaluate().await;
        assert!(waiting_orders(&world).await.is_empty(), "{case}");
    }
}

/// A page that breaks off stops no sale that is decided: it goes out on the
/// amounts read last. An advised one that is not yet decided comes again.
#[tokio::test]
async fn a_sale_goes_on_when_the_page_breaks_off() {
    let (broken, pages) = serve(vec![(BREAKS_OFF, false); 40]).await;
    for kind in ["trend", "reviewed", "advised"] {
        let before = pages.load(SeqCst);
        let trend = kind == "trend";
        let world = World::with(all(Answer::hold()), |config| {
            if trend {
                trend_overlay(config);
            } else {
                unhurried(config);
            }
            config.portfolio_pruning_min_composite_score = 0.3;
        })
        .await;
        let (asset, symbol, price, held) = if trend {
            ("TOP", TOP, 100.0, 0.4)
        } else {
            ("QUIET", QUIET, 10.0, 2.0)
        };
        let whole = on_a_page(&holding(asset, held, held * price), &[asset, "USDT"]);
        world.set_page(whole.clone());
        world.evaluate().await;
        let page = Some(broken.clone());
        let breaks = move |script: &mut Script| script.page = page;
        let sells = all(Answer::new("strong_sell", symbol, 0.9, 0.2));
        match kind {
            "trend" => {
                world.set_trend(asset, false).await;
                let planned = world.plan_trend().await;
                breaks(&mut world.script());
                world.order_trend(planned).await;
            }
            "reviewed" => {
                world.script().answers = sells;
                world.when_decided(breaks);
                let choice = review_choice(TradeAction::Sell, symbol, price, 961.0);
                let pruning = MaintenanceKind::Pruning {
                    signal_review: true,
                };
                world.finish_review(pruning, vec![choice]).await;
            }
            _ => {
                world.script().answers = sells;
                world.when_asked(breaks);
                world.evaluate().await;
                let log = world.log().await;
                assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
                assert!(log.contains("holdings unavailable"), "{log}");
                world.set_page(whole);
                world.evaluate().await;
            }
        }
        let log = world.log().await;
        let sent = world.orders().await;
        assert_eq!(sent, [format!("sell {symbol}")], "{kind}: {log}");
        let met = pages.load(SeqCst) > before;
        assert!(met, "{kind} did not read the broken page: {log}");
    }
}

/// An evaluation goes on without a refresh. Its records, the status and the
/// question to the advisors say so until a refresh works again.
#[tokio::test]
async fn an_evaluation_without_a_refresh_is_marked() {
    for known in [true, false] {
        let world = World::with(all(Answer::hold()), unhurried).await;
        world.set_portfolio(holding("TOP", 0.4, 40.0));
        let mark = async || {
            let current = world.state.0.lock().await;
            let entries = &mut current.activity_log.iter().rev();
            let decided = entries.find(|entry| entry.message.starts_with("Evaluated "));
            let mark = decided.unwrap().context["holdings_missed"].clone();
            (mark, current.status_snapshot(true).holdings)
        };
        let mut read_at = None;
        if known {
            world.evaluate().await;
            let (missed, status) = mark().await;
            assert!(missed.is_null() && !status.old);
            read_at = status.read_at;
            assert!(read_at.is_some());
        }

        world.script().failing.insert(REFRESH);
        for cycle in 1..=2 {
            world.evaluate().await;
            let (missed, status) = mark().await;
            assert_eq!(missed, "old");
            assert!(status.old);
            assert_eq!(status.not_refreshed.as_deref(), Some(NOT_REFRESHED));
            assert_eq!(status.read_at, read_at, "of the last good refresh");
            let warnings = venue_warnings(&world).await;
            assert_eq!(warnings.len(), cycle, "{warnings:?}");
            assert!(warnings[cycle - 1].ends_with(": HTTP 500"));
            let asked = world._advisors[0].received_requests().await.unwrap();
            let last = String::from_utf8_lossy(&asked.last().unwrap().body).into_owned();
            let old = "OctoBot could not read them from the exchanges now.";
            assert!(last.contains(old), "{last}");
            assert_eq!(last.contains("now. They are from 20"), known, "{last}");
        }

        world.script().failing.clear();
        world.evaluate().await;
        let (missed, status) = mark().await;
        assert!(missed.is_null() && !status.old && status.not_refreshed.is_none());
        assert!(status.read_at > read_at);
        assert_eq!(venue_warnings(&world).await.len(), 2);
    }
}

/// The answer to a sale is lost, and in the next cycles the refresh fails, so
/// OctoBot goes on listing what was there before the sale. The coin is not
/// sold again before the refresh works, neither all of it nor the next stage.
#[tokio::test]
async fn an_unclear_sale_is_not_repeated_while_the_refresh_fails() {
    for (held, left, filled) in [
        (0.4, 0.0, true),
        (0.4, 0.4, false),
        (0.6, 0.1, true),
        (0.6, 0.6, false),
    ] {
        let case = format!("{held} held, {left} left");
        let world = World::with(all(Answer::hold()), trend_overlay).await;
        world.set_portfolio(holding("TOP", held, held * 100.0));
        world.evaluate().await;
        world.set_trend("TOP", false).await;
        let sell = async || {
            // Without the delay after a failed attempt: only the wait counts.
            let mut current = world.state.0.lock().await;
            current.regime_overlay.record_attempt("TOP", true, 0.0);
            drop(current);
            let planned = world.plan_trend().await;
            let wanted = planned.len();
            world.order_trend(planned).await;
            wanted
        };
        world.script().failing.insert(ORDER);
        assert_eq!(sell().await, 1, "{case}");
        let first = world.order_sizes().await;
        assert_eq!(first.len(), 1, "{case}: {}", world.log().await);

        world.script().failing = HashSet::from([REFRESH]);
        for cycle in 1..=3 {
            // The advisors want to sell it, too.
            world.script().answers = all(Answer::new("strong_sell", TOP, 0.9, 0.2));
            world.evaluate().await;
            assert_eq!(sell().await, 1, "{case}: the old holdings call for it");
            let log = world.log().await;
            assert_eq!(world.order_sizes().await, first, "{case}: {log}");
            let held_back = log.matches("held until the next cycle: sell binance/TOP/USDT");
            assert!(held_back.count() >= cycle, "{case}: {log}");
        }

        world.script().answers = all(Answer::hold());
        world.script().failing.clear();
        world.set_portfolio(if left > 0.0 {
            holding("TOP", left, left * 100.0)
        } else {
            cash_only()
        });
        world.evaluate().await;
        sell().await;
        let log = world.log().await;
        let sizes = world.order_sizes().await;
        if filled {
            // Seen in the first good reading. What is left is sold, once.
            assert_eq!(sizes.len(), 1 + usize::from(left > 0.0), "{case}: {log}");
            assert!(
                sizes[1..].iter().all(|size| *size <= left * 100.0),
                "{case}"
            );
            continue;
        }
        assert_eq!(sizes, first, "{case}: one reading is too early: {log}");
        world.evaluate().await;
        sell().await;
        let log = world.log().await;
        assert_eq!(world.order_sizes().await, [first[0]; 2], "{case}: {log}");
    }
}

/// No order goes out unless OctoBot's page lists its pair right then. Gail
/// asks for nothing but holdings and orders: it neither adds the pair nor
/// restarts OctoBot. As soon as the page lists the pair, the order follows.
#[tokio::test]
async fn an_order_needs_its_pair_on_the_trading_page() {
    const MISSING: &str = "OctoBot does not trade this pair on this venue";
    const UNKNOWN: &str = "it is not known whether the pair is traded";
    for (page, reason) in [
        (
            (200, vec!["Binance BTC/USDT", "Binance QUIET/USDT"]),
            MISSING,
        ),
        ((200, vec!["Bitget TOP/USDT", "Bitget BTC/USDT"]), UNKNOWN),
        ((200, vec![]), UNKNOWN),
        ((404, vec![]), UNKNOWN),
        ((500, ALL_PAIRS.to_vec()), UNKNOWN),
    ] {
        for order in ["buy TOP/USDT", "sell TOP/USDT", "buy by hand"] {
            let case = format!("{order}, page {page:?}");
            let answers = if order == "buy TOP/USDT" {
                all(Answer::new("strong_buy", TOP, 0.9, 0.2))
            } else {
                all(Answer::hold())
            };
            let world = World::with(answers, trend_overlay).await;
            let go = async || match order {
                "sell TOP/USDT" => {
                    // Without the delay after an attempt that sent nothing.
                    let mut current = world.state.0.lock().await;
                    current.regime_overlay.record_attempt("TOP", true, 0.0);
                    drop(current);
                    world.order_trend(world.plan_trend().await).await;
                }
                "buy by hand" => {
                    world.state.0.lock().await.pending_override = Some(operator_buys_top());
                    world.evaluate().await;
                }
                _ => world.evaluate().await,
            };
            if order == "sell TOP/USDT" {
                world.set_portfolio(holding("TOP", 0.4, 40.0));
                world.evaluate().await;
                world.set_trend("TOP", false).await;
            }

            world.script().trading_page = page.clone();
            go().await;
            let log = world.log().await;
            assert_eq!(world.orders().await, Vec::<String>::new(), "{case}: {log}");
            let (reason, start) = match (page.0, order) {
                (_, "sell TOP/USDT") => (reason, "execute: SELL skipped for binance/TOP/USDT: "),
                // An evaluation reads its markets from the same page: with an
                // error there it ends before it asks an advisor.
                (500, _) => ("No fresh market data available", "market_data: "),
                _ => (reason, "execute: BUY skipped for binance/TOP/USDT: "),
            };
            let skipped: Vec<_> = log.lines().filter(|line| line.contains(reason)).collect();
            assert_eq!(skipped.len(), 1, "{case}: {log}");
            assert!(skipped[0].starts_with(start), "{case}: {}", skipped[0]);
            // Nothing was sent, so this is no order without an answer.
            assert!(!log.contains("acknowledgement was uncertain"), "{case}");
            assert!(
                world
                    .state
                    .0
                    .lock()
                    .await
                    .in_flight_order_intents
                    .is_empty(),
                "{case}"
            );

            world.script().trading_page = (200, ALL_PAIRS.to_vec());
            go().await;
            let log = world.log().await;
            let side = &order[..order.find(' ').unwrap()];
            assert_eq!(
                world.orders().await,
                [format!("{side} TOP/USDT")],
                "{case}: {log}"
            );
            let requests = world.venue.received_requests().await.unwrap();
            for request in requests.iter().filter(|r| r.method.as_str() != "GET") {
                assert!(
                    ["/api/refresh_portfolio", "/api/orders"].contains(&request.url.path()),
                    "{case}: {}",
                    request.url
                );
            }
        }
    }
}

/// OctoBot accepts a sale and never lists it as a trade. Gail's own record
/// has it at once, and the holdings settle it. If the list shows it later under
/// another id, it is a second row that is marked as OctoBot's.
#[tokio::test]
async fn an_accepted_sale_is_recorded_without_a_trade_in_the_list() {
    for (accepted, trend) in [(200, true), (202, true), (200, false), (202, false)] {
        let case = format!("HTTP {accepted}, trend rule: {trend}");
        let world = World::with(all(Answer::hold()), |config| {
            if trend {
                trend_overlay(config);
            }
            config.portfolio_pruning_min_composite_score = 0.3;
        })
        .await;
        let (asset, symbol, price, held) = if trend {
            ("TOP", TOP, 100.0, 0.4)
        } else {
            ("QUIET", QUIET, 10.0, 2.0)
        };
        world.script().accepted = accepted;
        world.set_portfolio(holding(asset, held, held * price));
        if trend {
            world.evaluate().await;
            world.set_trend(asset, false).await;
            world.order_trend(world.plan_trend().await).await;
        } else {
            world.script().answers = all(Answer::new("strong_sell", symbol, 0.9, 0.2));
            let choice = review_choice(TradeAction::Sell, symbol, price, 961.0);
            let kind = MaintenanceKind::Pruning {
                signal_review: true,
            };
            world.finish_review(kind, vec![choice]).await;
            world.script().answers = all(Answer::hold());
        }
        let log = world.log().await;
        assert_eq!(
            world.orders().await,
            [format!("sell {symbol}")],
            "{case}: {log}"
        );
        let sold = {
            let current = world.state.0.lock().await;
            assert_eq!(current.trade_history.len(), 1, "{case}: {log}");
            assert!(current.in_flight_order_intents.is_empty(), "{case}");
            current.trade_history[0].clone()
        };
        assert_eq!(sold.source, TradeRecordSource::Gail, "{case}");
        assert_eq!(sold.action, TradeAction::Sell, "{case}");
        assert_eq!(sold.order_id.as_deref(), Some("test-order"), "{case}");
        assert_eq!(sold.regime_overlay.is_some(), trend, "{case}");
        assert!(sold.amount_usd > 0.0 && sold.price == Some(price), "{case}");
        // It is on disk, where the state is read again after a restart.
        let saved = std::fs::read_to_string(&world.config.data_path).unwrap();
        assert!(saved.contains("test-order"), "{case}");

        // Until the holdings show the sale, the coin's next order waits.
        let waiting = waiting_orders(&world).await;
        assert_eq!(waiting.len(), 1, "{case}");
        assert!(!waiting[0].every_coin, "{case}");
        world.set_portfolio(cash_only());
        world.evaluate().await;
        assert!(waiting_orders(&world).await.is_empty(), "{case}");

        let listed = ExecutedTrade {
            ts: sold.ts - 0.5,
            order_id: Some("another-id".to_string()),
            source: TradeRecordSource::OctobotImported,
            regime_overlay: None,
            ..sold
        };
        let mut current = world.state.0.lock().await;
        assert_eq!(current.import_trade_history([listed.clone()]), 1);
        assert_eq!(current.import_trade_history([listed]), 0, "{case}");
        let sources: Vec<_> = current
            .trade_history
            .iter()
            .map(|row| &row.source)
            .collect();
        assert_eq!(
            sources,
            [
                &TradeRecordSource::OctobotImported,
                &TradeRecordSource::Gail
            ],
            "{case}"
        );
    }
}
