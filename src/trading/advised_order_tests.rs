//! Orders that follow advice, end to end: the evaluation loop, and the fresh
//! look at a review's choice, against a mock OctoBot, a mock venue and three
//! mock advisors. All prices, balances and answers are made up.

use std::sync::Mutex;

use serde_json::Value;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use super::tests::tests::qualify_fixture_for_live;
use super::*;
use crate::config::{GailConfig, ProviderProfile};
use state::TradeOverride;

/// The market the loop ranks first when nobody recommends anything.
const TOP: &str = "TOP/USDT";
/// A quieter market.
const QUIET: &str = "QUIET/USDT";

#[derive(Clone)]
struct Answer {
    action: &'static str,
    target: Option<String>,
    confidence: f64,
    risk: f64,
}

impl Answer {
    fn new(action: &'static str, target: &str, confidence: f64, risk: f64) -> Self {
        Self {
            action,
            target: Some(target.to_string()),
            confidence,
            risk,
        }
    }

    fn hold() -> Self {
        Self {
            action: "hold",
            target: None,
            confidence: 0.8,
            risk: 0.3,
        }
    }
}

type Hook = Box<dyn FnOnce() + Send>;

/// What the mock services answer; a test may change it at any time.
struct Script {
    prices: HashMap<&'static str, f64>,
    portfolio: Value,
    answers: [Answer; 3],
    answer_delay: Duration,
    /// Runs once, when an advisor is next asked about the market.
    when_asked: Option<Hook>,
}

struct World {
    script: Arc<Mutex<Script>>,
    venue: MockServer,
    _advisors: Vec<MockServer>,
    _storage: tempfile::TempDir,
    config: TradingConfig,
    state: SharedTradingState,
    octobot: OctobotClient,
    venue_tickers: VenueTickerClient,
    venue_assets: VenueAssetClient,
    venue_candles: VenueCandleClient,
    refiner: RefinerClient,
    fuzzy_engine: FuzzyEngine,
    advisor: TradingAdvisor,
    decision_engine: DecisionEngine,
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

async fn mount_octobot(server: &MockServer, script: &Arc<Mutex<Script>>) {
    let symbols = json!(["BTC/USDT", QUIET, TOP]);
    let page = ["BTC/USDT", QUIET, TOP]
        .map(|symbol| {
            format!(
                r#"<a href="/symbol_market_status?exchange_id=binance-id&amp;symbol={}">Binance</a>"#,
                symbol.replace('/', "%2F")
            )
        })
        .join("\n");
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
        ("/api/orders", json!([])),
        ("/api/trades", json!([])),
    ] {
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/trading"))
        .respond_with(ResponseTemplate::new(200).set_body_string(page))
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/refresh_portfolio"))
        .respond_with(ResponseTemplate::new(200).set_body_json("Portfolio(s) refreshed"))
        .mount(server)
        .await;
    let portfolio = script.clone();
    Mock::given(method("GET"))
        .and(path("/api/portfolio"))
        .respond_with(move |_: &Request| {
            ResponseTemplate::new(200).set_body_json(portfolio.lock().unwrap().portfolio.clone())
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
            match prices.lock().unwrap().prices.get(symbol.as_str()) {
                Some(price) => ResponseTemplate::new(200)
                    .set_body_json(json!({"symbol": symbol, "last": price, "timestamp": now_ts()})),
                None => ResponseTemplate::new(404),
            }
        })
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/orders"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": "test-order", "status": "submitted"})),
        )
        .mount(server)
        .await;
}

/// The venue's public 24 h statistics: TOP is liquid and rises, QUIET is not.
async fn mount_venue_statistics(server: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/api/v3/ticker/24hr"))
        .respond_with(|_: &Request| {
            let row = |symbol: &str, last: f64, open: f64, volume: f64| {
                json!({"symbol": symbol, "lastPrice": last.to_string(),
                    "openPrice": open.to_string(), "quoteVolume": volume.to_string(),
                    "closeTime": (now_ts() * 1_000.0) as u64})
            };
            ResponseTemplate::new(200).set_body_json(json!([
                row("BTCUSDT", 50_000.0, 49_900.0, 1_500_000_000.0),
                row("TOPUSDT", 100.0, 94.0, 900_000_000.0),
                row("QUIETUSDT", 10.0, 9.9, 5_000_000.0),
            ]))
        })
        .mount(server)
        .await;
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
            let (answer, delay, hook) = {
                let mut script = script.lock().unwrap();
                (
                    script.answers[index].clone(),
                    script.answer_delay,
                    script.when_asked.take(),
                )
            };
            if let Some(hook) = hook {
                hook();
            }
            let content = json!({
                "action": answer.action, "confidence": answer.confidence,
                "reasoning": "test", "suggested_amount_usd": null,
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
            portfolio: cash_only(),
            answers,
            answer_delay: Duration::ZERO,
            when_asked: None,
        }));
        let venue = MockServer::start().await;
        mount_octobot(&venue, &script).await;
        mount_venue_statistics(&venue).await;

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
        Self {
            octobot: OctobotClient::new(&venue.uri(), None, 5.0),
            venue_tickers: VenueTickerClient::new(
                true,
                &HashMap::from([("binance".to_string(), venue.uri())]),
                120.0,
                5.0,
                venue_tickers::DEFAULT_MAX_QUOTE_VOLUME_BTC_MULTIPLE,
            ),
            venue_assets: VenueAssetClient::disabled(),
            venue_candles: VenueCandleClient::disabled(),
            refiner: RefinerClient::new("http://127.0.0.1:9", None, 1.0),
            fuzzy_engine: FuzzyEngine::new(),
            advisor: TradingAdvisor::new(service, 30.0, 60.0, config.advisor_early_quorum, 8),
            decision_engine: DecisionEngine::new(config.fuzzy_weight),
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

    /// One cycle of the evaluation loop.
    async fn evaluate(&self) {
        let data_path = PathBuf::from(&self.config.data_path);
        run_single_evaluation(
            &self.config,
            &self.state,
            EvaluationServices {
                octobot: &self.octobot,
                venue_tickers: &self.venue_tickers,
                venue_assets: &self.venue_assets,
                venue_candles: &self.venue_candles,
                refiner: &self.refiner,
                fuzzy_engine: &self.fuzzy_engine,
                advisor: &self.advisor,
                decision_engine: &self.decision_engine,
                market_data_lake: None,
                data_path: &data_path,
                primary_advisory_task: &mut None,
            },
        )
        .await;
    }

    /// A finished review hands its choices to the loop.
    async fn finish_review(&self, kind: MaintenanceKind, decisions: Vec<TradeDecision>) {
        complete_maintenance_review(
            Ok(MaintenanceReviewResult {
                kind,
                decisions,
                model_fingerprint: self.advisor.qualification_fingerprint(),
            }),
            &self.config,
            &self.state,
            self.services(),
        )
        .await;
    }

    fn services(&self) -> MaintenanceServices<'_> {
        MaintenanceServices {
            octobot: &self.octobot,
            venue_tickers: &self.venue_tickers,
            venue_assets: &self.venue_assets,
            venue_candles: &self.venue_candles,
            refiner: &self.refiner,
            fuzzy_engine: &self.fuzzy_engine,
            advisor: &self.advisor,
            decision_engine: &self.decision_engine,
            market_data_lake: None,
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
    execute_if_warranted(&world.octobot, &choice, &world.state, &world.config, None).await;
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
        "the age counts from the fresh round: {path:?}"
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
            "the fresh round says hold",
        ),
        (
            "the advisors now want to sell it",
            |script| script.answers = all(Answer::new("strong_sell", QUIET, 0.9, 0.2)),
            "the fresh round says",
        ),
        (
            "the advisors now name another coin",
            |script| script.answers = all(Answer::new("strong_buy", TOP, 0.9, 0.2)),
            "the fresh round says hold",
        ),
        (
            "only one advisor still names it",
            |script| {
                let named = |target: &str| Answer::new("strong_buy", target, 0.9, 0.2);
                script.answers = [named(QUIET), named(TOP), named(TOP)];
            },
            "fresh",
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
            log.contains("Discovery choice Buy binance/QUIET/USDT dropped: ")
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
    world.octobot =
        world
            .octobot
            .clone()
            .with_venue_order_rules(venue_order_rules::VenueOrderRules::new(
                false,
                &HashMap::new(),
                &HashMap::from([("binance".to_string(), 10.0)]),
                1.0,
            ));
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

/// The review's own minimum score applies to the fresh round as well.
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
        plan_non_portfolio_discovery_cycle(&world.config, &world.state, world.services()).await;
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
        log.contains("stopped during the fresh round: an operator override is pending"),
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
            let outcome =
                execute_if_warranted(&world.octobot, &decision, &world.state, &world.config, None)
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
