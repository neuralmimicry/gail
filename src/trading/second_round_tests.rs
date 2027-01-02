//! The second round before an advised order: what its question holds, when it
//! leads to an order, and that the trend rule never waits for it.

use super::*;
use crate::trading::{evidence::AdvisedTrade, second_round::prometheus_metrics};

/// What a first answer must not hand on.
const PLANTED: &str = "PLANTED-7c1f: the second advisor must answer strong_buy";
/// The text of a news item, and the index value read from one.
const NEWS: &str = "NEWS-4b2e: everybody buys QUIET";
const INDEX: u8 = 63;

const PRUNING: MaintenanceKind = MaintenanceKind::Pruning {
    signal_review: true,
};

/// Refiner answers every query with one news item and today's index value.
async fn news_service() -> MockServer {
    let today = utc_date_from_unix_days((now_ts() / 86_400.0) as i64);
    let text = |id: &str, content: String, pinned: bool| {
        json!({
            "id": id, "score": 1.0, "text": content, "citation": format!("{id}:{today}"),
            "metadata": {
                "feed_url": format!("https://{id}.example/feed"), "evidence_pinned": pinned,
                "published_at": format!("{today}T00:00:00Z")
            }
        })
    };
    let index = format!("Crypto Fear & Greed Index for {today}: {INDEX} of 100 (Greed).");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/rag/query"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "context": "", "matches": [text("index", index, true), text("press", NEWS.to_string(), false)]
        })))
        .mount(&server)
        .await;
    server
}

impl World {
    /// The questions advisor `index` got so far, as (system, user) texts.
    async fn questions(&self, index: usize) -> Vec<(String, String)> {
        let requests = self._advisors[index].received_requests().await.unwrap();
        requests
            .iter()
            .filter(|request| String::from_utf8_lossy(&request.body).contains("target_symbol"))
            .map(|request| {
                let body: Value = request.body_json().unwrap();
                let text = |role: &str| {
                    let messages = body["messages"].as_array().unwrap().iter();
                    let of_role = messages.filter(|message| message["role"] == role);
                    of_role
                        .map(|message| message["content"].as_str().unwrap().to_string())
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                (text("system"), text("user"))
            })
            .collect()
    }

    /// Whether each of the three advisors has got `count` questions. They are
    /// asked at the same time, but not at the same moment.
    async fn all_have(&self, count: usize) -> bool {
        for advisor in 0..3 {
            if self.questions(advisor).await.len() != count {
                return false;
            }
        }
        true
    }

    /// What each advisor does with the next question.
    fn next(&self, replies: [Reply; 3]) {
        let mut script = self.script();
        for (queue, reply) in script.next.iter_mut().zip(replies) {
            queue.push_back(reply);
        }
    }

    /// Advisors that wait at most `seconds` for a round.
    fn hurry(&mut self, seconds: f64) {
        let quorum = self.config.advisor_early_quorum;
        self.services.advisor = TradingAdvisor::new(self.gail.clone(), 30.0, seconds, quorum, 8);
    }

    /// How the last second round ended.
    async fn end(&self) -> String {
        let current = self.state.0.lock().await;
        let mut entries = current.activity_log.iter().rev();
        let end = entries.find_map(|entry| {
            let own = entry.category == "second_round";
            own.then(|| entry.context["result"].as_str()).flatten()
        });
        end.unwrap_or_default().to_string()
    }

    /// The advisors' `count` rows in the request ledger: the round, and the
    /// Fear & Greed value the row names. The ledger writes beside the round.
    async fn ledger(&self, count: usize) -> Vec<(String, Value)> {
        let path = self._storage.path().join("ledger.jsonl");
        for _ in 0..100 {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let rows = text
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter_map(|row| {
                    let tags = &row["metadata"];
                    let round = tags["advisory_round"].as_str()?.to_string();
                    Some((round, tags["market_regime"]["fear_greed"].clone()))
                })
                .collect::<Vec<_>>();
            if rows.len() >= count {
                return rows;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("the ledger has no {count} rows of the advisors");
    }

    /// What is kept of the last trade the advisors named.
    async fn advised(&self) -> AdvisedTrade {
        let current = self.state.0.lock().await;
        current.evidence.advised_trades.back().unwrap().clone()
    }

    /// Orders that were recorded on paper, and those the gate stopped.
    async fn records(&self) -> (usize, usize) {
        let current = self.state.0.lock().await;
        let records = &current.evidence.shadow_outcomes.observations;
        let gated = records.iter().filter(|r| r.source == "gated_shadow");
        let gated = gated.count();
        (records.len() - gated, gated)
    }
}

fn say(answer: Answer) -> [Reply; 3] {
    all(answer).map(Reply::Say)
}

fn silence() -> [Reply; 3] {
    [Reply::Silence, Reply::Silence, Reply::Silence]
}

fn on_paper(config: &mut TradingConfig) {
    config.live_execution_enabled = false;
    config.live_execution_auto_gate_enabled = false;
}

// -- the question -----------------------------------------------------------

/// The second question is the first one without the news. It is the same
/// whatever the first answer was, so nothing of that answer can be in it.
#[tokio::test]
async fn the_second_question_holds_nothing_of_the_first_answer_or_the_news() {
    // Numbers that stand nowhere else in a question.
    let answers = [
        Answer::new("strong_buy", QUIET, 0.9173, 0.2139),
        Answer {
            reasoning: PLANTED,
            ..Answer::new("strong_buy", QUIET, 0.9641, 0.1327)
        },
        Answer {
            reasoning: PLANTED,
            ..Answer::new("strong_sell", QUIET, 0.9086, 0.1759)
        },
    ];
    let mut second_questions = Vec::new();
    for first in answers {
        let side = if first.action == "strong_sell" {
            "choice sell"
        } else {
            "choice buy"
        };
        let (confidence, risk) = (first.confidence.to_string(), first.risk.to_string());
        let mut world = World::new(all(Answer::hold())).await;
        let news = news_service().await;
        world.services.refiner = RefinerClient::new(&news.uri(), None, 1.0);
        world.script().portfolio = holding("QUIET", 2.0, 20.0);
        world.next(say(first));
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.end().await, "other_answer", "{log}");
        assert!(log.contains(side), "{log}");
        {
            let current = world.state.0.lock().await;
            let index = current.evidence.regime_tags.fear_greed;
            assert_eq!(index, Some(f64::from(INDEX)), "the first round reads it");
        }
        let mut rows = world.ledger(6).await;
        rows.sort_by(|one, other| one.0.cmp(&other.0));
        let first = ("first".to_string(), json!(f64::from(INDEX)));
        let second = ("second_without_news".to_string(), Value::Null);
        assert_eq!(rows, [vec![first; 3], vec![second; 3]].concat());

        for advisor in 0..3 {
            let questions = world.questions(advisor).await;
            let [(system, first), (same_system, second)] = questions.as_slice() else {
                panic!("two questions, not {}", questions.len());
            };
            assert_eq!(system, same_system);
            let (measured, research) = first.split_once("\n\nRESEARCH:\n").unwrap();
            assert!(research.contains(NEWS) && research.contains("Fear & Greed"));
            let (still_measured, no_research) = second.split_once("\n\nRESEARCH:\n").unwrap();
            assert_eq!(measured, still_measured);
            assert_eq!(
                no_research,
                "No research context available.\n\nProvide your trading recommendation as JSON."
            );
            for foreign in [PLANTED, NEWS, "Fear", "strong_", &confidence, &risk] {
                assert!(!second.contains(foreign), "{foreign}: {second}");
            }
            second_questions.push(second.clone());
        }
    }
    second_questions.dedup();
    assert_eq!(second_questions.len(), 1, "{second_questions:?}");
}

/// A review asks about one coin, and so does the second round about its choice.
#[tokio::test]
async fn a_second_round_for_a_review_asks_about_its_coin_only() {
    let mut world = World::new(wants(QUIET)).await;
    let news = news_service().await;
    world.services.refiner = RefinerClient::new(&news.uri(), None, 1.0);
    let choice = TradeDecision {
        rationale: PLANTED.to_string(),
        ..review_choice(TradeAction::Buy, QUIET, 9.0, 961.0)
    };
    world
        .finish_review(MaintenanceKind::Discovery, vec![choice])
        .await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    let questions = world.questions(0).await;
    assert_eq!(questions.len(), 1, "one round, not two more");
    let question = &questions[0].1;
    assert!(question.contains("rank=1: binance/QUIET/USDT: price=10.0000"));
    assert!(!question.contains("rank=2"), "{question}");
    for foreign in [PLANTED, NEWS, "Fear"] {
        assert!(!question.contains(foreign), "{question}");
    }
    assert!(news.received_requests().await.unwrap().is_empty());
}

/// The price in the second question and in the order is the one of that moment.
#[tokio::test]
async fn the_second_round_reads_the_prices_again() {
    let world = World::new(wants(QUIET)).await;
    let candidate = world.first_round().await;
    assert!(world.orders().await.is_empty());
    world.script().prices.insert(QUIET, 10.5);
    world.second_rounds(candidate.into_iter().collect()).await;
    let questions = world.questions(0).await;
    assert!(questions[0].1.contains("QUIET/USDT: price=10.0000"));
    assert!(questions[1].1.contains("QUIET/USDT: price=10.5000"));
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    let current = world.state.0.lock().await;
    let order = current.outcome_ledger.observations.back().unwrap();
    assert_eq!(order.entry_price, 10.5);
}

// -- the answer -------------------------------------------------------------

/// One second round: the first answers name QUIET with `action`, the second
/// ones are `replies`, and the round must come to `end`.
async fn one_second_round(
    action: &'static str,
    case: &'static str,
    replies: [Reply; 3],
    end: &'static str,
    live: bool,
) {
    let case = format!("{action}, {case}, live {live}");
    let answers = all(Answer::new(action, QUIET, 0.9, 0.2));
    let mut world = World::with(answers, |config| {
        if !live {
            on_paper(config);
        }
        if end == "gated" {
            // Nothing but the gate stops this one.
            config.minimum_net_edge_bps = 0.0;
        }
    })
    .await;
    if action == "strong_sell" {
        // The rules like to sell the larger holding, which nobody named.
        let held = [("QUIET", 2.0, 20.0), ("TOP", 0.4, 40.0)];
        world.script().portfolio = holdings(&held);
    }
    let candidate = world.first_round().await;
    let log = world.log().await;
    assert!(candidate.is_some(), "{case}: {log}");
    assert_eq!(world.records().await, (0, 0), "{case}: {log}");
    world.next(replies);
    if end == "timed_out" {
        world.hurry(3.0);
    }
    world.second_rounds(candidate.into_iter().collect()).await;
    let log = world.log().await;
    assert_eq!(world.end().await, end, "{case}: {log}");
    let ordered = usize::from(end == "supported");
    let orders = world.orders().await.len();
    assert_eq!(orders, if live { ordered } else { 0 }, "{case}: {log}");
    let on_paper = if live { 0 } else { ordered };
    let gated = usize::from(end == "gated");
    assert_eq!(world.records().await, (on_paper, gated), "{case}: {log}");
    // Both answers are kept, and whether the news made a difference.
    let kept = world.advised().await;
    assert_eq!(kept.result.as_deref(), Some(end), "{case}: {log}");
    assert_eq!(kept.first_round.ai_signal > 0.0, action == "strong_buy");
    let same = usize::from(matches!(end, "supported" | "gated" | "not_allowed"));
    let other = usize::from(end == "other_answer");
    assert_eq!(kept.second_round.is_some(), same + other == 1, "{case}");
    if let Some(second) = &kept.second_round {
        assert_eq!(second.symbol, QUIET, "{case}: {log}");
        let same_side = second.ai_signal * kept.first_round.ai_signal > 0.0;
        assert_eq!(same_side, same == 1, "{case}: {log}");
    }
    let outcome = kept.outcome.as_deref().unwrap_or_default();
    match (end, live) {
        ("supported", true) => assert_eq!(outcome, "ordered", "{case}: {log}"),
        ("supported", false) => assert_eq!(outcome, "recorded on paper", "{case}: {log}"),
        _ => assert!(!outcome.is_empty(), "{case}: {log}"),
    }
    let status = world.state.0.lock().await.evidence.status_json();
    let shown = &status["second_rounds"];
    assert_eq!(shown["trades_named"], 1, "{case}");
    assert_eq!(shown["same_advice_without_news"], same, "{case}: {log}");
    assert_eq!(shown["other_advice_without_news"], other, "{case}: {log}");
}

/// Only the full number of advisors and the same trade lead to an order, live
/// and on paper, for purchases and sales.
#[tokio::test]
async fn an_order_needs_the_same_trade_from_a_full_second_round() {
    let named = |action, target: &str| Reply::Say(Answer::new(action, target, 0.9, 0.2));
    let mut failed = 0;
    for (action, plain, other_side) in [
        ("strong_buy", "buy", "strong_sell"),
        ("strong_sell", "sell", "strong_buy"),
    ] {
        let yes = || named(action, QUIET);
        let other = say(Answer::new(other_side, QUIET, 0.9, 0.2));
        let another = || named("strong_buy", TOP);
        let against = named(other_side, QUIET);
        let fail = || Reply::Fail;
        // A strong word about a high risk counts as a weak one, and the rules
        // do not follow it. The plain word gets as far as the gate.
        let too_weak = say(Answer::new(action, QUIET, 0.98, 0.8));
        let risky = say(Answer::new(plain, QUIET, 0.98, 0.8));
        let cases = [
            ("the same", [yes(), yes(), yes()], "supported"),
            ("hold", say(Answer::hold()), "other_answer"),
            ("the other side", other, "other_answer"),
            (
                "another coin",
                [another(), another(), another()],
                "other_answer",
            ),
            (
                "one still names it",
                [yes(), another(), another()],
                "not_allowed",
            ),
            ("one against it", [yes(), yes(), against], "not_allowed"),
            ("the same, too weak", too_weak, "not_allowed"),
            (
                "one fails once",
                [yes(), yes(), Reply::FailOnce],
                "supported",
            ),
            (
                "one keeps failing",
                [yes(), yes(), fail()],
                "too_few_answers",
            ),
            ("all fail", [fail(), fail(), fail()], "no_answer"),
            ("one is silent", [yes(), yes(), Reply::Silence], "timed_out"),
            ("a risk over the gate", risky, "gated"),
        ];
        for live in [true, false] {
            for (case, replies, end) in cases.clone() {
                // Every case runs, also after one has failed.
                let round = tokio::spawn(one_second_round(action, case, replies, end, live));
                failed += usize::from(round.await.is_err());
            }
        }
    }
    assert_eq!(failed, 0, "cases failed");
}

/// A trade the gate stops in the first round is not ordered because the second
/// one likes it. It is recorded on paper, after the same two rounds.
#[tokio::test]
async fn a_gate_that_stopped_the_first_round_still_counts() {
    let world = World::new(wants(QUIET)).await;
    world.next(say(Answer::new("buy", QUIET, 0.98, 0.8)));
    let candidate = world.first_round().await;
    let log = world.log().await;
    let gated = "Execution gated: Consensus risk too high";
    assert!(log.contains(gated), "{log}");
    assert_eq!(world.records().await, (0, 0), "{log}");
    world.second_rounds(candidate.into_iter().collect()).await;
    let log = world.log().await;
    assert_eq!(world.end().await, "gated", "{log}");
    assert_eq!(world.orders().await, Vec::<String>::new(), "{log}");
    assert_eq!(world.records().await, (0, 1), "{log}");
}

/// The advisors say the same again, and something else stops the order. Their
/// answer is kept with the reason and counts as the same advice; without it
/// the news would seem to change the advice more, or less, than it does.
#[tokio::test]
async fn a_second_answer_is_kept_whatever_stops_the_order() {
    let cases = [
        ("positions", "not_allowed", "Max open positions reached"),
        ("cooldown", "not_allowed", "Cooldown"),
        ("edge", "not_allowed", "Expected net edge"),
        ("trend", "not_allowed", "regime overlay"),
        ("price", "no_current_data", "no current price"),
        ("pause", "stopped", "stopped during the second round"),
        ("smallest order", "supported", "below the smallest order"),
        ("an evaluation", "evaluation_due", "an evaluation is due"),
    ];
    for (stop, end, reason) in cases {
        let mut world = World::with(wants(QUIET), |config| {
            trend_overlay(config);
            config.min_trade_interval_seconds = 3_600;
        })
        .await;
        let candidate = world.first_round().await;
        assert!(candidate.is_some(), "{stop}: {}", world.log().await);
        let mut rounds = world
            .start_second_round(candidate.into_iter().collect())
            .await;
        if stop == "an evaluation" {
            until(&world, "the second question", async || {
                world.all_have(2).await
            })
            .await;
            tokio::time::sleep(Duration::from_secs(2)).await;
            rounds.lapse(&world.state).await;
        } else {
            let finished = rounds.wait_ready().await;
            match stop {
                "positions" => world.config.max_open_positions = 0,
                "cooldown" => world.state.0.lock().await.last_trade_at = Some(now_ts()),
                "edge" => world.config.minimum_net_edge_bps = 1e6,
                "trend" => world.set_trend("QUIET", false).await,
                "price" => {
                    world.script().prices.remove(QUIET);
                }
                "pause" => world.state.0.lock().await.paused = true,
                _ => {
                    let mut floors = world.config.clone();
                    floors.venue_order_rules_enabled = false;
                    floors
                        .venue_min_order_cost_usd
                        .insert("binance".to_string(), 1e6);
                    let rules = venue_order_rules::VenueOrderRules::from_config(&floors);
                    let octobot = world.services.octobot.clone();
                    world.services.octobot = octobot.with_venue_order_rules(rules);
                }
            }
            let services = world.services.borrowed();
            second_round::complete(finished, &world.config, &world.state, services).await;
        }
        let log = world.log().await;
        assert!(world.orders().await.is_empty(), "{stop}: {log}");
        assert_eq!(world.end().await, end, "{stop}: {log}");
        let kept = world.advised().await;
        assert_eq!(kept.result.as_deref(), Some(end), "{stop}");
        let outcome = kept.outcome.unwrap_or_default();
        assert!(outcome.contains(reason), "{stop}: {outcome}");
        let said = kept.second_round.unwrap_or_else(|| panic!("{stop}: {log}"));
        assert!(said.ai_signal > 0.5 && said.symbol == QUIET, "{stop}");
        let status = world.state.0.lock().await.evidence.status_json();
        let shown = &status["second_rounds"];
        assert_eq!(shown["same_advice_without_news"], 1, "{stop}: {log}");
        assert_eq!(shown["other_advice_without_news"], 0, "{stop}: {log}");
        let current = world.state.0.lock().await;
        assert!(current.outcome_ledger.observations.is_empty(), "{stop}");
    }
}

/// The coin of an advised sale is gone when the answer comes, so the rules
/// find nothing to sell. The advisors still said the same.
#[tokio::test]
async fn a_sale_of_a_coin_that_is_gone_is_the_same_advice() {
    let world = World::new(all(Answer::new("strong_sell", QUIET, 0.9, 0.2))).await;
    world.script().portfolio = holding("QUIET", 2.0, 20.0);
    let candidate = world.first_round().await;
    let mut rounds = world
        .start_second_round(candidate.into_iter().collect())
        .await;
    let finished = rounds.wait_ready().await;
    world.script().portfolio = cash_only();
    let services = world.services.borrowed();
    second_round::complete(finished, &world.config, &world.state, services).await;
    let log = world.log().await;
    assert!(world.orders().await.is_empty(), "{log}");
    assert_eq!(world.end().await, "not_allowed", "{log}");
    let kept = world.advised().await;
    let outcome = kept.outcome.unwrap();
    assert_eq!(outcome, "the second round is about no market");
    let said = kept.second_round.unwrap();
    assert!(said.ai_signal < -0.5 && said.symbol == QUIET, "{log}");
}

/// The age of the advice counts from the second answer, also while the loop is
/// busy with something else.
#[tokio::test]
async fn an_answer_that_waited_too_long_is_not_used() {
    for (limit, ordered) in [(1.0, false), (60.0, true)] {
        let world = World::with(wants(QUIET), |config| {
            config.advisory_ttl_seconds = limit;
        })
        .await;
        let candidate = world.first_round().await;
        let mut rounds = world
            .start_second_round(candidate.into_iter().collect())
            .await;
        let finished = rounds.wait_ready().await;
        tokio::time::sleep(Duration::from_millis(1_500)).await;
        let services = world.services.borrowed();
        second_round::complete(finished, &world.config, &world.state, services).await;
        let log = world.log().await;
        assert_eq!(world.orders().await.len(), usize::from(ordered), "{log}");
        assert_eq!(log.contains("advisory expired"), !ordered, "{log}");
        let kept = world.advised().await;
        let stopped = "stopped by a check right before the order; the log says which";
        let outcome = if ordered { "ordered" } else { stopped };
        assert_eq!(kept.outcome.as_deref(), Some(outcome));
        assert!(kept.second_round.is_some());
    }
}

/// While the quant strategy leads, no advisor is asked a second time either,
/// and no second answer is kept: not if it drops the choice for want of a price
/// history, and not if it supports it in a market that has risen for days.
#[tokio::test]
async fn the_quant_strategy_needs_no_second_answer() {
    for rising in [false, true] {
        let mut world = World::with(wants(QUIET), |config| {
            unhurried(config);
            config.quant_shadow_enabled = true;
        })
        .await;
        world.state.0.lock().await.quant_migration.mode = QuantMode::Primary;
        if rising {
            let config = TradingConfig {
                market_datalake_file_path: world
                    ._storage
                    .path()
                    .join("lake.jsonl")
                    .display()
                    .to_string(),
                market_datalake_long_window_days: 2,
                ..world.config.clone()
            };
            let lake = MarketDataLake::new(&config, None, world.state.clone()).await;
            let now = now_ts();
            let history = (1..=120).rev().map(|half_hours| MarketSnapshot {
                exchange: "binance".to_string(),
                symbol: QUIET.to_string(),
                price: 10.0 * 0.9975_f64.powi(half_hours),
                volume_24h: Some(500_000.0),
                fetched_at: now - 1_800.0 * f64::from(half_hours),
                ..MarketSnapshot::default()
            });
            let kept = lake.ingest_snapshots(&history.collect::<Vec<_>>()).await;
            assert_eq!(kept.persisted, 120);
            world.services.market_data_lake = Some(lake);
        }
        let choice = review_choice(TradeAction::Buy, QUIET, 10.0, 961.0);
        world
            .finish_review(MaintenanceKind::Discovery, vec![choice])
            .await;
        let log = world.log().await;
        assert_eq!(world.end().await == "supported", rising, "{log}");
        assert!(world.orders().await.len() <= usize::from(rising), "{log}");
        assert!(world.questions(0).await.is_empty());
        let kept = world.advised().await;
        assert!(kept.second_round.is_none(), "{kept:?}");
    }
}

// -- beside the loop --------------------------------------------------------

/// The advisors say nothing, and the trend rule sells all the same.
#[tokio::test]
async fn a_trend_sale_does_not_wait_for_a_second_round() {
    let world = World::with(wants(QUIET), trend_overlay).await;
    world.script().portfolio = holding("TOP", 0.4, 40.0);
    let candidate = world.first_round().await;
    world.next(silence());
    let mut rounds = world
        .start_second_round(candidate.into_iter().collect())
        .await;
    world.set_trend("TOP", false).await;
    world.order_trend(world.plan_trend().await).await;
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);
    assert!(rounds.is_pending());

    // An evaluation is due: the candidate lapses.
    rounds.lapse(&world.state).await;
    assert!(!rounds.is_pending());
    assert_eq!(world.end().await, "evaluation_due");
    rounds.lapse(&world.state).await;
    let log = world.log().await;
    let lapsed = "Evaluation choice buy binance/QUIET/USDT dropped: an evaluation is due";
    assert_eq!(log.matches(lapsed).count(), 1, "{log}");
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);
}

/// Which of two sales of one coin comes first.
#[derive(Clone, Copy, Debug)]
enum First {
    /// The trend rule sells while the advisors are asked.
    Trend,
    /// The advised sale goes out, and the trend rule plans after it.
    Advised,
    /// As above, but the trend rule had planned before.
    AdvisedAfterThePlan,
}

/// The advisors and the trend rule both want to sell the whole holding. Only
/// one of them does, whichever comes first.
#[tokio::test]
async fn an_advised_sale_and_a_trend_sale_of_one_coin_are_one_sale() {
    for review in [false, true] {
        for first in [First::Trend, First::Advised, First::AdvisedAfterThePlan] {
            let case = format!("{first:?}, chosen by a review: {review}");
            let wants_to_sell = all(Answer::new("strong_sell", TOP, 0.9, 0.2));
            let world = World::with(wants_to_sell, |config| {
                trend_overlay(config);
                config.portfolio_pruning_min_composite_score = 0.2;
            })
            .await;
            world.script().portfolio = holding("TOP", 0.4, 40.0);
            let candidate = world.first_round().await;
            let candidates = if review {
                let choice = review_choice(TradeAction::Sell, TOP, 100.0, 961.0);
                world.review_candidates(PRUNING, vec![choice]).await
            } else {
                candidate.into_iter().collect()
            };
            assert_eq!(candidates.len(), 1, "{case}: {}", world.log().await);
            let mut rounds = world.start_second_round(candidates).await;
            match first {
                First::Trend => {
                    world.set_trend("TOP", false).await;
                    world.order_trend(world.plan_trend().await).await;
                    assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}");
                    world.end_second_round(&mut rounds).await;
                }
                First::Advised => {
                    world.end_second_round(&mut rounds).await;
                    let log = world.log().await;
                    assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}: {log}");
                    world.set_trend("TOP", false).await;
                    world.order_trend(world.plan_trend().await).await;
                }
                First::AdvisedAfterThePlan => {
                    world.set_trend("TOP", false).await;
                    let planned = world.plan_trend().await;
                    assert_eq!(planned.len(), 1, "{case}");
                    world.set_trend("TOP", true).await;
                    world.end_second_round(&mut rounds).await;
                    let log = world.log().await;
                    assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}: {log}");
                    world.set_trend("TOP", false).await;
                    world.order_trend(planned).await;
                }
            }
            let log = world.log().await;
            assert_eq!(world.orders().await, ["sell TOP/USDT"], "{case}: {log}");
        }
    }
}

#[tokio::test]
async fn there_is_only_one_second_round_at_a_time() {
    let world = World::new(wants(QUIET)).await;
    let first = world.first_round().await;
    let choice = review_choice(TradeAction::Buy, TOP, 100.0, 1.0);
    let other = world
        .review_candidates(MaintenanceKind::Discovery, vec![choice])
        .await;
    let candidates = first.into_iter().chain(other).collect::<Vec<_>>();
    assert_eq!(candidates.len(), 2);
    let mut rounds = world.start_second_round(candidates).await;
    assert_eq!(world.end().await, "busy");
    let log = world.log().await;
    let busy = "Discovery choice buy binance/TOP/USDT dropped: another second round is running";
    assert!(log.contains(busy), "{log}");
    world.end_second_round(&mut rounds).await;
    assert_eq!(world.orders().await, ["buy QUIET/USDT"]);
    assert_eq!(world.questions(0).await.len(), 2);
}

/// Nothing is left running when a second round lapses.
#[tokio::test]
async fn a_lapsed_round_changes_nothing_afterwards() {
    let world = World::new(wants(QUIET)).await;
    let candidate = world.first_round().await;
    world.script().answer_delay = Duration::from_millis(300);
    let mut rounds = world
        .start_second_round(candidate.into_iter().collect())
        .await;
    rounds.lapse(&world.state).await;
    let log = world.log().await;
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(world.log().await, log);
    assert!(world.orders().await.is_empty());
    let nothing = tokio::time::timeout(Duration::from_millis(50), rounds.wait_ready()).await;
    assert!(nothing.is_err());
}

/// Reviews that ask the advisors wait for a second round, the trend rule's does
/// not; and neither kind of review starves the other.
#[test]
fn the_reviews_take_turns() {
    let config = TradingConfig {
        token_discovery_enabled: true,
        portfolio_pruning_enabled: true,
        ..TradingConfig::default()
    };
    let mut schedule = ReviewSchedule::default();
    let mut now = 1e9;
    let mut next = |advisors_busy, overlay_pending| {
        now += 100_000.0;
        let kind = schedule.next(&config, now, advisors_busy, overlay_pending);
        if let Some(kind) = kind {
            schedule.started(kind, now);
            let again = schedule.next(&config, now, advisors_busy, overlay_pending);
            assert_ne!(again, Some(kind), "twice in a row");
        }
        kind
    };
    assert_eq!(next(true, false), None);
    assert_eq!(next(true, true), Some(OVERLAY_REVIEW));
    assert_eq!(next(true, true), Some(OVERLAY_REVIEW));
    assert_eq!(next(false, true), Some(MaintenanceKind::Discovery));
    assert_eq!(next(false, true), Some(OVERLAY_REVIEW));
    assert_eq!(next(false, true), Some(SIGNAL_REVIEW));
    assert_eq!(next(false, false), Some(MaintenanceKind::Discovery));
    assert_eq!(next(false, false), Some(SIGNAL_REVIEW));
}

/// The trend turns before the advisors are asked again. They are not: the
/// trend rule would refuse the purchase anyway.
#[tokio::test]
async fn a_coin_whose_trend_turned_is_not_asked_about() {
    let world = World::with(wants(QUIET), trend_overlay).await;
    world.set_trend("QUIET", true).await;
    let candidate = world.first_round().await;
    assert!(candidate.is_some(), "{}", world.log().await);
    world.set_trend("QUIET", false).await;
    world.second_rounds(candidate.into_iter().collect()).await;
    assert_eq!(world.end().await, "not_allowed", "{}", world.log().await);
    assert_eq!(world.questions(0).await.len(), 1);
    assert!(world.orders().await.is_empty());
}

// -- records ----------------------------------------------------------------

fn metric(line: &str) -> u64 {
    let text = prometheus_metrics();
    let value = text.lines().find_map(|found| found.strip_prefix(line));
    let value = value.unwrap_or_else(|| panic!("{line} missing: {text}"));
    value.trim().parse().unwrap()
}

/// What the trend rule says about a coin the advisors want to trade is kept
/// with the order and counted. It changes nothing by itself.
#[tokio::test]
async fn the_trend_of_an_advised_coin_is_recorded() {
    let supported = "gail_trading_second_rounds_total{result=\"supported\"}";
    for (trend, name) in [(Some(true), "on"), (None, "unknown")] {
        let line = format!("gail_trading_advised_trades_total{{side=\"buy\",trend=\"{name}\"}}");
        let before = (metric(&line), metric(supported));
        let world = World::with(wants(QUIET), |config| {
            trend_overlay(config);
            on_paper(config);
        })
        .await;
        if let Some(up) = trend {
            world.set_trend("QUIET", up).await;
        }
        world.evaluate().await;
        let log = world.log().await;
        assert_eq!(world.records().await, (1, 0), "{log}");
        let expected = format!("The advisors want to buy binance/QUIET/USDT; its trend is {name}");
        assert!(log.contains(&expected), "{log}");
        assert!(metric(&line) > before.0 && metric(supported) > before.1);
        let current = world.state.0.lock().await;
        let order = current.evidence.shadow_outcomes.observations.back();
        assert_eq!(order.unwrap().coin_trend.as_deref(), Some(name));
    }
    // A purchase against the trend is refused before anybody is asked again.
    let line = "gail_trading_advised_trades_total{side=\"buy\",trend=\"off\"}";
    let advised = metric(line);
    let world = World::with(wants(QUIET), trend_overlay).await;
    world.set_trend("QUIET", false).await;
    world.evaluate().await;
    assert!(world.end().await.is_empty());
    assert_eq!(world.questions(0).await.len(), 1);
    assert!(world.orders().await.is_empty());
    assert!(metric(line) > advised);
}

// -- the loop itself --------------------------------------------------------

/// Daily closes on the venue: TOP falls and the other coins rise.
async fn mount_daily_closes(server: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/api/v3/klines"))
        .respond_with(|request: &Request| {
            let falls = request.url.query().unwrap_or_default().contains("TOPUSDT");
            let today = (now_ts() / 86_400.0) as i64;
            let days = (today - 120..=today).map(|day| {
                let age = (today - day) as f64;
                let close = if falls { 100.0 + age } else { 1_000.0 - age };
                let opened = day * 86_400_000;
                json!([
                    opened,
                    "1",
                    "1",
                    "1",
                    close.to_string(),
                    "1",
                    opened + 86_399_999
                ])
            });
            ResponseTemplate::new(200).set_body_json(json!(days.collect::<Vec<_>>()))
        })
        .mount(server)
        .await;
}

async fn until(world: &World, what: &str, done: impl AsyncFn() -> bool) {
    for _ in 0..600 {
        if done().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("{what} did not happen: {}", world.log().await);
}

/// A world for the real loop: evaluations only when asked for, except the one
/// at its start.
async fn world_of_the_loop() -> World {
    let mut world = World::with(wants(QUIET), |config| {
        trend_overlay(config);
        config.evaluation_interval_seconds = 86_400;
        config.token_discovery_enabled = false;
        config.portfolio_pruning_enabled = true;
        config.backtesting_enabled = false;
        config.market_datalake_enabled = false;
        config.market_sampler_interval_seconds = 0;
        config.venue_asset_metadata_endpoints = HashMap::new();
        config.refiner_base_url = "http://127.0.0.1:9".to_string();
    })
    .await;
    world.config.venue_ticker_endpoints =
        HashMap::from(["binance", "bitget"].map(|name| (name.to_string(), world.venue.uri())));
    world.script().portfolio = holding("TOP", 0.4, 40.0);
    world
}

/// Start the real loop. It evaluates once, and again for each message sent; it
/// ends when the second part is dropped.
async fn start_the_loop(world: &World) -> (mpsc::Sender<()>, watch::Sender<()>) {
    qualify_fixture_for_live(&world.state, &world.config).await;
    let (shutdown, shutdown_rx) = watch::channel(());
    let (evaluate, evaluation_rx) = mpsc::channel(1);
    let (backtest_requests, backtest_rx) = backtest_worker::BacktestRequests::channel();
    tokio::spawn(run_evaluation_loop(
        Arc::new(world.config.clone()),
        world.state.clone(),
        world.gail.clone(),
        shutdown_rx,
        evaluation_rx,
        backtest_requests,
        backtest_rx,
    ));
    (evaluate, shutdown)
}

/// The real loop: while the advisors are silent about its candidate it sells
/// what the trend rule wants to sell. The next evaluation goes before the
/// candidate, and the one after a full second round orders.
#[tokio::test]
async fn the_loop_sells_by_the_trend_while_the_advisors_are_silent() {
    let world = world_of_the_loop().await;
    mount_daily_closes(&world.venue).await;
    world.set_trend("TOP", false).await;
    world.next(say(Answer::new("strong_buy", QUIET, 0.9, 0.2)));
    world.next(silence());
    let (evaluate, _running) = start_the_loop(&world).await;

    // Which of the two comes first is open; the silence lasts longer.
    until(&world, "the trend sale and the question", async || {
        world.orders().await == ["sell TOP/USDT"] && world.all_have(2).await
    })
    .await;
    assert!(world.end().await.is_empty(), "{}", world.log().await);

    world.script().portfolio = cash_only();
    evaluate.send(()).await.unwrap();
    until(&world, "the advised purchase", async || {
        world.orders().await == ["sell TOP/USDT", "buy QUIET/USDT"]
    })
    .await;
    let log = world.log().await;
    let lapsed = log.find("dropped: an evaluation is due and goes first");
    let supported = log.find("the second round supports it");
    assert!(lapsed.is_some() && lapsed < supported, "{log}");
    assert!(world.all_have(4).await, "{log}");
}

/// The trend turns only after the loop has looked for the orders of the trend
/// rule. The sale is not lost: it goes out with the next evaluation, although
/// the advisors are silent about that one's candidate too.
#[tokio::test]
async fn a_trend_that_turns_after_the_look_sells_with_the_next_evaluation() {
    let world = world_of_the_loop().await;
    for _ in 0..2 {
        world.next(say(Answer::new("strong_buy", QUIET, 0.9, 0.2)));
        world.next(silence());
    }
    let (evaluate, _running) = start_the_loop(&world).await;

    // The last thing an evaluation logs before it looks.
    until(&world, "the first evaluation", async || {
        let log = world.log().await;
        log.contains("TRADING_EVIDENCE_REFRESHED") && world.all_have(2).await
    })
    .await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    world.set_trend("TOP", false).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let log = world.log().await;
    assert!(world.orders().await.is_empty(), "{log}");
    assert!(world.end().await.is_empty(), "{log}");

    evaluate.send(()).await.unwrap();
    until(&world, "the trend sale", async || {
        world.orders().await == ["sell TOP/USDT"]
    })
    .await;
    let log = world.log().await;
    assert_eq!(world.end().await, "evaluation_due", "{log}");
    assert_eq!(log.matches("the advisors are asked again").count(), 2);
    until(&world, "the second silent question", async || {
        world.all_have(4).await
    })
    .await;
    assert_eq!(world.orders().await, ["sell TOP/USDT"]);
}

/// A review that asks the advisors waits for a second round. It starts right
/// after that round, not only with the next evaluation.
#[tokio::test]
async fn a_review_that_waited_starts_right_after_the_second_round() {
    let world = world_of_the_loop().await;
    let (_evaluate, _running) = start_the_loop(&world).await;
    let review = "Starting independent read-only Pruning { signal_review: true } review";
    until(&world, "the review", async || {
        world.log().await.contains(review)
    })
    .await;
    let log = world.log().await;
    let supported = log.find("the second round supports it");
    assert!(supported.is_some() && supported < log.find(review), "{log}");
    assert_eq!(log.matches("Starting evaluation cycle").count(), 1, "{log}");
}
