//! The second round before an advised order.
//!
//! What the advisors say first only names a candidate: a coin and a side.
//! Before anything is ordered, live or on paper, the same advisors are asked
//! again with current prices, without the news and without the Fear & Greed
//! value that is read from them. The order comes from that answer alone: the
//! holdings, the prices and the history are read again, the same rules decide,
//! and the age of the advice counts from that answer. Another side, another
//! coin, too few answers or a check that fails means no order; the reason is
//! logged and counted.
//!
//! The second question takes measurements only (`ask`). Nothing from the
//! first answer reaches it: neither the side nor a reason, a confidence or an
//! amount.
//!
//! Advisors take minutes, so the round runs beside the evaluation loop
//! (`SecondRounds`), which meanwhile places the orders of the trend rule.
//! Only the loop itself decides and orders (`complete`), one thing at a time.
//! There is at most one second round, and a due evaluation goes before it.
//!
//! What both rounds said is kept in `EvidenceState::advised_trades`, which
//! shows how often the advisors want the same trade without the news. Every
//! complete second answer is kept, whatever became of the trade, or that share
//! would be wrong.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{
    evidence::{AdvisedTrade, RoundRecord},
    *,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Evaluation,
    Discovery,
    Pruning,
}

/// What a first round wants to trade.
#[derive(Clone, Debug)]
pub(super) struct Candidate {
    origin: Origin,
    /// What the first round said, for the record. Nothing of it may reach the
    /// second question.
    first: RoundRecord,
    side: &'static str,
    /// Venue and pair of each market the second question is about.
    asked_about: Vec<(String, String)>,
    model_fingerprint: Option<String>,
    /// Why the advisor gates stopped the first round. What the second one
    /// supports is then only recorded on paper.
    blocked: Option<String>,
}

impl Candidate {
    /// `asked_about`: the markets of the evaluation's question.
    pub(super) fn from_evaluation(
        decision: &TradeDecision,
        asked_about: &[MarketSnapshot],
        blocked: Option<String>,
        model_fingerprint: Option<String>,
    ) -> Option<Self> {
        let mut candidate = Self::new(Origin::Evaluation, decision, model_fingerprint)?;
        candidate.blocked = blocked;
        candidate.asked_about = asked_about
            .iter()
            .map(|market| (market.exchange.clone(), market.symbol.clone()))
            .collect();
        // An advisor may name a coin that was not in the question.
        if !asked_about
            .iter()
            .any(|market| is_market(market, &candidate.first.exchange, &candidate.first.symbol))
        {
            let own = (
                candidate.first.exchange.clone(),
                candidate.first.symbol.clone(),
            );
            candidate.asked_about.push(own);
        }
        Some(candidate)
    }

    /// A review asks about one coin at a time, and so does its second round.
    pub(super) fn chosen_by_review(
        kind: MaintenanceKind,
        decision: &TradeDecision,
        model_fingerprint: &Option<String>,
    ) -> Option<Self> {
        let origin = match kind {
            MaintenanceKind::Discovery => Origin::Discovery,
            MaintenanceKind::Pruning { .. } => Origin::Pruning,
        };
        let mut candidate = Self::new(origin, decision, model_fingerprint.clone())?;
        candidate.asked_about = vec![(
            candidate.first.exchange.clone(),
            candidate.first.symbol.clone(),
        )];
        Some(candidate)
    }

    fn new(
        origin: Origin,
        decision: &TradeDecision,
        model_fingerprint: Option<String>,
    ) -> Option<Self> {
        Some(Self {
            origin,
            first: RoundRecord::of(decision),
            side: trade_action_side(&decision.action)?,
            asked_about: Vec::new(),
            model_fingerprint,
            blocked: None,
        })
    }

    fn label(&self) -> String {
        format!(
            "{} {}/{}",
            self.side, self.first.exchange, self.first.symbol
        )
    }

    /// A purchase of the coin, for the checks that read a decision.
    fn purchase(&self) -> TradeDecision {
        TradeDecision {
            action: TradeAction::Buy,
            exchange: self.first.exchange.clone(),
            symbol: self.first.symbol.clone(),
            ..TradeDecision::hold("")
        }
    }
}

fn is_market(market: &MarketSnapshot, exchange: &str, symbol: &str) -> bool {
    market.exchange.eq_ignore_ascii_case(exchange) && market.symbol.eq_ignore_ascii_case(symbol)
}

/// How a second round ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// The order goes to the execution checks.
    Supported,
    /// Supported, but stopped by the advisor gates: a record on paper.
    Gated,
    /// Without the news the advisors say something else about the coin.
    OtherAnswer,
    LowScore,
    NoAnswer,
    TooFewAnswers,
    TimedOut,
    NoCurrentData,
    /// The coin may not be traded now, or the advisors say the same and Gail's
    /// own rules make no order of it.
    NotAllowed,
    Stopped,
    EvaluationDue,
    Busy,
    Failed,
}

impl End {
    const ALL: [(Self, &'static str); 13] = [
        (Self::Supported, "supported"),
        (Self::Gated, "gated"),
        (Self::OtherAnswer, "other_answer"),
        (Self::LowScore, "low_score"),
        (Self::NoAnswer, "no_answer"),
        (Self::TooFewAnswers, "too_few_answers"),
        (Self::TimedOut, "timed_out"),
        (Self::NoCurrentData, "no_current_data"),
        (Self::NotAllowed, "not_allowed"),
        (Self::Stopped, "stopped"),
        (Self::EvaluationDue, "evaluation_due"),
        (Self::Busy, "busy"),
        (Self::Failed, "failed"),
    ];

    fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }

    fn because(self, reason: impl Into<String>) -> Refusal {
        Refusal {
            end: self,
            reason: reason.into(),
            second: None,
        }
    }
}

/// Why a candidate is not ordered.
#[derive(Clone, Debug)]
pub(super) struct Refusal {
    end: End,
    reason: String,
    /// What the second round comes to, if it got that far.
    second: Option<Box<RoundRecord>>,
}

impl Refusal {
    fn after(mut self, decision: &TradeDecision) -> Self {
        self.second = Some(Box::new(RoundRecord::of(decision)));
        self
    }
}

/// The advisors' second answer.
pub(super) struct SecondAnswer {
    /// `None`: the quant strategy leads, and no advisor is asked.
    round: Option<advisor::AiConsensus>,
    at: f64,
}

impl SecondAnswer {
    /// What the advisors say about the candidate's coin, as a hold: nothing is
    /// decided from it yet. `None`: no advisor was asked.
    fn undecided(&self, candidate: &Candidate) -> Option<Box<RoundRecord>> {
        let named = |hint: &str| names_coin(hint, &candidate.first.symbol);
        let (advice, _) = advisor::advice_for_coin(self.round.as_ref()?, named);
        Some(Box::new(RoundRecord::of(&TradeDecision {
            exchange: candidate.first.exchange.clone(),
            symbol: candidate.first.symbol.clone(),
            ai_signal: advice.signal,
            ai_confidence: advice.confidence,
            created_at: self.at,
            ..TradeDecision::hold("")
        })))
    }
}

/// A second round that has ended, for the loop.
pub(super) struct Finished {
    candidate: Candidate,
    answer: Result<SecondAnswer, Refusal>,
}

/// The one place for a second round that runs beside the loop.
pub(super) struct SecondRounds {
    worker: review_worker::ReadOnlyReview<Result<SecondAnswer, Refusal>>,
    candidate: Option<Candidate>,
}

impl SecondRounds {
    pub(super) fn new() -> Self {
        Self {
            worker: review_worker::ReadOnlyReview::new(),
            candidate: None,
        }
    }

    pub(super) fn is_pending(&self) -> bool {
        self.worker.is_pending()
    }

    /// Ask the advisors about `candidate`, unless a second round runs already.
    pub(super) async fn offer(
        &mut self,
        candidate: Candidate,
        config: &Arc<TradingConfig>,
        state: &SharedTradingState,
        services: &LoopServices,
    ) {
        if self.is_pending() {
            let busy = End::Busy.because("another second round is running");
            refuse(state, &candidate, &busy).await;
            return;
        }
        state
            .log_skip(
                "info",
                "second_round",
                format!(
                    "{:?} names {}; the advisors are asked again without news before any order",
                    candidate.origin,
                    candidate.label()
                ),
                json!({
                    "exchange": candidate.first.exchange,
                    "symbol": candidate.first.symbol,
                    "markets": candidate.asked_about.len(),
                    "gate_reason": candidate.blocked,
                }),
            )
            .await;
        let (config, state, services) = (config.clone(), state.clone(), services.clone());
        let asked = candidate.clone();
        self.worker
            .start(async move { ask(&config, &state, services.borrowed(), &asked).await });
        self.candidate = Some(candidate);
    }

    /// An evaluation is due: it goes first, and the candidate lapses. Nothing
    /// of its round is still under way when this returns.
    pub(super) async fn lapse(&mut self, state: &SharedTradingState) {
        let answer = self.worker.cancel().await.and_then(Result::ok);
        if let Some(candidate) = self.candidate.take() {
            let mut due = End::EvaluationDue.because("an evaluation is due and goes first");
            due.second = answer.and_then(|answer| answer.undecided(&candidate));
            refuse(state, &candidate, &due).await;
        }
    }

    /// Cancellation-safe; without a second round it waits for ever.
    pub(super) async fn wait_ready(&mut self) -> Finished {
        let answer = self.worker.wait_ready().await;
        let Some(candidate) = self.candidate.take() else {
            return std::future::pending().await;
        };
        let answer = answer.unwrap_or_else(|error| {
            Err(End::Failed.because(format!("the second round ended early: {error}")))
        });
        Finished { candidate, answer }
    }
}

/// The world as it is now, for one candidate.
struct Look {
    portfolio: OctobotPortfolio,
    snapshots: Vec<MarketSnapshot>,
    /// The candidate's market, with a price fetched by this look.
    market: MarketSnapshot,
    features: HashMap<String, MarketHistoricalFeatures>,
    exclusions: Arc<AssetExclusions>,
    trade_floor_usd: f64,
}

/// The price of the candidate's market, if it was fetched since `started_at`.
/// Every price is asked for again here; an earlier one must never pass.
fn price_since<'a>(
    started_at: f64,
    snapshots: &'a [MarketSnapshot],
    candidate: &Candidate,
) -> Option<&'a MarketSnapshot> {
    snapshots.iter().find(|snapshot| {
        is_market(snapshot, &candidate.first.exchange, &candidate.first.symbol)
            && snapshot.fetched_at >= started_at
    })
}

/// Read holdings, prices and history again, and check that the candidate may
/// still be traded.
async fn look(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    candidate: &Candidate,
) -> Result<Look, Refusal> {
    let MaintenanceServices {
        octobot,
        venue_tickers,
        venue_assets,
        venue_candles,
        market_data_lake,
        ..
    } = services;
    let started_at = now_ts();
    let portfolio = holdings::read(octobot, state, config)
        .await
        .map_err(|error| End::NoCurrentData.because(format!("holdings unavailable: {error}")))?;

    let (target_exchanges, target_currencies) = resolve_target_market_filters(config, state).await;
    let limit = match candidate.origin {
        Origin::Evaluation => OCTOBOT_MARKET_SNAPSHOT_HARD_LIMIT,
        Origin::Discovery | Origin::Pruning => config.token_discovery_snapshot_limit,
    };
    let sampled = octobot
        .get_all_market_snapshots(&target_exchanges, &target_currencies, limit)
        .await;
    let asked_about = octobot
        .get_market_snapshots_for_targets(&candidate.asked_about)
        .await;
    let mut snapshots = filter_fresh_market_snapshots(
        merge_market_snapshots(sampled, asked_about),
        config.market_snapshot_ttl_seconds,
    );
    report_price_gaps(state, octobot, "Second round", started_at).await;
    enrich_with_venue_statistics(venue_tickers, &mut snapshots).await;
    let market = price_since(started_at, &snapshots, candidate)
        .cloned()
        .ok_or_else(|| End::NoCurrentData.because("no current price"))?;
    let features =
        persisted_market_history(state, market_data_lake, &snapshots, "Second round").await;
    let exclusions = refresh_asset_exclusions(config, state, venue_assets).await;
    let trade_floor_usd = effective_micro_trade_floor_usd(state, config).await;

    let may_not = match candidate.origin {
        Origin::Evaluation => {
            exclude_unbuyable_markets(&mut snapshots, &exclusions);
            let gone = price_since(started_at, &snapshots, candidate).is_none();
            gone.then_some("Gail may not buy this market any more")
        }
        Origin::Discovery => {
            let still_a_candidate = is_discovery_candidate(
                &market,
                &portfolio,
                trade_floor_usd,
                &listed_base_assets(&snapshots),
                &exclusions,
            );
            (!still_a_candidate).then_some("discovery may not buy it any more: held or excluded")
        }
        Origin::Pruning => {
            let overlay_managed = regime_overlay::overlay_managed_assets(config, state).await;
            select_portfolio_pruning_candidates(
                std::slice::from_ref(&market),
                &portfolio,
                config.portfolio_pruning_min_holding_usd,
                1,
                config.portfolio_pruning_include_dust,
                &overlay_managed,
            )
            .is_empty()
            .then_some(
                "pruning may not sell it any more: not held, too small, or left to the trend overlay",
            )
        }
    };
    if let Some(reason) = may_not {
        return Err(End::NotAllowed.because(reason));
    }
    if candidate.side == "buy"
        && let Some(reason) =
            regime_overlay::buy_block_reason(config, state, venue_candles, &candidate.purchase())
                .await
    {
        return Err(End::NotAllowed.because(reason));
    }
    Ok(Look {
        portfolio,
        snapshots,
        market,
        features,
        exclusions,
        trade_floor_usd,
    })
}

/// Ask the second question, with everything in it read again. This runs beside
/// the loop and orders nothing.
async fn ask(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    candidate: &Candidate,
) -> Result<SecondAnswer, Refusal> {
    if quant_leads(config, state).await {
        return Ok(SecondAnswer {
            round: None,
            at: now_ts(),
        });
    }
    let now = look(config, state, services, candidate).await?;
    let markets = candidate
        .asked_about
        .iter()
        .filter_map(|(exchange, symbol)| {
            let mut current = now.snapshots.iter();
            current.find(|market| is_market(market, exchange, symbol))
        })
        .cloned()
        .collect::<Vec<_>>();
    let (round, answers) = services
        .advisor
        .consult_without_news(
            &markets,
            &now.features,
            &now.portfolio,
            config.max_parallel_advisors,
        )
        .await;
    if answers.came < answers.wanted {
        let end = match answers.came {
            _ if answers.timed_out => End::TimedOut,
            0 => End::NoAnswer,
            _ => End::TooFewAnswers,
        };
        return Err(end.because(format!(
            "{} of {} answers came{}",
            answers.came,
            answers.wanted,
            if answers.timed_out {
                " before the time was up"
            } else {
                ""
            }
        )));
    }
    Ok(SecondAnswer {
        round: Some(round),
        at: now_ts(),
    })
}

/// Decide from the second answer alone, on holdings, prices and history that
/// are read again, by the rules of the first round.
async fn decide(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    candidate: &Candidate,
    answer: SecondAnswer,
) -> Result<(TradeDecision, GateRecord), Refusal> {
    if answer.round.is_none() != quant_leads(config, state).await {
        return Err(End::Stopped.because("the leading strategy changed"));
    }
    let now = look(config, state, services, candidate).await?;
    let (mut decision, mut gate) = match (candidate.origin, answer.round) {
        (Origin::Evaluation, Some(round)) => {
            decide_like_the_evaluation(config, state, services, candidate, &now, round).await?
        }
        (_, round) => decide_like_a_review(config, state, services, candidate, &now, round).await?,
    };
    // The answer's age counts, not that of this look.
    decision.created_at = decision.created_at.min(answer.at);
    gate.blocked = candidate.blocked.clone().or(gate.blocked);
    Ok((decision, gate))
}

/// Whether the second round wants what the first one named.
fn same_trade(candidate: &Candidate, decision: &TradeDecision) -> Result<(), Refusal> {
    let second = RoundRecord::of(decision);
    if candidate.first.wants_same_trade(&second) {
        return Ok(());
    }
    Err(End::OtherAnswer
        .because(format!(
            "the second round says {} {}/{}: {}",
            decision.action, decision.exchange, decision.symbol, decision.rationale
        ))
        .after(decision))
}

async fn decide_like_the_evaluation(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    candidate: &Candidate,
    now: &Look,
    round: advisor::AiConsensus,
) -> Result<(TradeDecision, GateRecord), Refusal> {
    let round = without_excluded_buys(state, &now.exclusions, round).await;
    let regime = compute_market_regime_contagion(&now.snapshots);
    let best_ranked =
        select_best_market_candidate_with_evidence(&now.snapshots, &now.features, |_| true, 0.0);
    let regime_tags = own_regime_tags(state).await;
    let markets = RoundMarkets {
        snapshots: &now.snapshots,
        features: &now.features,
        regime: &regime,
        best_ranked: best_ranked.as_ref(),
        portfolio: &now.portfolio,
        regime_tags: &regime_tags,
        trade_floor_usd: now.trade_floor_usd,
    };
    let weighed = weigh_round(config, state, &round, markets, None).await;
    let Some(target) = weighed.target.snapshot.as_ref() else {
        return Err(End::OtherAnswer.because("the second round is about no market"));
    };
    let inputs = compute_fuzzy_inputs(
        Some(target),
        now.features
            .get(&market_feature_key(&target.exchange, &target.symbol)),
        &weighed.consensus,
        &refiner::ResearchContext::empty(String::new()),
        &now.portfolio,
        Some(&regime),
        config,
    );
    let fuzzy = services.fuzzy_engine.evaluate(&inputs);
    let mut decision = {
        let current = state.0.lock().await;
        decide_market_for_target(
            services.decision_engine,
            &fuzzy,
            &weighed.consensus,
            target,
            &current,
            config,
        )
        .0
    };
    decision.holdings = now.portfolio.gaps.mark();
    same_trade(candidate, &decision)?;
    if let Some(reason) = weighed.target.override_reason {
        let refusal = End::NotAllowed.because(format!("target validation failed: {reason}"));
        return Err(refusal.after(&decision));
    }
    let gate = GateRecord::new(&weighed.risk, weighed.blocked);
    Ok((decision, gate))
}

async fn decide_like_a_review(
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
    candidate: &Candidate,
    now: &Look,
    round: Option<advisor::AiConsensus>,
) -> Result<(TradeDecision, GateRecord), Refusal> {
    let regime = compute_market_regime_contagion(&now.snapshots);
    let symbol = SymbolUnderReview {
        snapshot: &now.market,
        in_portfolio: snapshot_in_portfolio(&now.market, &now.portfolio),
        features: now.features.get(&market_feature_key(
            &now.market.exchange,
            &now.market.symbol,
        )),
        portfolio: &now.portfolio,
        market_regime: Some(&regime),
    };
    let regime_tags = own_regime_tags(state).await;
    let EvaluatedSymbol {
        mut decision,
        scorecard,
        gate,
    } = judge_symbol(config, state, services, symbol, round, &regime_tags).await;
    same_trade(candidate, &decision)?;
    let (score, minimum) = if candidate.side == "buy" {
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
        let refusal =
            End::LowScore.because(format!("its second score {score:.3} is below {minimum:.3}"));
        return Err(refusal.after(&decision));
    }
    decision.reviewed = true;
    if candidate.side == "sell" && !sell_all_of_it(&mut decision, &now.portfolio, &now.snapshots) {
        let refusal = End::NoCurrentData.because("the value of the holding is unknown");
        return Err(refusal.after(&decision));
    }
    Ok((decision, gate))
}

/// The market regime as Gail measures it, without the value from the news.
async fn own_regime_tags(state: &SharedTradingState) -> RegimeTags {
    state.0.lock().await.evidence.regime_tags.without_index()
}

/// An order the second round supports.
pub(super) struct Supported {
    candidate: Candidate,
    decision: TradeDecision,
    gate: GateRecord,
}

impl Supported {
    /// Run the execution checks and order, or record the order on paper.
    pub(super) async fn place(
        self,
        octobot: &OctobotClient,
        state: &SharedTradingState,
        config: &TradingConfig,
    ) {
        let outcome = execute_with_gate_record(
            octobot,
            &self.decision,
            state,
            config,
            self.candidate.model_fingerprint.as_deref(),
            &self.gate,
        )
        .await;
        if self.gate.blocked.is_none() {
            let evidence = &mut state.0.lock().await.evidence;
            evidence.note_outcome(&self.candidate.first, outcome.summary());
        }
    }
}

/// Decide about a candidate whose second round has ended, and order. Only the
/// loop calls this.
pub(super) async fn complete(
    finished: Finished,
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
) {
    if let Some(order) = settle(finished, config, state, services).await {
        order.place(services.octobot, state, config).await;
    }
}

/// What the second round of a candidate comes to.
pub(super) async fn settle(
    finished: Finished,
    config: &TradingConfig,
    state: &SharedTradingState,
    services: MaintenanceServices<'_>,
) -> Option<Supported> {
    let Finished { candidate, answer } = finished;
    let undecided = answer.as_ref().ok();
    let undecided = undecided.and_then(|answer| answer.undecided(&candidate));
    let fingerprint = candidate.model_fingerprint.as_deref();
    let stopped = || async {
        let current = state.0.lock().await;
        let running = services.advisor.qualification_fingerprint();
        plan_stopped(&current, fingerprint, running.as_deref()).map(|reason| {
            End::Stopped.because(format!("stopped during the second round: {reason}"))
        })
    };
    let mut decided = match (stopped().await, answer) {
        (Some(refusal), _) | (None, Err(refusal)) => Err(refusal),
        (None, Ok(answer)) => decide(config, state, services, &candidate, answer).await,
    };
    // Looking again took time.
    if let Ok((decision, _)) = &decided
        && let Some(refusal) = stopped().await
    {
        decided = Err(refusal.after(decision));
    }
    let (decision, gate) = match decided {
        Ok(decided) => decided,
        Err(mut refusal) => {
            // Only what the advisors say about the candidate's coin is kept and
            // compared, whatever market the rules looked at afterwards.
            let about_the_coin = refusal
                .second
                .filter(|second| names_coin(&second.symbol, &candidate.first.symbol));
            refusal.second = undecided.map(|said| about_the_coin.unwrap_or(said));
            let second = refusal.second.as_deref();
            if refusal.end == End::OtherAnswer
                && second.is_some_and(|second| candidate.first.same_advice(second))
            {
                refusal.end = End::NotAllowed;
            }
            refuse(state, &candidate, &refusal).await;
            return None;
        }
    };
    let end = if gate.blocked.is_some() {
        End::Gated
    } else {
        End::Supported
    };
    let second = undecided.map(|_| RoundRecord::of(&decision));
    let outcome = gate.blocked.as_deref();
    close(state, &candidate, end, second.as_ref(), outcome).await;
    let verdict = match &gate.blocked {
        Some(reason) => format!("supports it, but it is only recorded: {reason}"),
        None => "supports it".to_string(),
    };
    state
        .log_skip(
            "info",
            "second_round",
            format!(
                "{:?} choice {}: the second round {verdict}",
                candidate.origin,
                candidate.label()
            ),
            json!({
                "exchange": decision.exchange,
                "symbol": decision.symbol,
                "result": end.name(),
                "first_round": candidate.first,
                "second_round": second,
                "seconds_since_named": now_ts() - candidate.first.at,
                "gate_reason": gate.blocked,
            }),
        )
        .await;
    Some(Supported {
        candidate,
        decision,
        gate,
    })
}

/// The candidate is not ordered: one line with the reason, and a count.
async fn refuse(state: &SharedTradingState, candidate: &Candidate, refusal: &Refusal) {
    let second = refusal.second.as_deref();
    close(state, candidate, refusal.end, second, Some(&refusal.reason)).await;
    state
        .log_skip(
            "info",
            "second_round",
            format!(
                "{:?} choice {} dropped: {}",
                candidate.origin,
                candidate.label(),
                refusal.reason
            ),
            json!({
                "exchange": candidate.first.exchange,
                "symbol": candidate.first.symbol,
                "result": refusal.end.name(),
                "reason": refusal.reason,
                "first_round": candidate.first,
                "second_round": refusal.second,
                "seconds_since_named": now_ts() - candidate.first.at,
                "gate_reason": candidate.blocked,
            }),
        )
        .await;
}

// ---------------------------------------------------------------------------
// Counts
// ---------------------------------------------------------------------------

static ENDS: [AtomicU64; End::ALL.len()] = [const { AtomicU64::new(0) }; End::ALL.len()];

/// Count how a candidate's second round ended and keep what it said.
async fn close(
    state: &SharedTradingState,
    candidate: &Candidate,
    end: End,
    second: Option<&RoundRecord>,
    outcome: Option<&str>,
) {
    ENDS[end as usize].fetch_add(1, Relaxed);
    let evidence = &mut state.0.lock().await.evidence;
    evidence.end_second_round(&candidate.first, second, end.name(), outcome);
}

const SIDES: [&str; 2] = ["buy", "sell"];
const TRENDS: [&str; 3] = ["on", "off", "unknown"];
static ADVISED: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

/// Record a trade the first round named, and what the trend rule says about
/// its coin. It decides nothing here: purchases against the trend are refused
/// elsewhere.
pub(super) async fn note_advised(state: &SharedTradingState, candidate: &Candidate) {
    let mut current = state.0.lock().await;
    let trend = coin_trend(&current, &candidate.first.symbol);
    for (side, by_trend) in SIDES.iter().zip(&ADVISED) {
        for (name, count) in TRENDS.iter().zip(by_trend) {
            if *side == candidate.side && *name == trend {
                count.fetch_add(1, Relaxed);
            }
        }
    }
    current.evidence.record_advised_trade(AdvisedTrade {
        origin: format!("{:?}", candidate.origin),
        coin_trend: trend.to_string(),
        gate_reason: candidate.blocked.clone(),
        first_round: candidate.first.clone(),
        second_round: None,
        result: None,
        outcome: None,
    });
    current.log(
        "info",
        "second_round",
        format!(
            "The advisors want to {}; its trend is {trend}",
            candidate.label()
        ),
        json!({
            "exchange": candidate.first.exchange,
            "symbol": candidate.first.symbol,
            "side": candidate.side,
            "trend": trend,
            "first_round": candidate.first,
        }),
    );
}

/// The trend rule's signal for the coin of `symbol`: `on`, `off` or `unknown`.
pub(super) fn coin_trend(state: &TradingState, symbol: &str) -> &'static str {
    let coin = symbol_base_asset(symbol).unwrap_or_default();
    state.regime_overlay.signal_for(coin).as_str()
}

pub fn prometheus_metrics() -> String {
    let mut out = String::from(
        "# HELP gail_trading_second_rounds_total Trades the advisors named first, by how their second round without news ended.\n# TYPE gail_trading_second_rounds_total counter\n",
    );
    for ((_, name), count) in End::ALL.iter().zip(&ENDS) {
        out.push_str(&format!(
            "gail_trading_second_rounds_total{{result=\"{name}\"}} {}\n",
            count.load(Relaxed)
        ));
    }
    out.push_str(
        "# HELP gail_trading_advised_trades_total Trades the advisors named first, by side and by what the trend rule says about the coin.\n# TYPE gail_trading_advised_trades_total counter\n",
    );
    for (side, by_trend) in SIDES.iter().zip(&ADVISED) {
        for (trend, count) in TRENDS.iter().zip(by_trend) {
            out.push_str(&format!(
                "gail_trading_advised_trades_total{{side=\"{side}\",trend=\"{trend}\"}} {}\n",
                count.load(Relaxed)
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(symbol: &str, asked_about: &[MarketSnapshot]) -> Candidate {
        let mut decision = TradeDecision::hold("");
        decision.action = TradeAction::Buy;
        decision.exchange = "binance".to_string();
        decision.symbol = symbol.to_string();
        Candidate::from_evaluation(&decision, asked_about, None, None).unwrap()
    }

    fn price(exchange: &str, symbol: &str, fetched_at: f64) -> MarketSnapshot {
        MarketSnapshot {
            exchange: exchange.to_string(),
            symbol: symbol.to_string(),
            price: 10.0,
            fetched_at,
            ..MarketSnapshot::default()
        }
    }

    #[test]
    fn only_a_price_fetched_since_the_start_of_the_look_is_current() {
        let wanted = candidate("QUIET/USDT", &[]);
        let found = |snapshot: MarketSnapshot| price_since(100.0, &[snapshot], &wanted).is_some();
        assert!(found(price("Binance", "quiet/usdt", 100.0)));
        assert!(!found(price("binance", "QUIET/USDT", 99.9)));
        assert!(!found(price("bitget", "QUIET/USDT", 101.0)));
        assert!(!found(price("binance", "TOP/USDT", 101.0)));
    }

    #[test]
    fn the_second_question_lists_the_same_markets_and_the_named_one() {
        let asked = [
            price("binance", "TOP/USDT", 1.0),
            price("bitget", "BTC/USDT", 1.0),
        ];
        let pairs = |symbol: &str| {
            let asked_about = candidate(symbol, &asked).asked_about;
            asked_about
                .iter()
                .map(|(exchange, symbol)| format!("{exchange} {symbol}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(pairs("TOP/USDT"), ["binance TOP/USDT", "bitget BTC/USDT"]);
        assert_eq!(
            pairs("QUIET/USDT"),
            ["binance TOP/USDT", "bitget BTC/USDT", "binance QUIET/USDT"]
        );
    }

    #[tokio::test]
    async fn the_index_read_from_the_news_has_no_say() {
        let measured = RegimeTags {
            trend_pct: Some(2.0),
            ..RegimeTags::default()
        };
        let state = SharedTradingState::new(10, 10);
        state.0.lock().await.evidence.regime_tags = RegimeTags {
            fear_greed: Some(10.0),
            fear_greed_date: Some("2026-12-30".to_string()),
            ..measured.clone()
        };
        assert_eq!(own_regime_tags(&state).await, measured);
    }

    #[test]
    fn a_hold_is_no_candidate() {
        assert!(Candidate::from_evaluation(&TradeDecision::hold(""), &[], None, None).is_none());
    }

    #[test]
    fn every_end_has_its_own_name_and_count() {
        for (index, (end, name)) in End::ALL.into_iter().enumerate() {
            assert_eq!(end as usize, index);
            assert_eq!(end.name(), name);
        }
        let names: HashSet<_> = End::ALL.iter().map(|(_, name)| name).collect();
        assert_eq!(names.len(), End::ALL.len());
    }
}
