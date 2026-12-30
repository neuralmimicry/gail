//! Decisions from the advisory ledger, their point-in-time features and their
//! outcome labels.

use std::{
    collections::{BTreeMap, HashMap},
    sync::LazyLock,
};

use regex::Regex;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    inputs::LedgerAdvisory,
    prices::{LabelGap, PairSeries, PriceBook, Realised, realise, realised_hourly_volatility_pct},
};
use crate::trading::{
    datalake::{HistoryReplay, MarketSample, market_feature_key},
    slippage::{SlippageEstimate, SlippageModel},
};

static ROW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*rank=(\d+): ([^/\s]+)/(\S+?): price=([0-9.eE+-]+)").expect("row regex")
});
static FEAT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(24h_chg|m_short|m_mid|m_long|vol|dd|v_reg)=([^\s,\]]+)").expect("feature regex")
});
static HOLD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s+([A-Z0-9]+): [0-9.eE+-]+ \(\$([0-9.]+)\)").expect("holding regex")
});
static FNG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"Fear & Greed Index for (\d{4}-\d{2}-\d{2}): (\d+) of 100 \(([^)]*)\)")
        .expect("fear and greed regex")
});
// Prompts that carry credentials never enter a dataset.
static SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-[A-Za-z0-9_-]{20,}|\bghp_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abpr]-[A-Za-z0-9-]{10,}|(api[_-]?key|secret|password|bearer)\s*[:=]\s*[A-Za-z0-9/+_.-]{16,}",
    )
    .expect("secret regex")
});

/// A spot action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Buy,
    Hold,
    Sell,
}

impl Action {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "buy" | "strong_buy" => Some(Self::Buy),
            "sell" | "strong_sell" => Some(Self::Sell),
            "hold" => Some(Self::Hold),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Buy => "buy",
            Self::Hold => "hold",
            Self::Sell => "sell",
        }
    }
}

/// The advisor inputs the prompt itself shows for its rank-1 market.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PromptFeatures {
    pub chg_24h_pct: Option<f64>,
    pub m_short_pct: Option<f64>,
    pub m_mid_pct: Option<f64>,
    pub m_long_pct: Option<f64>,
    pub vol_pct: Option<f64>,
    pub dd_pct: Option<f64>,
    pub v_reg: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FngReading {
    pub date: String,
    pub value: u32,
    pub classification: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecordedAnswer {
    pub request_id: String,
    pub created_ts: f64,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub action: Option<Action>,
    pub schema_ok: bool,
    pub response: String,
}

/// One unique advisory prompt (several advisors may have answered it).
#[derive(Clone, Debug)]
pub struct Decision {
    pub id: String,
    pub decision_ts: f64,
    pub exchange: String,
    pub symbol: String,
    pub prompt_price: f64,
    pub system_prompt: String,
    pub user_prompt: String,
    pub system_sha256: String,
    pub prompt_sha256: String,
    pub prompt_variant: Option<String>,
    pub answers: Vec<RecordedAnswer>,
    pub prompt_features: PromptFeatures,
    pub fng: Option<FngReading>,
    /// USD value of the rank-1 base asset in the prompt's portfolio.
    pub holding_usd: f64,
}

/// Why ledger rows were left out.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ExtractStats {
    pub ledger_rows: usize,
    pub kept_answers: usize,
    pub unique_prompts: usize,
    pub duplicate_answers: usize,
    pub multi_market_prompts: usize,
    pub excluded: BTreeMap<String, usize>,
}

fn sha256_hex(value: &str) -> String {
    hex::encode(Sha256::digest(value.as_bytes()))
}

fn number(value: &str) -> Option<f64> {
    value
        .trim_end_matches(['%', 'x'])
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

/// The parsed answer: action and whether it matched the advisor schema.
fn parse_answer(text: &str) -> (Option<Action>, bool) {
    let mut body = text.trim();
    if body.starts_with("```") {
        body = body.trim_matches('`');
        body = body.find('{').map(|start| &body[start..]).unwrap_or(body);
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return (None, false);
    };
    let action = value
        .get("action")
        .and_then(Value::as_str)
        .and_then(Action::parse);
    let schema_ok = action.is_some()
        && value.get("confidence").and_then(Value::as_f64).is_some()
        && value.get("risk_score").and_then(Value::as_f64).is_some();
    (action, schema_ok)
}

fn prompt_features(user: &str) -> PromptFeatures {
    let line = user
        .lines()
        .find(|line| line.contains("rank=1:"))
        .unwrap_or_default();
    let mut features = PromptFeatures::default();
    for capture in FEAT_RE.captures_iter(line) {
        let value = number(&capture[2]);
        match &capture[1] {
            "24h_chg" => features.chg_24h_pct = value,
            "m_short" => features.m_short_pct = value,
            "m_mid" => features.m_mid_pct = value,
            "m_long" => features.m_long_pct = value,
            "vol" => features.vol_pct = value,
            "dd" => features.dd_pct = value,
            "v_reg" => features.v_reg = value,
            _ => {}
        }
    }
    features
}

fn holding_usd(user: &str, base: &str) -> f64 {
    let start = user.find("PORTFOLIO:").unwrap_or(0);
    let end = user.find("RESEARCH:").unwrap_or(user.len()).max(start);
    HOLD_RE
        .captures_iter(&user[start..end])
        .filter(|capture| &capture[1] == base)
        .filter_map(|capture| capture[2].parse::<f64>().ok())
        .sum()
}

/// Unique single-market advisory prompts, oldest first.
///
/// Kept: status ok, finish reason stop (when recorded), one user turn, and a
/// ledger prompt of the form `system + "\n" + user`. Prompts carrying a
/// credential pattern are dropped. Prompts listing several markets are
/// counted but not yet labelled (one label needs one market).
pub fn extract_decisions(ledger: &[LedgerAdvisory]) -> (Vec<Decision>, ExtractStats) {
    let mut stats = ExtractStats {
        ledger_rows: ledger.len(),
        ..ExtractStats::default()
    };
    let mut exclude = |reason: &str| {
        *stats.excluded.entry(reason.to_string()).or_default() += 1;
    };
    let mut by_prompt: HashMap<String, usize> = HashMap::new();
    let mut decisions: Vec<Decision> = Vec::new();
    let mut multi = 0;
    let mut kept = 0;
    let mut duplicates = 0;
    for row in ledger {
        if row.status != "ok" {
            exclude("status_not_ok");
            continue;
        }
        if row.finish_reason().is_some_and(|reason| reason != "stop") {
            exclude("finish_reason_not_stop");
            continue;
        }
        if !row.message_roles.is_empty() && row.message_roles != ["user"] {
            exclude("multi_turn");
            continue;
        }
        let system = row.system_prompt.clone().unwrap_or_default();
        let Some(user) = (!system.is_empty())
            .then(|| row.prompt_text.strip_prefix(&format!("{system}\n")))
            .flatten()
        else {
            exclude("prompt_shape");
            continue;
        };
        let response = row.response_text.clone().unwrap_or_default();
        if SECRET_RE.is_match(&system) || SECRET_RE.is_match(user) || SECRET_RE.is_match(&response)
        {
            exclude("credential_pattern");
            continue;
        }
        let markets = ROW_RE.captures_iter(user).collect::<Vec<_>>();
        if markets.len() != 1 {
            if markets.len() > 1 {
                multi += 1;
            }
            exclude(if markets.is_empty() {
                "no_market_row"
            } else {
                "multi_market_prompt"
            });
            continue;
        }
        kept += 1;
        let (action, schema_ok) = parse_answer(&response);
        let answer = RecordedAnswer {
            request_id: row.request_id.clone(),
            created_ts: row.created_ts,
            provider: row
                .metadata_str("advisor_provider")
                .or_else(|| row.provider_resolved.clone()),
            model: row.model_resolved.clone(),
            action,
            schema_ok,
            response,
        };
        let prompt_sha256 = sha256_hex(&format!("{system}\u{0}{user}"));
        if let Some(index) = by_prompt.get(&prompt_sha256) {
            duplicates += 1;
            decisions[*index].answers.push(answer);
            continue;
        }
        let market = &markets[0];
        let exchange = market[2].to_string();
        let symbol = market[3].to_string();
        let base = symbol.split('/').next().unwrap_or_default().to_string();
        let fng = FNG_RE.captures(user).and_then(|capture| {
            Some(FngReading {
                date: capture[1].to_string(),
                value: capture[2].parse().ok()?,
                classification: capture[3].to_string(),
            })
        });
        by_prompt.insert(prompt_sha256.clone(), decisions.len());
        decisions.push(Decision {
            id: prompt_sha256[..16].to_string(),
            decision_ts: row.created_ts,
            prompt_price: number(&market[4]).unwrap_or(0.0),
            system_sha256: sha256_hex(&system),
            prompt_sha256,
            prompt_variant: row.metadata_str("advisor_prompt_variant"),
            answers: vec![answer],
            prompt_features: prompt_features(user),
            holding_usd: holding_usd(user, &base),
            fng,
            exchange,
            symbol,
            system_prompt: system,
            user_prompt: user.to_string(),
        });
    }
    decisions.sort_by(|left, right| {
        left.decision_ts
            .total_cmp(&right.decision_ts)
            .then_with(|| left.id.cmp(&right.id))
    });
    stats.kept_answers = kept;
    stats.unique_prompts = decisions.len();
    stats.duplicate_answers = duplicates;
    stats.multi_market_prompts = multi;
    (decisions, stats)
}

/// Settings every row is built with.
#[derive(Clone, Debug, Serialize)]
pub struct RowSettings {
    pub horizon_seconds: f64,
    pub entry_tolerance_seconds: f64,
    pub exit_tolerance_seconds: f64,
    pub as_of: f64,
    pub fee_bps_per_side: f64,
    /// A spot sell needs a holding of at least this value (Gail's dust
    /// threshold for listing holdings in the prompt).
    pub sell_min_holding_usd: f64,
}

/// A decision with its features and label.
#[derive(Clone, Debug)]
pub struct BuiltRow {
    pub decision: Decision,
    pub features: Option<Vec<f64>>,
    /// Newest lake row time the features read (always ≤ decision time).
    pub feature_source_ts: Option<f64>,
    /// The last real observation of the pair at the decision (for counting
    /// independent observations).
    pub observation_ts: Option<f64>,
    pub realised: Result<Realised, LabelGap>,
    pub repeat_touched: bool,
    pub slippage: SlippageEstimate,
    pub cost_bps: f64,
    pub sell_executable: bool,
    pub realised_vol_pct: Option<f64>,
}

impl BuiltRow {
    pub fn pair_key(&self) -> String {
        market_feature_key(&self.decision.exchange, &self.decision.symbol)
    }

    pub fn is_binance(&self) -> bool {
        self.decision.exchange.eq_ignore_ascii_case("binance")
    }

    /// Net bps of each action after the round-trip cost; `None` for a sell
    /// that could not execute on the spot book.
    pub fn outcome_by_action(&self) -> Option<BTreeMap<Action, Option<f64>>> {
        let realised = self.realised.as_ref().ok()?;
        let mut out = BTreeMap::new();
        out.insert(Action::Buy, Some(realised.ret_bps - self.cost_bps));
        out.insert(Action::Hold, Some(0.0));
        out.insert(
            Action::Sell,
            self.sell_executable
                .then_some(-realised.ret_bps - self.cost_bps),
        );
        Some(out)
    }

    /// The realised-best executable action (ties go to hold).
    pub fn label(&self) -> Option<Action> {
        let outcomes = self.outcome_by_action()?;
        let buy = outcomes[&Action::Buy].unwrap_or(f64::NEG_INFINITY);
        let sell = outcomes[&Action::Sell].unwrap_or(f64::NEG_INFINITY);
        Some(if buy > 0.0 && buy >= sell {
            Action::Buy
        } else if sell > 0.0 {
            Action::Sell
        } else {
            Action::Hold
        })
    }

    /// Net bps of `action` (0 for hold and for an unexecutable sell).
    pub fn pnl(&self, action: Action) -> Option<f64> {
        let outcomes = self.outcome_by_action()?;
        Some(outcomes[&action].unwrap_or(0.0))
    }

    /// The recorded answers' majority action (the served model's call).
    pub fn incumbent_action(&self) -> Option<Action> {
        let mut votes: BTreeMap<Action, usize> = BTreeMap::new();
        for answer in &self.decision.answers {
            if let Some(action) = answer.action {
                *votes.entry(action).or_default() += 1;
            }
        }
        let best = votes.values().copied().max()?;
        let leaders = votes
            .iter()
            .filter(|(_, count)| **count == best)
            .map(|(action, _)| *action)
            .collect::<Vec<_>>();
        Some(if leaders.len() == 1 {
            leaders[0]
        } else {
            Action::Hold
        })
    }
}

/// Lake rows grouped by pair, prepared as the live loader holds them.
pub struct FeatureSource {
    replay: HistoryReplay,
    by_pair: BTreeMap<String, Vec<MarketSample>>,
}

impl FeatureSource {
    pub fn new(replay: HistoryReplay, prepared: Vec<MarketSample>) -> Self {
        let mut by_pair: BTreeMap<String, Vec<MarketSample>> = BTreeMap::new();
        for sample in prepared {
            by_pair
                .entry(market_feature_key(&sample.exchange, &sample.symbol))
                .or_default()
                .push(sample);
        }
        for rows in by_pair.values_mut() {
            rows.sort_by(|left, right| left.captured_ts.total_cmp(&right.captured_ts));
        }
        Self { replay, by_pair }
    }

    /// The `quant_net_edge` vector Gail would have computed at `ts`, from lake
    /// rows captured at or before `ts` only, and the newest row time used.
    pub fn features_at(&self, exchange: &str, symbol: &str, ts: f64) -> Option<(Vec<f64>, f64)> {
        let rows = self.by_pair.get(&market_feature_key(exchange, symbol))?;
        let end = rows.partition_point(|row| row.captured_ts <= ts);
        let latest = rows[..end].last()?;
        let historical = self.replay.features_at(&rows[..end], ts);
        let snapshot = HistoryReplay::snapshot(latest);
        let (features, _) =
            crate::trading::quant_net_edge_features_at(&snapshot, historical.as_ref(), ts);
        Some((features, latest.captured_ts))
    }
}

/// Build every decision's row.
pub fn build_rows(
    decisions: Vec<Decision>,
    features: &FeatureSource,
    prices: &PriceBook,
    slippage: &SlippageModel,
    settings: &RowSettings,
) -> Vec<BuiltRow> {
    let empty = PairSeries::default();
    decisions
        .into_iter()
        .map(|decision| {
            let series = prices.pair(&decision.exchange, &decision.symbol);
            let (realised, repeat_touched) = match series {
                Some(series) => realise(
                    series,
                    decision.decision_ts,
                    settings.horizon_seconds,
                    settings.entry_tolerance_seconds,
                    settings.exit_tolerance_seconds,
                    settings.as_of,
                ),
                None => (Err(LabelGap::NoSeries), false),
            };
            let observation_ts = prices
                .observed_at(&decision.exchange, &decision.symbol, decision.decision_ts)
                .map(|(_, ts)| ts);
            let realised_vol_pct = realised.as_ref().ok().and_then(|realised| {
                realised_hourly_volatility_pct(
                    series.unwrap_or(&empty),
                    realised.entry_ts,
                    realised.exit_ts,
                )
            });
            let feature =
                features.features_at(&decision.exchange, &decision.symbol, decision.decision_ts);
            let slippage = slippage.estimate(&decision.exchange, &decision.symbol);
            let cost_bps = 2.0 * (settings.fee_bps_per_side + slippage.bps_per_side);
            let sell_executable = decision.holding_usd >= settings.sell_min_holding_usd;
            BuiltRow {
                features: feature.as_ref().map(|(values, _)| values.clone()),
                feature_source_ts: feature.map(|(_, ts)| ts),
                observation_ts,
                realised,
                repeat_touched,
                slippage,
                cost_bps,
                sell_executable,
                realised_vol_pct,
                decision,
            }
        })
        .collect()
}

/// The assistant answer a trainer learns: the live advisor schema with the
/// realised-best action. The rationale cites only facts the prompt shows.
/// `confidence` and `risk_score` are the training split's own frequencies
/// (of that label, and of a loss beyond cost), not chosen numbers.
pub fn target_answer(row: &BuiltRow, label: Action, confidence: f64, risk_score: f64) -> Value {
    let features = &row.decision.prompt_features;
    let base = row.decision.symbol.split('/').next().unwrap_or_default();
    let mut facts = Vec::new();
    for (name, value, unit) in [
        ("24h change", features.chg_24h_pct, "%"),
        ("short momentum", features.m_short_pct, "%"),
        ("mid momentum", features.m_mid_pct, "%"),
        ("volatility", features.vol_pct, "%"),
        ("volume ratio", features.v_reg, "x"),
    ] {
        if let Some(value) = value {
            facts.push(format!("{name} {value:.2}{unit}"));
        }
    }
    let facts = if facts.is_empty() {
        "limited indicators".to_string()
    } else {
        facts.join(", ")
    };
    let hours = row_horizon_hours(row);
    let cost = format!("{:.2}%", row.cost_bps / 100.0);
    let target_symbol = format!("{}/{}", row.decision.exchange, row.decision.symbol);
    let (reasoning, flags, symbol) = match label {
        Action::Buy => (
            format!(
                "{base}: {facts}. The expected {hours}-hour rise clears the {cost} round-trip cost."
            ),
            vec!["short_horizon_volatility"],
            Some(target_symbol),
        ),
        Action::Sell => (
            format!(
                "{base}: {facts}. The expected {hours}-hour fall exceeds the {cost} round-trip cost, so reduce the holding."
            ),
            vec!["short_horizon_volatility"],
            Some(target_symbol),
        ),
        Action::Hold => (
            format!(
                "{base}: {facts}. The expected {hours}-hour move does not clear the {cost} round-trip cost."
            ),
            vec!["edge_below_round_trip_cost"],
            None,
        ),
    };
    json!({
        "action": label.as_str(),
        "confidence": round4(confidence),
        "reasoning": reasoning,
        "suggested_amount_usd": Value::Null,
        "risk_score": round4(risk_score),
        "risk_flags": flags,
        "target_symbol": symbol,
    })
}

fn row_horizon_hours(row: &BuiltRow) -> String {
    match row.realised.as_ref() {
        Ok(realised) => {
            let hours = ((realised.exit_ts - realised.entry_ts) / 3_600.0)
                .round()
                .max(1.0);
            format!("{hours:.0}")
        }
        Err(_) => "1".into(),
    }
}

fn round4(value: f64) -> f64 {
    (value * 1e4).round() / 1e4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger_row(id: &str, ts: f64, user: &str, response: &str) -> LedgerAdvisory {
        let system = "SYSTEM PROMPT";
        LedgerAdvisory {
            request_id: id.into(),
            created_ts: ts,
            request_category: Some("trading_advisory".into()),
            model_resolved: Some("qwen4".into()),
            status: "ok".into(),
            system_prompt: Some(system.into()),
            prompt_text: format!("{system}\n{user}"),
            response_text: Some(response.into()),
            message_roles: vec!["user".into()],
            finish_reason: Some("stop".into()),
            ..LedgerAdvisory::default()
        }
    }

    const USER: &str = "MARKET DATA:\n  rank=1: bitget/ANKR/USDT: price=0.0123, 24h_chg=-1.50%, quote_vol24h=1000.00, hist[m_short=0.20% m_mid=-1.00% m_long=-20.00% vol=1.10% dd=-30.00% v_reg=0.90x]\n\nPORTFOLIO:\nTotal portfolio value: $100.00\n  ANKR: 100.000000 ($2.50)\n\nRESEARCH:\nCrypto Fear & Greed Index for 2026-12-30: 10 of 100 (Extreme Fear).\n";

    #[test]
    fn duplicate_prompts_become_one_decision_with_every_answer() {
        let rows = vec![
            ledger_row(
                "a",
                10.0,
                USER,
                r#"{"action":"hold","confidence":0.3,"risk_score":0.7}"#,
            ),
            ledger_row(
                "b",
                11.0,
                USER,
                r#"{"action":"buy","confidence":0.6,"risk_score":0.5}"#,
            ),
            ledger_row(
                "c",
                12.0,
                "MARKET DATA:\n  rank=1: binance/A/USDT: price=1\n  rank=2: binance/B/USDT: price=2\n",
                "{}",
            ),
        ];
        let (decisions, stats) = extract_decisions(&rows);
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].answers.len(), 2);
        assert_eq!(stats.multi_market_prompts, 1);
        let decision = &decisions[0];
        assert_eq!(decision.exchange, "bitget");
        assert_eq!(decision.symbol, "ANKR/USDT");
        assert_eq!(decision.prompt_features.vol_pct, Some(1.1));
        assert_eq!(decision.prompt_features.v_reg, Some(0.9));
        assert!((decision.holding_usd - 2.5).abs() < 1e-9);
        assert_eq!(decision.fng.as_ref().unwrap().value, 10);
        assert_eq!(decision.decision_ts, 10.0);
    }

    #[test]
    fn credential_patterns_are_dropped() {
        let leaked = format!("{USER}\napi_key = abcdefghijklmnopqrstuvwxyz012345");
        let (decisions, stats) = extract_decisions(&[ledger_row("a", 1.0, &leaked, "{}")]);
        assert!(decisions.is_empty());
        assert_eq!(stats.excluded["credential_pattern"], 1);
    }
}
