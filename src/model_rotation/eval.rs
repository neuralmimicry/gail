//! Gail's fixed eval set: a small, deterministic intelligence check every
//! canary runs, and the executor also runs on the incumbent.
//!
//! The tasks cover what Gail asks its local models for: strict JSON, short
//! reasoning, reading code, and the trading-advisory format. Each answer is
//! checked by a pure function, so a score is reproducible and two models are
//! compared on exactly the same work. The score (weighted share of passed
//! tasks, 0..1) is the intelligence signal for ranking candidates and the
//! basis of the quality-regression check; it is never a speed measure.
//!
//! Change [`EVAL_SET_ID`] whenever a task changes: scores from different
//! sets are not compared.

use std::time::{Duration, Instant};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Identifies this task list; scores are compared only within one set.
pub const EVAL_SET_ID: &str = "gail-eval-v1";

pub struct EvalTask {
    pub id: &'static str,
    pub category: &'static str,
    pub weight: f64,
    pub system: Option<&'static str>,
    pub prompt: &'static str,
    pub check: fn(&str) -> bool,
}

const ADVISORY_SYSTEM: &str = "You are a cryptocurrency trading advisor. Reply with valid JSON only, no other text, in exactly this schema: {\"action\": \"buy\" | \"sell\" | \"hold\" | \"strong_buy\" | \"strong_sell\", \"confidence\": <float 0.0 to 1.0>, \"reasoning\": \"<one or two sentences>\", \"suggested_amount_usd\": <float or null>, \"risk_score\": <float 0.0 to 1.0>, \"risk_flags\": [\"<short labels>\"], \"target_symbol\": \"<exact symbol from MARKET DATA, or null only for hold>\"}. For any buy or sell, target_symbol is required.";

/// The tasks, in the order they run.
pub const TASKS: &[EvalTask] = &[
    EvalTask {
        id: "json_object",
        category: "json",
        weight: 1.0,
        system: None,
        prompt: "Reply with only this JSON object and nothing else: {\"ok\": true, \"n\": 7}",
        check: check_json_object,
    },
    EvalTask {
        id: "arithmetic_duration",
        category: "reasoning",
        weight: 1.0,
        system: None,
        prompt: "A train departs at 14:05 and arrives at 17:50 the same day. How many minutes does the journey take? Reply with only the number.",
        check: check_225,
    },
    EvalTask {
        id: "unit_price",
        category: "reasoning",
        weight: 1.0,
        system: None,
        prompt: "A shop sells pens at 3 for 2 pounds. How many pounds do 12 pens cost? Reply with only the number.",
        check: check_8,
    },
    EvalTask {
        id: "ordering",
        category: "reasoning",
        weight: 1.0,
        system: None,
        prompt: "Alice is older than Bob. Bob is older than Carol. Who is the youngest? Reply with only the name.",
        check: check_carol,
    },
    EvalTask {
        id: "code_trace",
        category: "code",
        weight: 1.0,
        system: None,
        prompt: "What does this Python program print?\n\nx = [3, 1, 2]\nx.sort()\nprint(x[0] * 10 + x[-1])\n\nReply with only the printed value.",
        check: check_13,
    },
    EvalTask {
        id: "code_json_array",
        category: "code",
        weight: 1.0,
        system: None,
        prompt: "Return only a JSON array of the distinct values in [5, 3, 5, 1, 3], sorted ascending.",
        check: check_sorted_unique,
    },
    EvalTask {
        id: "trading_advisory",
        category: "trading",
        weight: 2.0,
        system: Some(ADVISORY_SYSTEM),
        prompt: "MARKET DATA:\nBTC/USDT price 61250.0, 1h change -4.2%, volume 2.1x the 24h average, RSI(14) 27\nPORTFOLIO: 40 USDT free, no open positions\nGive your recommendation as the JSON object only.",
        check: check_advisory,
    },
];

/// Text after any `<think>...</think>` block.
pub fn strip_reasoning(text: &str) -> &str {
    match text.rfind("</think>") {
        Some(index) => &text[index + "</think>".len()..],
        None => text,
    }
}

/// The first JSON object or array in `text` (code fences tolerated).
pub fn first_json(text: &str) -> Option<Value> {
    let text = strip_reasoning(text);
    for (index, ch) in text.char_indices() {
        if ch != '{' && ch != '[' {
            continue;
        }
        let mut stream = serde_json::Deserializer::from_str(&text[index..]).into_iter::<Value>();
        if let Some(Ok(value)) = stream.next()
            && (value.is_object() || value.is_array())
        {
            return Some(value);
        }
    }
    None
}

/// The last integer in `text` (after any reasoning block).
pub fn last_integer(text: &str) -> Option<i64> {
    let text = strip_reasoning(text);
    let mut last = None;
    let mut current = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_digit() || (ch == '-' && current.is_empty()) {
            current.push(ch);
        } else {
            if let Ok(value) = current.parse::<i64>() {
                last = Some(value);
            }
            current.clear();
        }
    }
    last
}

fn check_json_object(text: &str) -> bool {
    first_json(text).is_some_and(|value| {
        value.get("ok") == Some(&Value::Bool(true))
            && value.get("n").and_then(Value::as_i64) == Some(7)
    })
}

fn check_225(text: &str) -> bool {
    last_integer(text) == Some(225)
}

fn check_8(text: &str) -> bool {
    last_integer(text) == Some(8)
}

fn check_13(text: &str) -> bool {
    last_integer(text) == Some(13)
}

fn check_carol(text: &str) -> bool {
    let words: Vec<String> = strip_reasoning(text)
        .split(|ch: char| !ch.is_alphabetic())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    words.last().is_some_and(|word| word == "carol")
        && !words.iter().any(|word| word == "alice" || word == "bob")
}

fn check_sorted_unique(text: &str) -> bool {
    first_json(text).is_some_and(|value| value == json!([1, 3, 5]))
}

fn unit_interval(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_f64)
        .is_some_and(|value| (0.0..=1.0).contains(&value))
}

/// The advisory schema, strictly: what Gail's trading bridge can use
/// without its lenient repairs.
fn check_advisory(text: &str) -> bool {
    let Some(value) = first_json(text) else {
        return false;
    };
    let Some(object) = value.as_object() else {
        return false;
    };
    let action = object
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !["buy", "sell", "hold", "strong_buy", "strong_sell"].contains(&action) {
        return false;
    }
    let reasoning_ok = object
        .get("reasoning")
        .and_then(Value::as_str)
        .is_some_and(|reasoning| !reasoning.trim().is_empty());
    let flags_ok = object.get("risk_flags").is_some_and(Value::is_array);
    let amount_ok = object
        .get("suggested_amount_usd")
        .is_none_or(|amount| amount.is_null() || amount.is_number());
    let target = object.get("target_symbol");
    let target_ok = if action == "hold" {
        target.is_none_or(|target| target.is_null() || target.is_string())
    } else {
        target.and_then(Value::as_str) == Some("BTC/USDT")
    };
    unit_interval(object.get("confidence"))
        && unit_interval(object.get("risk_score"))
        && reasoning_ok
        && flags_ok
        && amount_ok
        && target_ok
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TaskResult {
    pub id: String,
    pub category: String,
    pub weight: f64,
    pub passed: bool,
    pub seconds: f64,
    pub generation_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub detail: String,
}

/// One run of the eval set against one endpoint.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EvalSummary {
    pub eval_set: String,
    /// The model alias that answered.
    pub alias: String,
    /// Weighted share of passed tasks, 0..1.
    pub score: f64,
    pub passed: u32,
    pub total: u32,
    /// Tasks whose request failed (no answer at all).
    pub errors: u32,
    pub generation_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub measured_at_unix: u64,
    pub tasks: Vec<TaskResult>,
}

impl EvalSummary {
    /// Whether the JSON task passed (the old smoke test).
    pub fn json_ok(&self) -> bool {
        self.tasks
            .iter()
            .any(|task| task.id == "json_object" && task.passed)
    }

    /// Usable as intelligence data: this eval set, every task answered.
    pub fn comparable(&self) -> bool {
        self.eval_set == EVAL_SET_ID && self.total > 0 && self.errors == 0
    }
}

/// Weighted share of passed tasks.
pub fn score(results: &[TaskResult]) -> f64 {
    let total: f64 = results.iter().map(|task| task.weight).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let passed: f64 = results
        .iter()
        .filter(|task| task.passed)
        .map(|task| task.weight)
        .sum();
    (passed / total * 1000.0).round() / 1000.0
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let values: Vec<f64> = values
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect();
    (!values.is_empty())
        .then(|| (values.iter().sum::<f64>() / values.len() as f64 * 10.0).round() / 10.0)
}

/// Ask one task; `(content, generation tok/s, prompt tok/s)` or an error.
pub async fn ask(
    client: &Client,
    base: &str,
    alias: &str,
    system: Option<&str>,
    prompt: &str,
    max_tokens: u32,
) -> std::result::Result<(String, Option<f64>, Option<f64>, f64), String> {
    let started = Instant::now();
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": prompt}));
    let body = json!({
        "model": alias,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .timeout(Duration::from_secs(900))
        .json(&body)
        .send()
        .await
        .map_err(|error| format!("request failed: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("returned {}", response.status()));
    }
    let payload: Value = response
        .json()
        .await
        .map_err(|error| format!("body: {error}"))?;
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    let generation_tps = payload
        .pointer("/timings/predicted_per_second")
        .and_then(Value::as_f64)
        .or_else(|| {
            payload
                .pointer("/usage/completion_tokens")
                .and_then(Value::as_f64)
                .map(|tokens| tokens / elapsed)
        })
        .map(|value| (value * 10.0).round() / 10.0);
    let prompt_tps = payload
        .pointer("/timings/prompt_per_second")
        .and_then(Value::as_f64)
        .map(|value| (value * 10.0).round() / 10.0);
    let content = payload
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok((content, generation_tps, prompt_tps, elapsed))
}

/// Run every task against `base` (an OpenAI-compatible llama-server).
pub async fn run(client: &Client, base: &str, alias: &str, max_tokens: u32) -> EvalSummary {
    let mut tasks = Vec::with_capacity(TASKS.len());
    let mut errors = 0;
    for task in TASKS {
        let result = match ask(client, base, alias, task.system, task.prompt, max_tokens).await {
            Ok((content, generation_tps, prompt_tps, seconds)) => {
                let passed = (task.check)(&content);
                let mut shown: String =
                    strip_reasoning(&content).trim().chars().take(120).collect();
                if shown.is_empty() {
                    shown = "(empty)".to_string();
                }
                TaskResult {
                    id: task.id.to_string(),
                    category: task.category.to_string(),
                    weight: task.weight,
                    passed,
                    seconds: (seconds * 10.0).round() / 10.0,
                    generation_tps,
                    prompt_tps,
                    detail: shown,
                }
            }
            Err(error) => {
                errors += 1;
                TaskResult {
                    id: task.id.to_string(),
                    category: task.category.to_string(),
                    weight: task.weight,
                    passed: false,
                    detail: error,
                    ..TaskResult::default()
                }
            }
        };
        tasks.push(result);
    }
    let passed = tasks.iter().filter(|task| task.passed).count() as u32;
    EvalSummary {
        eval_set: EVAL_SET_ID.to_string(),
        alias: alias.to_string(),
        score: score(&tasks),
        passed,
        total: tasks.len() as u32,
        errors,
        generation_tps: mean(tasks.iter().filter_map(|task| task.generation_tps)),
        prompt_tps: mean(tasks.iter().filter_map(|task| task.prompt_tps)),
        measured_at_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        tasks,
    }
}

/// A correct answer for each task, for tests and mocks.
#[cfg(test)]
pub(crate) fn reference_answer(task_id: &str) -> &'static str {
    match task_id {
        "json_object" => "{\"ok\": true, \"n\": 7}",
        "arithmetic_duration" => "225",
        "unit_price" => "8",
        "ordering" => "Carol",
        "code_trace" => "13",
        "code_json_array" => "[1, 3, 5]",
        "trading_advisory" => {
            "{\"action\": \"hold\", \"confidence\": 0.4, \"reasoning\": \"Oversold but falling on high volume.\", \"suggested_amount_usd\": null, \"risk_score\": 0.6, \"risk_flags\": [\"high_volatility\"], \"target_symbol\": null}"
        }
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_answers_pass_and_wrong_ones_fail() {
        for task in TASKS {
            assert!(
                (task.check)(reference_answer(task.id)),
                "{} rejects its reference answer",
                task.id
            );
            assert!(!(task.check)("I cannot help with that."), "{}", task.id);
        }
        // Reasoning blocks and fences are tolerated; the final answer counts.
        assert!(check_225("<think>17:50 - 14:05 = 3h45m = 225</think>\n225"));
        assert!(check_sorted_unique("```json\n[1,3,5]\n```"));
        assert!(!check_sorted_unique("[1, 3, 5, 5]"));
        assert!(!check_carol("Carol, then Bob, then Alice"));
        // A buy must name the market's symbol.
        assert!(!check_advisory(
            "{\"action\":\"buy\",\"confidence\":0.7,\"reasoning\":\"x\",\"risk_score\":0.3,\"risk_flags\":[],\"target_symbol\":null}"
        ));
        assert!(check_advisory(
            "{\"action\":\"strong_buy\",\"confidence\":0.8,\"reasoning\":\"x\",\"risk_score\":0.3,\"risk_flags\":[],\"target_symbol\":\"BTC/USDT\"}"
        ));
        assert!(!check_advisory(
            "{\"action\":\"hold\",\"confidence\":\"high\",\"reasoning\":\"x\",\"risk_score\":0.3,\"risk_flags\":[]}"
        ));
    }

    #[test]
    fn scores_are_weighted() {
        let task = |weight: f64, passed: bool| TaskResult {
            weight,
            passed,
            ..TaskResult::default()
        };
        assert_eq!(
            score(&[task(1.0, true), task(1.0, false), task(2.0, true)]),
            0.75
        );
        assert_eq!(score(&[]), 0.0);
        let total: f64 = TASKS.iter().map(|task| task.weight).sum();
        assert_eq!(total, 8.0);
        assert_eq!(last_integer("It takes -3 then 225 minutes."), Some(225));
    }
}
