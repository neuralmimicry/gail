//! Teacher stage of the trainer worker (`trainer.teacher`).
//!
//! Before a snapshot's dataset is written, a larger teacher model answers
//! some of the snapshot's ledger prompts. An accepted answer replaces the
//! recorded response as the training target (`relabel`) or is added next to
//! it (`augment`). The recorded response is kept whenever the teacher answer
//! is empty, truncated, refused, below `quality_floor`, worse than the
//! recorded response, or came from a model other than the configured
//! teacher, and whenever the call fails, times out or runs out of budget.
//! The snapshot always proceeds.
//!
//! Teacher calls go to the serve role's teacher gateway
//! (`crate::teacher_gateway`), which resolves the model through Gail's
//! routing and refuses or preempts teacher work while live traffic runs. This
//! stage adds its own throttle on top: `concurrency` calls at most, a pause
//! between calls, exponential back-off on every busy answer, and a stage
//! budget.
//!
//! Every dataset line records its source (`original` or `teacher`, with the
//! teacher's provenance), and the snapshot lineage counts teacher examples.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    future::Future,
    time::Duration,
};

use reqwest::{Client, StatusCode, header::RETRY_AFTER};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::{sync::Mutex, time::Instant};
use zeroize::Zeroizing;

use crate::{
    config::{TeacherMode, TrainerTeacherConfig},
    llm_ledger::LedgerInteraction,
    provider_admission::response_quality,
    teacher_gateway::{
        ROUTE, TEACHER_WORKFLOW, TeacherBusyResponse, TeacherCompletionRequest,
        TeacherCompletionResponse,
    },
};

/// Mid-generation preemptions an example may suffer before it keeps its
/// recorded response. Each one wasted partial teacher work.
const MAX_PREEMPTIONS_PER_EXAMPLE: u32 = 2;
/// Grace on top of `request_timeout_seconds` for the client-side deadline.
const CLIENT_TIMEOUT_GRACE: Duration = Duration::from_secs(15);

/// Teacher provenance recorded on every teacher-sourced dataset line.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TeacherProvenance {
    /// Configured teacher model string (for example `qwen-latest`).
    pub teacher_model: String,
    /// Model Gail routed the call to.
    pub resolved_model: String,
    /// Model id the serving endpoint reported, when it reported one.
    pub served_model: Option<String>,
    /// Serving-runtime build the endpoint reported (llama.cpp
    /// `system_fingerprint`), when it reported one.
    pub system_fingerprint: Option<String>,
    pub provider: String,
    pub request_id: String,
    pub mode: &'static str,
    pub quality: f64,
    pub original_quality: f64,
    pub finish_reason: Option<String>,
    pub completion_tokens: Option<u32>,
    pub latency_ms: u64,
}

/// Where the assistant target of a training example came from.
#[derive(Clone, Debug, PartialEq)]
pub enum ExampleSource {
    Original,
    Teacher(Box<TeacherProvenance>),
}

impl ExampleSource {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Teacher(_) => "teacher",
        }
    }
}

/// One line of a training dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetExample {
    /// Index of the ledger row in the snapshot's entries.
    pub entry_index: usize,
    pub assistant: String,
    pub source: ExampleSource,
}

/// Why an example kept its recorded response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeptOriginal {
    /// Prompt or response content is redacted in the ledger.
    Redacted,
    /// System prompt plus prompt exceed `max_prompt_chars`.
    PromptTooLong,
    /// The gateway returned something other than a model answer.
    NotModelAnswer,
    /// The answering model does not match `require_resolved_model`.
    ModelMismatch,
    Empty,
    Truncated,
    /// Refusal, placeholder, reasoning-only or invalid JSON.
    Unusable,
    BelowFloor,
    WorseThanOriginal,
    Timeout,
    Error,
    /// Preempted by live traffic too often.
    Preempted,
    /// The stage budget ran out before the example was sent or finished.
    BudgetExhausted,
    /// The stage stopped early (gateway unavailable or repeated errors).
    StageStopped,
}

impl KeptOriginal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Redacted => "redacted",
            Self::PromptTooLong => "prompt_too_long",
            Self::NotModelAnswer => "not_model_answer",
            Self::ModelMismatch => "model_mismatch",
            Self::Empty => "empty",
            Self::Truncated => "truncated",
            Self::Unusable => "unusable",
            Self::BelowFloor => "below_floor",
            Self::WorseThanOriginal => "worse_than_original",
            Self::Timeout => "timeout",
            Self::Error => "error",
            Self::Preempted => "preempted",
            Self::BudgetExhausted => "budget_exhausted",
            Self::StageStopped => "stage_stopped",
        }
    }
}

/// Outcome of judging one teacher answer against the recorded response.
#[derive(Clone, Debug, PartialEq)]
pub enum TeacherDecision {
    Accept { quality: f64, original_quality: f64 },
    KeepOriginal(KeptOriginal),
}

/// A failed teacher call.
#[derive(Clone, Debug, PartialEq)]
pub enum TeacherCallError {
    /// Gail is busy (429/503): live traffic, preemption, no free teacher
    /// slot, or a busy upstream. Back off and retry.
    Busy {
        reason: String,
        retry_after: Option<Duration>,
    },
    Timeout,
    /// The gateway cannot serve the stage at all (not deployed, disabled,
    /// or the token lacks the `teacher` scope). Stops the stage.
    Unavailable(String),
    Failed(String),
}

/// Anything that can answer a teacher request. Production uses
/// [`GatewayTeacher`]; tests use mocks.
pub trait TeacherBackend: Sync {
    fn complete(
        &self,
        request: TeacherCompletionRequest,
    ) -> impl Future<Output = Result<TeacherCompletionResponse, TeacherCallError>> + Send;
}

/// Summary of one teacher stage, written into the snapshot lineage.
#[derive(Clone, Debug, Default, Serialize)]
pub struct TeacherStageReport {
    pub enabled: bool,
    pub model: String,
    pub mode: String,
    /// Rows that could be sent (content present, prompt within bounds).
    pub eligible: usize,
    /// Eligible rows beyond `max_examples_per_snapshot`.
    pub not_selected: usize,
    /// Distinct rows sent at least once.
    pub sent: usize,
    /// Gateway calls, busy retries included.
    pub calls: usize,
    pub busy_responses: usize,
    pub preemptions: usize,
    /// Accepted teacher answers, which is also the number of teacher lines
    /// in the dataset.
    pub teacher_examples: usize,
    pub replaced: usize,
    pub augmented: usize,
    pub kept_original: BTreeMap<String, usize>,
    pub resolved_models: BTreeSet<String>,
    pub served_models: BTreeSet<String>,
    pub system_fingerprints: BTreeSet<String>,
    pub stopped: Option<String>,
    pub budget_exhausted: bool,
    pub elapsed_ms: u64,
}

impl TeacherStageReport {
    /// Empty report for `config` (also the report of a disabled stage).
    pub fn new(config: &TrainerTeacherConfig) -> Self {
        Self {
            enabled: config.enabled,
            model: config.model.clone(),
            mode: config.mode.as_str().to_string(),
            ..Self::default()
        }
    }

    /// Report for a stage that is configured but could not start (for
    /// example a missing token). Every row keeps its recorded response.
    pub fn not_started(config: &TrainerTeacherConfig, reason: impl Into<String>) -> Self {
        Self {
            stopped: Some(reason.into()),
            ..Self::new(config)
        }
    }

    fn keep(&mut self, reason: KeptOriginal) {
        *self
            .kept_original
            .entry(reason.as_str().to_string())
            .or_default() += 1;
    }
}

/// The dataset rows for `entries` with their recorded responses, exactly as
/// the trainer wrote them before the teacher stage existed: rows without a
/// response are skipped. Rows of the teacher workflow are skipped too, so a
/// teacher answer can never be trained on as an original.
pub fn original_examples(entries: &[LedgerInteraction]) -> Vec<DatasetExample> {
    entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| !entry.workflow.eq_ignore_ascii_case(TEACHER_WORKFLOW))
        .filter_map(|(index, entry)| {
            let response = entry.response_text.as_deref()?;
            (!response.trim().is_empty()).then(|| DatasetExample {
                entry_index: index,
                assistant: response.to_string(),
                source: ExampleSource::Original,
            })
        })
        .collect()
}

/// The user turn of a ledger exchange, without its system prompt.
///
/// The ledger's `prompt_text` is the flattened request: the trimmed system
/// prompt, a newline, then the message texts (`flatten_prompt_text`). Paired
/// with `system_prompt` as it stands, every training row and teacher request
/// carried the system prompt twice. A prompt that does not start with the
/// system prompt followed by a newline is returned unchanged.
fn user_prompt_text(entry: &LedgerInteraction) -> &str {
    let prompt = entry.prompt_text.as_str();
    let Some(system) = entry
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|system| !system.is_empty())
    else {
        return prompt;
    };
    match prompt.strip_prefix(system) {
        Some("") => "",
        Some(rest) => rest.strip_prefix('\n').unwrap_or(prompt),
        None => prompt,
    }
}

/// One dataset line. `messages` is what the trainers read; `metadata`
/// carries the ledger context and the example's provenance.
pub fn dataset_line(entry: &LedgerInteraction, example: &DatasetExample) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = entry.system_prompt.as_deref()
        && !system.trim().is_empty()
    {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": user_prompt_text(entry)}));
    messages.push(json!({"role": "assistant", "content": example.assistant}));
    let mut metadata = json!({
        "request_id": entry.request_id,
        "workflow": entry.workflow,
        "role": entry.role,
        "provider": entry.provider_resolved.clone().or(entry.provider_requested.clone()),
        "model": entry.model_resolved.clone().or(entry.model_requested.clone()),
        "request_category": entry.request_category,
        "status": entry.status,
        "latency_ms": entry.latency_ms,
        "ledger_id": entry.id,
        "source": example.source.label(),
    });
    if let ExampleSource::Teacher(provenance) = &example.source {
        metadata["teacher"] = serde_json::to_value(provenance.as_ref()).unwrap_or(Value::Null);
    }
    json!({"messages": messages, "metadata": metadata})
}

/// Snapshot lineage: how many lines came from where.
pub fn snapshot_lineage(
    snapshot_id: &str,
    examples: &[DatasetExample],
    report: &TeacherStageReport,
) -> Value {
    let teacher_examples = examples
        .iter()
        .filter(|example| matches!(example.source, ExampleSource::Teacher(_)))
        .count();
    json!({
        "version": 1,
        "snapshot_id": snapshot_id,
        "examples": examples.len(),
        "original_examples": examples.len() - teacher_examples,
        "teacher_examples": teacher_examples,
        "distilled": teacher_examples > 0,
        "teacher": report,
    })
}

fn is_redacted(text: &str) -> bool {
    text.trim_start().starts_with("<redacted chars=")
}

/// Whether the recorded exchange is a JSON exchange: the category says so,
/// or the recorded response is a non-empty JSON object or array. A teacher
/// answer must then be valid JSON too.
fn expects_json(entry: &LedgerInteraction, original: &str) -> bool {
    entry
        .request_category
        .as_deref()
        .is_some_and(|category| category.to_ascii_lowercase().contains("json"))
        || matches!(
            serde_json::from_str::<Value>(original.trim()),
            Ok(Value::Object(ref map)) if !map.is_empty()
        )
        || matches!(
            serde_json::from_str::<Value>(original.trim()),
            Ok(Value::Array(ref items)) if !items.is_empty()
        )
}

fn is_truncated(answer: &TeacherCompletionResponse, requested_max_tokens: u32) -> bool {
    if let Some(reason) = answer.finish_reason.as_deref() {
        let reason = reason.trim().to_ascii_lowercase();
        if matches!(
            reason.as_str(),
            "length" | "max_tokens" | "max_output_tokens" | "model_length"
        ) {
            return true;
        }
    } else if answer
        .completion_tokens
        .is_some_and(|tokens| tokens >= requested_max_tokens)
    {
        return true;
    }
    // An unterminated code fence is a cut-off answer whatever the endpoint
    // reported.
    answer.text.matches("```").count() % 2 == 1
}

fn resolved_model_matches(required: &[String], answer: &TeacherCompletionResponse) -> bool {
    if required.is_empty() {
        return true;
    }
    let compact = |value: &str| {
        value
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect::<String>()
            .to_ascii_lowercase()
    };
    let names = std::iter::once(answer.model.as_str())
        .chain(answer.served_model.as_deref())
        .flat_map(|name| [name.to_ascii_lowercase(), compact(name)])
        .collect::<Vec<_>>();
    required.iter().any(|needle| {
        let needle_compact = compact(needle);
        names.iter().any(|name| {
            name.contains(needle.as_str())
                || (!needle_compact.is_empty() && name.contains(needle_compact.as_str()))
        })
    })
}

/// Judge one teacher answer. The teacher wins only when its answer is a
/// complete model answer from the configured teacher, scores at least
/// `quality_floor`, and scores no lower than the recorded response.
pub fn judge_teacher_answer(
    config: &TrainerTeacherConfig,
    original: &str,
    expected_json: bool,
    answer: &TeacherCompletionResponse,
    requested_max_tokens: u32,
) -> TeacherDecision {
    use TeacherDecision::KeepOriginal;
    if !answer.teacher || answer.final_source != "llm" {
        return KeepOriginal(KeptOriginal::NotModelAnswer);
    }
    if !resolved_model_matches(&config.require_resolved_model, answer) {
        return KeepOriginal(KeptOriginal::ModelMismatch);
    }
    let text = answer.text.trim();
    if text.is_empty() {
        return KeepOriginal(KeptOriginal::Empty);
    }
    if is_truncated(answer, requested_max_tokens) {
        return KeepOriginal(KeptOriginal::Truncated);
    }
    let quality = response_quality(text, expected_json);
    if quality <= 0.0 {
        return KeepOriginal(KeptOriginal::Unusable);
    }
    if quality < config.quality_floor {
        return KeepOriginal(KeptOriginal::BelowFloor);
    }
    let original_quality = response_quality(original, expected_json);
    if quality < original_quality {
        return KeepOriginal(KeptOriginal::WorseThanOriginal);
    }
    TeacherDecision::Accept {
        quality,
        original_quality,
    }
}

/// Back-off after the `consecutive_busy`-th busy answer in a row: the
/// initial back-off doubled per repeat, capped at `busy_backoff_max_ms`. A
/// longer `Retry-After` wins, within the same cap.
pub fn busy_backoff(
    config: &TrainerTeacherConfig,
    consecutive_busy: u32,
    retry_after: Option<Duration>,
) -> Duration {
    let exponent = consecutive_busy.saturating_sub(1).min(20);
    let millis = config
        .busy_backoff_initial_ms
        .saturating_mul(1u64 << exponent)
        .min(config.busy_backoff_max_ms);
    let cap = Duration::from_millis(config.busy_backoff_max_ms);
    Duration::from_millis(millis).max(retry_after.unwrap_or_default().min(cap))
}

/// What the stage does after a call outcome.
#[derive(Clone, Debug, PartialEq)]
pub enum ThrottleAction {
    /// Wait `delay`, then send the next row.
    Continue { delay: Duration },
    /// Put the row back, wait `delay`, then retry.
    Requeue { delay: Duration },
    /// Keep the recorded response for this row, wait `delay`, continue.
    KeepOriginal {
        reason: KeptOriginal,
        delay: Duration,
    },
    /// Keep the recorded response for this row and every row not yet done.
    Stop { reason: String },
}

/// Running throttle state of one stage.
#[derive(Clone, Debug, Default)]
pub struct Throttle {
    pub consecutive_busy: u32,
    pub consecutive_errors: u32,
}

impl Throttle {
    /// Decide what follows a call. `preemptions` is how often the row has
    /// already been preempted, this call included.
    pub fn after(
        &mut self,
        config: &TrainerTeacherConfig,
        outcome: &Result<TeacherCompletionResponse, TeacherCallError>,
        preemptions: u32,
    ) -> ThrottleAction {
        let pause = Duration::from_millis(config.min_interval_ms);
        match outcome {
            Ok(_) => {
                self.consecutive_busy = 0;
                self.consecutive_errors = 0;
                ThrottleAction::Continue { delay: pause }
            }
            Err(TeacherCallError::Busy {
                reason,
                retry_after,
            }) => {
                self.consecutive_busy = self.consecutive_busy.saturating_add(1);
                let delay = busy_backoff(config, self.consecutive_busy, *retry_after).max(pause);
                if reason == "preempted" && preemptions >= MAX_PREEMPTIONS_PER_EXAMPLE {
                    ThrottleAction::KeepOriginal {
                        reason: KeptOriginal::Preempted,
                        delay,
                    }
                } else {
                    ThrottleAction::Requeue { delay }
                }
            }
            Err(TeacherCallError::Unavailable(message)) => ThrottleAction::Stop {
                reason: format!("teacher gateway unavailable: {message}"),
            },
            Err(error @ (TeacherCallError::Timeout | TeacherCallError::Failed(_))) => {
                self.consecutive_errors = self.consecutive_errors.saturating_add(1);
                if self.consecutive_errors >= config.max_consecutive_errors {
                    return ThrottleAction::Stop {
                        reason: format!(
                            "{} consecutive teacher failures (last: {})",
                            self.consecutive_errors,
                            describe_error(error)
                        ),
                    };
                }
                ThrottleAction::KeepOriginal {
                    reason: if matches!(error, TeacherCallError::Timeout) {
                        KeptOriginal::Timeout
                    } else {
                        KeptOriginal::Error
                    },
                    delay: busy_backoff(config, self.consecutive_errors, None).max(pause),
                }
            }
        }
    }
}

fn describe_error(error: &TeacherCallError) -> String {
    match error {
        TeacherCallError::Busy { reason, .. } => format!("busy: {reason}"),
        TeacherCallError::Timeout => "timeout".to_string(),
        TeacherCallError::Unavailable(message) | TeacherCallError::Failed(message) => {
            message.chars().take(300).collect()
        }
    }
}

struct PendingRow {
    example_index: usize,
    preemptions: u32,
    sent: bool,
}

struct StageState {
    queue: VecDeque<PendingRow>,
    throttle: Throttle,
    next_start: Instant,
    stopped: Option<String>,
    accepted: BTreeMap<usize, (String, TeacherProvenance)>,
    report: TeacherStageReport,
}

/// Run the teacher stage over `entries` and return the dataset examples plus
/// the stage report. Never fails: on any problem the affected rows keep
/// their recorded response.
pub async fn run_teacher_stage<B: TeacherBackend>(
    config: &TrainerTeacherConfig,
    backend: &B,
    entries: &[LedgerInteraction],
) -> (Vec<DatasetExample>, TeacherStageReport) {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(config.stage_budget_seconds);
    let originals = original_examples(entries);
    let mut report = TeacherStageReport::new(config);
    let mut queue = VecDeque::new();
    for (example_index, example) in originals.iter().enumerate() {
        let entry = &entries[example.entry_index];
        if is_redacted(entry.prompt_text.as_str())
            || user_prompt_text(entry).trim().is_empty()
            || is_redacted(example.assistant.as_str())
        {
            report.keep(KeptOriginal::Redacted);
            continue;
        }
        // The system prompt is counted once: `prompt_text` already held it,
        // so rows were refused as too long at about half the real limit.
        let prompt_chars = user_prompt_text(entry).chars().count()
            + entry
                .system_prompt
                .as_deref()
                .map(|system| system.chars().count())
                .unwrap_or(0);
        if prompt_chars > config.max_prompt_chars {
            report.keep(KeptOriginal::PromptTooLong);
            continue;
        }
        report.eligible += 1;
        if queue.len() >= config.max_examples_per_snapshot {
            report.not_selected += 1;
            continue;
        }
        queue.push_back(PendingRow {
            example_index,
            preemptions: 0,
            sent: false,
        });
    }
    let state = Mutex::new(StageState {
        queue,
        throttle: Throttle::default(),
        next_start: started,
        stopped: None,
        accepted: BTreeMap::new(),
        report,
    });
    let workers = (0..config.concurrency.max(1))
        .map(|_| teacher_worker(config, backend, entries, &originals, &state, deadline));
    futures::future::join_all(workers).await;

    let StageState {
        queue,
        stopped,
        accepted,
        mut report,
        ..
    } = state.into_inner();
    let leftover_reason = if stopped.is_some() {
        KeptOriginal::StageStopped
    } else {
        KeptOriginal::BudgetExhausted
    };
    if !queue.is_empty() && stopped.is_none() {
        report.budget_exhausted = true;
    }
    for _ in &queue {
        report.keep(leftover_reason);
    }
    report.stopped = stopped;

    let mut examples = Vec::with_capacity(originals.len() + accepted.len());
    for (example_index, original) in originals.into_iter().enumerate() {
        match accepted.get(&example_index) {
            Some((text, provenance)) => {
                let teacher = DatasetExample {
                    entry_index: original.entry_index,
                    assistant: text.clone(),
                    source: ExampleSource::Teacher(Box::new(provenance.clone())),
                };
                match config.mode {
                    TeacherMode::Relabel => {
                        report.replaced += 1;
                        examples.push(teacher);
                    }
                    TeacherMode::Augment => {
                        report.augmented += 1;
                        examples.push(original);
                        examples.push(teacher);
                    }
                }
            }
            None => examples.push(original),
        }
    }
    report.teacher_examples = accepted.len();
    report.elapsed_ms = started.elapsed().as_millis() as u64;
    (examples, report)
}

async fn teacher_worker<B: TeacherBackend>(
    config: &TrainerTeacherConfig,
    backend: &B,
    entries: &[LedgerInteraction],
    originals: &[DatasetExample],
    state: &Mutex<StageState>,
    deadline: Instant,
) {
    let client_timeout = Duration::from_secs(config.request_timeout_seconds) + CLIENT_TIMEOUT_GRACE;
    loop {
        // Reserve the next row and a start time. Start times are spaced by
        // `min_interval_ms` across workers and pushed back by busy answers.
        let (mut row, start_at) = {
            let mut guard = state.lock().await;
            if guard.stopped.is_some() {
                return;
            }
            let now = Instant::now();
            let start_at = guard.next_start.max(now);
            if start_at >= deadline {
                return;
            }
            let Some(row) = guard.queue.pop_front() else {
                return;
            };
            guard.next_start = start_at + Duration::from_millis(config.min_interval_ms);
            (row, start_at)
        };
        tokio::time::sleep_until(start_at).await;
        let original = &originals[row.example_index];
        let entry = &entries[original.entry_index];
        let request = TeacherCompletionRequest {
            model: config.model.clone(),
            system: entry
                .system_prompt
                .clone()
                .filter(|system| !system.trim().is_empty()),
            prompt: user_prompt_text(entry).to_string(),
            request_category: entry.request_category.clone(),
            max_tokens: Some(config.max_tokens),
            temperature: Some(config.temperature),
            timeout_seconds: Some(config.request_timeout_seconds),
            ledger_id: Some(entry.id),
        };
        let outcome = match tokio::time::timeout(client_timeout, backend.complete(request)).await {
            Ok(outcome) => outcome,
            Err(_) => Err(TeacherCallError::Timeout),
        };
        let preempted = matches!(
            &outcome,
            Err(TeacherCallError::Busy { reason, .. }) if reason == "preempted"
        );
        if preempted {
            row.preemptions += 1;
        }

        let mut guard = state.lock().await;
        guard.report.calls += 1;
        if !row.sent {
            row.sent = true;
            guard.report.sent += 1;
        }
        if matches!(outcome, Err(TeacherCallError::Busy { .. })) {
            guard.report.busy_responses += 1;
        }
        if preempted {
            guard.report.preemptions += 1;
        }
        if let Ok(answer) = &outcome {
            let expected_json = expects_json(entry, original.assistant.as_str());
            match judge_teacher_answer(
                config,
                original.assistant.as_str(),
                expected_json,
                answer,
                config.max_tokens,
            ) {
                TeacherDecision::Accept {
                    quality,
                    original_quality,
                } => {
                    let provenance = TeacherProvenance {
                        teacher_model: config.model.clone(),
                        resolved_model: answer.model.clone(),
                        served_model: answer.served_model.clone(),
                        system_fingerprint: answer.system_fingerprint.clone(),
                        provider: answer.provider.clone(),
                        request_id: answer.request_id.clone(),
                        mode: config.mode.as_str(),
                        quality,
                        original_quality,
                        finish_reason: answer.finish_reason.clone(),
                        completion_tokens: answer.completion_tokens,
                        latency_ms: answer.latency_ms,
                    };
                    let report = &mut guard.report;
                    report.resolved_models.insert(answer.model.clone());
                    if let Some(served) = answer.served_model.clone() {
                        report.served_models.insert(served);
                    }
                    if let Some(fingerprint) = answer.system_fingerprint.clone() {
                        report.system_fingerprints.insert(fingerprint);
                    }
                    guard.accepted.insert(
                        row.example_index,
                        (answer.text.trim().to_string(), provenance),
                    );
                }
                TeacherDecision::KeepOriginal(reason) => {
                    tracing::debug!(
                        ledger_id = entry.id,
                        reason = reason.as_str(),
                        "teacher answer not used; keeping the recorded response"
                    );
                    guard.report.keep(reason);
                }
            }
        }
        let preemptions = row.preemptions;
        let now = Instant::now();
        match guard.throttle.after(config, &outcome, preemptions) {
            ThrottleAction::Continue { delay } => {
                guard.next_start = guard.next_start.max(now + delay);
            }
            ThrottleAction::Requeue { delay } => {
                guard.queue.push_front(row);
                guard.next_start = guard.next_start.max(now + delay);
            }
            ThrottleAction::KeepOriginal { reason, delay } => {
                guard.report.keep(reason);
                guard.next_start = guard.next_start.max(now + delay);
            }
            ThrottleAction::Stop { reason } => {
                tracing::warn!(reason = %reason, "teacher stage stopped; remaining rows keep their recorded responses");
                guard.report.keep(KeptOriginal::StageStopped);
                guard.stopped.get_or_insert(reason);
            }
        }
    }
}

/// Production backend: the serve role's teacher gateway over HTTP.
pub struct GatewayTeacher {
    client: Client,
    url: String,
    token: Zeroizing<String>,
}

impl GatewayTeacher {
    /// Build the backend from `trainer.teacher`. Fails (and the stage does
    /// not start) without a base URL or token.
    pub fn from_config(config: &TrainerTeacherConfig) -> Result<Self, String> {
        let base = config
            .gail_base_url
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "trainer.teacher.gail_base_url is not set".to_string())?;
        let token = std::env::var(config.gail_token_env.as_str())
            .ok()
            .map(|value| Zeroizing::new(value.trim().to_string()))
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                format!(
                    "environment variable {} (Gail token with the teacher scope) is not set",
                    config.gail_token_env
                )
            })?;
        let client = Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(config.request_timeout_seconds) + CLIENT_TIMEOUT_GRACE)
            .user_agent(format!(
                "gail-trainer-teacher/{}",
                env!("CARGO_PKG_VERSION")
            ))
            .build()
            .map_err(|error| format!("teacher HTTP client: {error}"))?;
        Ok(Self {
            client,
            url: format!("{}{ROUTE}", base.trim_end_matches('/')),
            token,
        })
    }
}

impl TeacherBackend for GatewayTeacher {
    async fn complete(
        &self,
        request: TeacherCompletionRequest,
    ) -> Result<TeacherCompletionResponse, TeacherCallError> {
        let response = self
            .client
            .post(self.url.as_str())
            .bearer_auth(self.token.as_str())
            .json(&request)
            .send()
            .await
            .map_err(|error| {
                if error.is_timeout() {
                    TeacherCallError::Timeout
                } else {
                    TeacherCallError::Failed(format!(
                        "teacher gateway request failed: {}",
                        error.without_url()
                    ))
                }
            })?;
        let status = response.status();
        let retry_after = response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok())
            .map(Duration::from_secs);
        let body = response.text().await.map_err(|error| {
            if error.is_timeout() {
                TeacherCallError::Timeout
            } else {
                TeacherCallError::Failed(format!("teacher gateway body: {}", error.without_url()))
            }
        })?;
        classify_gateway_response(status, retry_after, body.as_str())
    }
}

/// Map one gateway HTTP answer to a teacher outcome.
pub fn classify_gateway_response(
    status: StatusCode,
    retry_after: Option<Duration>,
    body: &str,
) -> Result<TeacherCompletionResponse, TeacherCallError> {
    let snippet = || body.chars().take(300).collect::<String>();
    match status {
        StatusCode::OK => {
            let answer =
                serde_json::from_str::<TeacherCompletionResponse>(body).map_err(|error| {
                    TeacherCallError::Failed(format!(
                        "teacher gateway returned invalid JSON: {error}"
                    ))
                })?;
            if !answer.teacher {
                return Err(TeacherCallError::Failed(
                    "teacher gateway answer is not marked as a teacher answer".to_string(),
                ));
            }
            Ok(answer)
        }
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
            let busy = serde_json::from_str::<TeacherBusyResponse>(body).unwrap_or_default();
            let reason = if busy.reason.is_empty() {
                format!("http_{}", status.as_u16())
            } else {
                busy.reason
            };
            let retry_after = retry_after.or_else(|| {
                (busy.retry_after_seconds > 0)
                    .then(|| Duration::from_secs(busy.retry_after_seconds))
            });
            Err(TeacherCallError::Busy {
                reason,
                retry_after,
            })
        }
        StatusCode::GATEWAY_TIMEOUT | StatusCode::REQUEST_TIMEOUT => Err(TeacherCallError::Timeout),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::NOT_FOUND => Err(
            TeacherCallError::Unavailable(format!("HTTP {}: {}", status.as_u16(), snippet())),
        ),
        _ => Err(TeacherCallError::Failed(format!(
            "HTTP {}: {}",
            status.as_u16(),
            snippet()
        ))),
    }
}

#[cfg(test)]
mod tests;
