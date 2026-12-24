use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::*;

fn entry(id: i64, prompt: &str, response: Option<&str>) -> LedgerInteraction {
    LedgerInteraction {
        id,
        request_id: format!("req-{id}"),
        conversation_id: format!("conv-{id}"),
        workflow: "general".to_string(),
        role: "general".to_string(),
        provider_requested: Some("openai".to_string()),
        model_requested: Some("qwen3.5:4b".to_string()),
        provider_resolved: Some("llamacpp-qc02".to_string()),
        model_resolved: Some("qwen3.5:4b".to_string()),
        request_category: None,
        system_prompt: Some("You are Gail.".to_string()),
        prompt_text: prompt.to_string(),
        response_text: response.map(ToOwned::to_owned),
        message_roles: vec!["user".to_string()],
        status: "ok".to_string(),
        error_text: None,
        latency_ms: Some(900),
        usage: None,
        raw: None,
        metadata: None,
        mirror_status: None,
        mirror_attempts: 0,
        validation_status: None,
        created_ts: 0.0,
    }
}

fn enabled_config() -> TrainerTeacherConfig {
    TrainerTeacherConfig {
        enabled: true,
        min_interval_ms: 1_000,
        ..TrainerTeacherConfig::default()
    }
}

fn answer(text: &str) -> TeacherCompletionResponse {
    TeacherCompletionResponse {
        teacher: true,
        request_id: "teacher-req".to_string(),
        text: text.to_string(),
        model_requested: "qwen-latest".to_string(),
        provider: "llamacpp-qc01".to_string(),
        model: "qwen4:35b-a3b".to_string(),
        served_model: Some("Qwen4-35B-A3B-Q4_K_M.gguf".to_string()),
        system_fingerprint: Some("b13141-759d43c1".to_string()),
        final_source: "llm".to_string(),
        finish_reason: Some("stop".to_string()),
        completion_tokens: Some(64),
        latency_ms: 4_000,
    }
}

const GOOD: &str = "A complete and useful teacher answer with enough detail for the caller.";
const SHORT_ORIGINAL: &str = "ok";

/// Scripted backend: answers by ledger id, counts calls and tracks the
/// highest number of concurrent calls.
#[derive(Default)]
struct ScriptedTeacher {
    script: std::sync::Mutex<
        std::collections::HashMap<
            i64,
            VecDeque<Result<TeacherCompletionResponse, TeacherCallError>>,
        >,
    >,
    requests: std::sync::Mutex<Vec<TeacherCompletionRequest>>,
    calls: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

impl ScriptedTeacher {
    fn on(
        self,
        ledger_id: i64,
        outcome: Result<TeacherCompletionResponse, TeacherCallError>,
    ) -> Self {
        self.script
            .lock()
            .unwrap()
            .entry(ledger_id)
            .or_default()
            .push_back(outcome);
        self
    }
}

impl TeacherBackend for ScriptedTeacher {
    async fn complete(
        &self,
        request: TeacherCompletionRequest,
    ) -> Result<TeacherCompletionResponse, TeacherCallError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(500)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        let ledger_id = request.ledger_id.unwrap_or_default();
        self.requests.lock().unwrap().push(request);
        self.script
            .lock()
            .unwrap()
            .get_mut(&ledger_id)
            .and_then(VecDeque::pop_front)
            .unwrap_or_else(|| Ok(answer(GOOD)))
    }
}

fn kept(report: &TeacherStageReport, reason: KeptOriginal) -> usize {
    report
        .kept_original
        .get(reason.as_str())
        .copied()
        .unwrap_or(0)
}

// ---------------------------------------------------------------- selection

#[test]
fn a_better_teacher_answer_is_accepted() {
    let config = enabled_config();
    let decision = judge_teacher_answer(&config, SHORT_ORIGINAL, false, &answer(GOOD), 2_048);
    assert!(
        matches!(decision, TeacherDecision::Accept { quality, original_quality }
        if quality > original_quality && quality >= config.quality_floor)
    );
}

#[test]
fn a_teacher_answer_worse_than_the_original_keeps_the_original() {
    let config = TrainerTeacherConfig {
        quality_floor: 0.5,
        ..enabled_config()
    };
    // Short teacher answer (0.75) against a long, useful original (0.9).
    let decision = judge_teacher_answer(&config, GOOD, false, &answer("Short."), 2_048);
    assert_eq!(
        decision,
        TeacherDecision::KeepOriginal(KeptOriginal::WorseThanOriginal)
    );
}

#[test]
fn empty_truncated_and_refused_answers_are_never_used() {
    let config = enabled_config();
    let judge = |answer: &TeacherCompletionResponse| {
        judge_teacher_answer(&config, SHORT_ORIGINAL, false, answer, 2_048)
    };
    assert_eq!(
        judge(&answer("   ")),
        TeacherDecision::KeepOriginal(KeptOriginal::Empty)
    );

    let mut cut = answer(GOOD);
    cut.finish_reason = Some("length".to_string());
    assert_eq!(
        judge(&cut),
        TeacherDecision::KeepOriginal(KeptOriginal::Truncated)
    );
    let mut at_limit = answer(GOOD);
    at_limit.finish_reason = None;
    at_limit.completion_tokens = Some(2_048);
    assert_eq!(
        judge(&at_limit),
        TeacherDecision::KeepOriginal(KeptOriginal::Truncated)
    );
    let open_fence = answer("Here is the code you asked for:\n```rust\nfn main() {");
    assert_eq!(
        judge(&open_fence),
        TeacherDecision::KeepOriginal(KeptOriginal::Truncated)
    );

    assert_eq!(
        judge(&answer(
            "I cannot help with that request, sorry about that."
        )),
        TeacherDecision::KeepOriginal(KeptOriginal::Unusable)
    );
    assert_eq!(
        judge(&answer("<think>reasoning only</think>")),
        TeacherDecision::KeepOriginal(KeptOriginal::Unusable)
    );
}

#[test]
fn json_exchanges_require_valid_json_from_the_teacher() {
    let config = enabled_config();
    let original = r#"{"action":"hold","confidence":0.4}"#;
    let row = entry(1, "Return JSON.", Some(original));
    assert!(expects_json(&row, original));
    assert_eq!(
        judge_teacher_answer(&config, original, true, &answer(GOOD), 2_048),
        TeacherDecision::KeepOriginal(KeptOriginal::Unusable)
    );
    let better = r#"{"action":"hold","confidence":0.4,"reason":"trend is flat on all timeframes"}"#;
    assert!(matches!(
        judge_teacher_answer(&config, original, true, &answer(better), 2_048),
        TeacherDecision::Accept { .. }
    ));
}

#[test]
fn quality_floor_is_enforced() {
    let config = TrainerTeacherConfig {
        quality_floor: 0.85,
        ..enabled_config()
    };
    // 0.75: valid but shorter than 40 characters.
    assert_eq!(
        judge_teacher_answer(
            &config,
            SHORT_ORIGINAL,
            false,
            &answer("Valid short."),
            2_048
        ),
        TeacherDecision::KeepOriginal(KeptOriginal::BelowFloor)
    );
}

#[test]
fn only_the_configured_teacher_model_counts() {
    let config = enabled_config();
    // `qwen-latest` fell back to an older generation.
    let mut fallback = answer(GOOD);
    fallback.model = "qwen3.5:9b".to_string();
    fallback.served_model = Some("Qwen3.5-9B-Q4_K_M.gguf".to_string());
    assert_eq!(
        judge_teacher_answer(&config, SHORT_ORIGINAL, false, &fallback, 2_048),
        TeacherDecision::KeepOriginal(KeptOriginal::ModelMismatch)
    );
    // Matching on the served model id is enough.
    let mut served = answer(GOOD);
    served.model = "qwen-latest".to_string();
    assert!(matches!(
        judge_teacher_answer(&config, SHORT_ORIGINAL, false, &served, 2_048),
        TeacherDecision::Accept { .. }
    ));
    // An empty requirement accepts any model.
    let open = TrainerTeacherConfig {
        require_resolved_model: Vec::new(),
        ..enabled_config()
    };
    assert!(matches!(
        judge_teacher_answer(&open, SHORT_ORIGINAL, false, &fallback, 2_048),
        TeacherDecision::Accept { .. }
    ));
}

#[test]
fn degraded_or_unmarked_answers_are_not_teacher_answers() {
    let config = enabled_config();
    let mut degraded = answer(GOOD);
    degraded.final_source = "degraded_policy".to_string();
    assert_eq!(
        judge_teacher_answer(&config, SHORT_ORIGINAL, false, &degraded, 2_048),
        TeacherDecision::KeepOriginal(KeptOriginal::NotModelAnswer)
    );
    let mut unmarked = answer(GOOD);
    unmarked.teacher = false;
    assert_eq!(
        judge_teacher_answer(&config, SHORT_ORIGINAL, false, &unmarked, 2_048),
        TeacherDecision::KeepOriginal(KeptOriginal::NotModelAnswer)
    );
}

// ------------------------------------------------------- no feedback loop

#[test]
fn teacher_workflow_rows_never_enter_a_dataset() {
    let mut teacher_row = entry(2, "prompt", Some(GOOD));
    teacher_row.workflow = TEACHER_WORKFLOW.to_string();
    let entries = vec![
        entry(1, "prompt", Some(GOOD)),
        teacher_row,
        entry(3, "prompt", None),
        entry(4, "prompt", Some("  ")),
    ];
    let examples = original_examples(&entries);
    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].entry_index, 0);
    assert_eq!(examples[0].source, ExampleSource::Original);
}

#[tokio::test(start_paused = true)]
async fn teacher_requests_carry_the_configured_model_and_bounds() {
    let config = enabled_config();
    let backend = ScriptedTeacher::default();
    let mut row = entry(7, "Explain the plan.", Some(SHORT_ORIGINAL));
    row.request_category = Some("json".to_string());
    row.response_text = Some(r#"{"plan":"x"}"#.to_string());
    let _ = run_teacher_stage(&config, &backend, &[row]).await;
    let requests = backend.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.model, "qwen-latest");
    assert_eq!(request.ledger_id, Some(7));
    assert_eq!(request.system.as_deref(), Some("You are Gail."));
    assert_eq!(request.prompt, "Explain the plan.");
    assert_eq!(request.request_category.as_deref(), Some("json"));
    assert_eq!(request.max_tokens, Some(config.max_tokens));
    assert_eq!(
        request.timeout_seconds,
        Some(config.request_timeout_seconds)
    );
}

/// A row as the ledger records it: `prompt_text` is the flattened request,
/// so it starts with the trimmed system prompt and a newline.
fn ledger_shaped_entry(id: i64, system: &str, user: &str) -> LedgerInteraction {
    let mut row = entry(id, &format!("{}\n{user}", system.trim()), Some(GOOD));
    row.system_prompt = Some(system.to_string());
    row
}

#[test]
fn dataset_lines_carry_the_system_prompt_once() {
    let system = "You are a trading advisor.\nReturn JSON only.";
    let user = "MARKET DATA:\n  rank=1: bitget/BTC/USDT: price=1.0";
    let row = ledger_shaped_entry(21, system, user);
    let example = DatasetExample {
        entry_index: 0,
        assistant: GOOD.to_string(),
        source: ExampleSource::Original,
    };
    let line = dataset_line(&row, &example);
    let messages = line["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["content"], system);
    assert_eq!(messages[1]["role"], "user");
    assert_eq!(messages[1]["content"], user);
    let copies = messages
        .iter()
        .filter_map(|message| message["content"].as_str())
        .map(|content| content.matches("You are a trading advisor.").count())
        .sum::<usize>();
    assert_eq!(copies, 1);
}

#[test]
fn prompts_that_do_not_start_with_the_system_prompt_are_unchanged() {
    // Legacy rows and rows whose user text merely begins with the same words.
    let mut legacy = entry(22, "Explain the plan.", Some(GOOD));
    legacy.system_prompt = Some("You are Gail.".to_string());
    assert_eq!(user_prompt_text(&legacy), "Explain the plan.");

    let mut no_separator = entry(23, "You are Gail.Really?", Some(GOOD));
    no_separator.system_prompt = Some("You are Gail.".to_string());
    assert_eq!(user_prompt_text(&no_separator), "You are Gail.Really?");

    let mut no_system = entry(24, "You are Gail.\nHello", Some(GOOD));
    no_system.system_prompt = None;
    assert_eq!(user_prompt_text(&no_system), "You are Gail.\nHello");

    // A padded system prompt is trimmed before flattening.
    let padded = ledger_shaped_entry(25, "  You are Gail.  ", "Hello");
    assert_eq!(user_prompt_text(&padded), "Hello");
}

#[tokio::test(start_paused = true)]
async fn teacher_requests_carry_the_system_prompt_once() {
    let config = enabled_config();
    let backend = ScriptedTeacher::default();
    let mut row = ledger_shaped_entry(26, "You are Gail.", "Explain the plan.");
    row.response_text = Some(SHORT_ORIGINAL.to_string());
    let _ = run_teacher_stage(&config, &backend, &[row]).await;
    let requests = backend.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].system.as_deref(), Some("You are Gail."));
    assert_eq!(requests[0].prompt, "Explain the plan.");
}

#[tokio::test(start_paused = true)]
async fn the_prompt_length_limit_counts_the_system_prompt_once() {
    let system = "S".repeat(600);
    let user = "U".repeat(300);
    let config = TrainerTeacherConfig {
        max_prompt_chars: 1_000,
        ..enabled_config()
    };
    let backend = ScriptedTeacher::default();
    let mut row = ledger_shaped_entry(27, &system, &user);
    row.response_text = Some(SHORT_ORIGINAL.to_string());
    // 900 characters of real prompt: counted twice it was 1,501 and refused.
    let (_, report) = run_teacher_stage(&config, &backend, &[row]).await;
    assert_eq!(kept(&report, KeptOriginal::PromptTooLong), 0);
    assert_eq!(report.eligible, 1);
}

// ------------------------------------------------------------- provenance

#[test]
fn dataset_lines_record_their_source_and_teacher_provenance() {
    let row = entry(11, "What is AARNN?", Some(SHORT_ORIGINAL));
    let original = DatasetExample {
        entry_index: 0,
        assistant: SHORT_ORIGINAL.to_string(),
        source: ExampleSource::Original,
    };
    let line = dataset_line(&row, &original);
    assert_eq!(line["metadata"]["source"], "original");
    assert_eq!(line["metadata"]["ledger_id"], 11);
    assert!(line["metadata"].get("teacher").is_none());
    assert_eq!(line["messages"][0]["role"], "system");
    assert_eq!(line["messages"][2]["content"], SHORT_ORIGINAL);

    let provenance = TeacherProvenance {
        teacher_model: "qwen-latest".to_string(),
        resolved_model: "qwen4:35b-a3b".to_string(),
        served_model: Some("Qwen4-35B-A3B-Q4_K_M.gguf".to_string()),
        system_fingerprint: Some("b13141-759d43c1".to_string()),
        provider: "llamacpp-qc01".to_string(),
        request_id: "teacher-req".to_string(),
        mode: "relabel",
        quality: 0.9,
        original_quality: 0.75,
        finish_reason: Some("stop".to_string()),
        completion_tokens: Some(64),
        latency_ms: 4_000,
    };
    let teacher = DatasetExample {
        entry_index: 0,
        assistant: GOOD.to_string(),
        source: ExampleSource::Teacher(Box::new(provenance)),
    };
    let line = dataset_line(&row, &teacher);
    let metadata = &line["metadata"];
    assert_eq!(metadata["source"], "teacher");
    assert_eq!(metadata["teacher"]["teacher_model"], "qwen-latest");
    assert_eq!(metadata["teacher"]["resolved_model"], "qwen4:35b-a3b");
    assert_eq!(
        metadata["teacher"]["served_model"],
        "Qwen4-35B-A3B-Q4_K_M.gguf"
    );
    assert_eq!(metadata["teacher"]["system_fingerprint"], "b13141-759d43c1");
    assert_eq!(metadata["teacher"]["mode"], "relabel");
    // The original exchange's own model stays visible next to the teacher.
    assert_eq!(metadata["model"], "qwen3.5:4b");
    assert_eq!(line["messages"][2]["content"], GOOD);

    let lineage = snapshot_lineage(
        "snap-1",
        &[original, teacher],
        &TeacherStageReport::not_started(&enabled_config(), "test"),
    );
    assert_eq!(lineage["examples"], 2);
    assert_eq!(lineage["teacher_examples"], 1);
    assert_eq!(lineage["original_examples"], 1);
    assert_eq!(lineage["distilled"], true);
    assert_eq!(lineage["teacher"]["model"], "qwen-latest");
}

// ------------------------------------------------------- throttle/backoff

#[test]
fn busy_backoff_doubles_is_capped_and_honours_retry_after() {
    let config = TrainerTeacherConfig {
        busy_backoff_initial_ms: 5_000,
        busy_backoff_max_ms: 60_000,
        ..enabled_config()
    };
    assert_eq!(busy_backoff(&config, 1, None), Duration::from_secs(5));
    assert_eq!(busy_backoff(&config, 2, None), Duration::from_secs(10));
    assert_eq!(busy_backoff(&config, 3, None), Duration::from_secs(20));
    assert_eq!(busy_backoff(&config, 10, None), Duration::from_secs(60));
    assert_eq!(
        busy_backoff(&config, 1, Some(Duration::from_secs(30))),
        Duration::from_secs(30),
        "a longer Retry-After wins"
    );
    assert_eq!(
        busy_backoff(&config, 1, Some(Duration::from_secs(3_600))),
        Duration::from_secs(60),
        "Retry-After is capped by busy_backoff_max_ms"
    );
}

#[test]
fn throttle_backs_off_on_busy_and_resets_on_success() {
    let config = TrainerTeacherConfig {
        busy_backoff_initial_ms: 5_000,
        busy_backoff_max_ms: 300_000,
        min_interval_ms: 2_000,
        ..enabled_config()
    };
    let busy = |reason: &str| {
        Err(TeacherCallError::Busy {
            reason: reason.to_string(),
            retry_after: None,
        })
    };
    let mut throttle = Throttle::default();
    assert_eq!(
        throttle.after(&config, &busy("live_traffic"), 0),
        ThrottleAction::Requeue {
            delay: Duration::from_secs(5)
        }
    );
    assert_eq!(
        throttle.after(&config, &busy("upstream_busy"), 0),
        ThrottleAction::Requeue {
            delay: Duration::from_secs(10)
        }
    );
    assert_eq!(
        throttle.after(&config, &Ok(answer(GOOD)), 0),
        ThrottleAction::Continue {
            delay: Duration::from_secs(2)
        }
    );
    assert_eq!(throttle.consecutive_busy, 0);
    // A row preempted twice mid-generation gives up and keeps its original.
    assert!(matches!(
        throttle.after(&config, &busy("preempted"), 1),
        ThrottleAction::Requeue { .. }
    ));
    assert!(matches!(
        throttle.after(&config, &busy("preempted"), 2),
        ThrottleAction::KeepOriginal {
            reason: KeptOriginal::Preempted,
            ..
        }
    ));
}

#[test]
fn throttle_stops_on_unavailable_gateway_and_repeated_errors() {
    let config = TrainerTeacherConfig {
        max_consecutive_errors: 2,
        ..enabled_config()
    };
    let mut throttle = Throttle::default();
    assert!(matches!(
        throttle.after(
            &config,
            &Err(TeacherCallError::Unavailable("HTTP 404".into())),
            0
        ),
        ThrottleAction::Stop { .. }
    ));
    let mut throttle = Throttle::default();
    assert!(matches!(
        throttle.after(&config, &Err(TeacherCallError::Timeout), 0),
        ThrottleAction::KeepOriginal {
            reason: KeptOriginal::Timeout,
            ..
        }
    ));
    assert!(matches!(
        throttle.after(
            &config,
            &Err(TeacherCallError::Failed("HTTP 502".into())),
            0
        ),
        ThrottleAction::Stop { .. }
    ));
}

#[test]
fn gateway_answers_map_to_teacher_outcomes() {
    let ok = serde_json::to_string(&answer(GOOD)).unwrap();
    assert_eq!(
        classify_gateway_response(StatusCode::OK, None, &ok)
            .unwrap()
            .text,
        GOOD
    );
    let unmarked = serde_json::to_string(&TeacherCompletionResponse {
        teacher: false,
        ..answer(GOOD)
    })
    .unwrap();
    assert!(matches!(
        classify_gateway_response(StatusCode::OK, None, &unmarked),
        Err(TeacherCallError::Failed(_))
    ));
    let busy = r#"{"busy":true,"reason":"live_traffic","live_in_flight":2,"teacher_in_flight":0,"retry_after_seconds":5}"#;
    assert_eq!(
        classify_gateway_response(
            StatusCode::SERVICE_UNAVAILABLE,
            Some(Duration::from_secs(7)),
            busy
        ),
        Err(TeacherCallError::Busy {
            reason: "live_traffic".to_string(),
            retry_after: Some(Duration::from_secs(7)),
        })
    );
    assert_eq!(
        classify_gateway_response(StatusCode::TOO_MANY_REQUESTS, None, "slow down"),
        Err(TeacherCallError::Busy {
            reason: "http_429".to_string(),
            retry_after: None,
        })
    );
    assert_eq!(
        classify_gateway_response(StatusCode::GATEWAY_TIMEOUT, None, ""),
        Err(TeacherCallError::Timeout)
    );
    for status in [
        StatusCode::NOT_FOUND,
        StatusCode::UNAUTHORIZED,
        StatusCode::FORBIDDEN,
    ] {
        assert!(matches!(
            classify_gateway_response(status, None, "{}"),
            Err(TeacherCallError::Unavailable(_))
        ));
    }
    assert!(matches!(
        classify_gateway_response(StatusCode::BAD_GATEWAY, None, "{}"),
        Err(TeacherCallError::Failed(_))
    ));
}

#[tokio::test]
async fn gateway_backend_needs_a_base_url_and_token() {
    let mut config = enabled_config();
    assert!(GatewayTeacher::from_config(&config).is_err());
    config.gail_base_url = Some("http://127.0.0.1:9".to_string());
    config.gail_token_env = "GAIL_TEACHER_TOKEN_UNSET_IN_TESTS".to_string();
    let error = GatewayTeacher::from_config(&config)
        .err()
        .expect("missing token");
    assert!(error.contains("GAIL_TEACHER_TOKEN_UNSET_IN_TESTS"));
}

// ------------------------------------------------------------ whole stage

#[tokio::test(start_paused = true)]
async fn relabel_replaces_better_answers_and_keeps_originals_otherwise() {
    let config = enabled_config();
    let entries = vec![
        entry(1, "first", Some(SHORT_ORIGINAL)),
        entry(2, "second", Some(GOOD)),
        entry(3, "third", Some(SHORT_ORIGINAL)),
        entry(4, "fourth", Some(SHORT_ORIGINAL)),
        entry(5, "fifth", None),
    ];
    let backend = ScriptedTeacher::default()
        .on(1, Ok(answer(GOOD)))
        // Worse than the long original: keep the original.
        .on(2, Ok(answer("Short.")))
        .on(3, Err(TeacherCallError::Timeout))
        .on(4, Err(TeacherCallError::Failed("HTTP 502".into())));
    let (examples, report) = run_teacher_stage(&config, &backend, &entries).await;

    // The snapshot still has one line per usable row.
    assert_eq!(examples.len(), 4);
    assert_eq!(examples[0].assistant, GOOD);
    assert!(matches!(examples[0].source, ExampleSource::Teacher(_)));
    assert_eq!(examples[1].assistant, GOOD);
    assert_eq!(examples[1].source, ExampleSource::Original);
    assert_eq!(examples[2].assistant, SHORT_ORIGINAL);
    assert_eq!(examples[2].source, ExampleSource::Original);
    assert_eq!(examples[3].source, ExampleSource::Original);

    assert_eq!(report.teacher_examples, 1);
    assert_eq!(report.replaced, 1);
    assert_eq!(report.sent, 4);
    assert_eq!(kept(&report, KeptOriginal::WorseThanOriginal), 1);
    assert_eq!(kept(&report, KeptOriginal::Timeout), 1);
    assert_eq!(kept(&report, KeptOriginal::Error), 1);
    assert!(report.stopped.is_none());
    assert!(report.resolved_models.contains("qwen4:35b-a3b"));
    assert!(report.system_fingerprints.contains("b13141-759d43c1"));
    if let ExampleSource::Teacher(provenance) = &examples[0].source {
        assert_eq!(provenance.teacher_model, "qwen-latest");
        assert_eq!(provenance.mode, "relabel");
        assert!(provenance.quality > provenance.original_quality);
    }
}

#[tokio::test(start_paused = true)]
async fn augment_adds_teacher_lines_next_to_the_originals() {
    let config = TrainerTeacherConfig {
        mode: TeacherMode::Augment,
        ..enabled_config()
    };
    let entries = vec![
        entry(1, "first", Some(SHORT_ORIGINAL)),
        entry(2, "second", Some(SHORT_ORIGINAL)),
    ];
    let backend = ScriptedTeacher::default().on(2, Ok(answer("")));
    let (examples, report) = run_teacher_stage(&config, &backend, &entries).await;
    assert_eq!(examples.len(), 3);
    assert_eq!(examples[0].source, ExampleSource::Original);
    assert_eq!(examples[0].assistant, SHORT_ORIGINAL);
    assert!(matches!(examples[1].source, ExampleSource::Teacher(_)));
    assert_eq!(examples[1].entry_index, 0);
    assert_eq!(examples[2].source, ExampleSource::Original);
    assert_eq!(report.augmented, 1);
    assert_eq!(report.teacher_examples, 1);
    assert_eq!(kept(&report, KeptOriginal::Empty), 1);
}

#[tokio::test(start_paused = true)]
async fn an_unavailable_gateway_stops_the_stage_and_the_snapshot_proceeds() {
    let config = enabled_config();
    let entries = (1..=5)
        .map(|id| entry(id, "prompt", Some(SHORT_ORIGINAL)))
        .collect::<Vec<_>>();
    let backend = ScriptedTeacher::default().on(
        1,
        Err(TeacherCallError::Unavailable("HTTP 404: not found".into())),
    );
    let (examples, report) = run_teacher_stage(&config, &backend, &entries).await;
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    assert_eq!(examples.len(), 5);
    assert!(
        examples
            .iter()
            .all(|example| example.source == ExampleSource::Original)
    );
    assert!(report.stopped.as_deref().unwrap().contains("unavailable"));
    assert_eq!(kept(&report, KeptOriginal::StageStopped), 5);
    assert_eq!(report.teacher_examples, 0);
}

#[tokio::test(start_paused = true)]
async fn busy_answers_back_off_then_retry_the_same_row() {
    let config = TrainerTeacherConfig {
        busy_backoff_initial_ms: 5_000,
        ..enabled_config()
    };
    let entries = vec![entry(1, "first", Some(SHORT_ORIGINAL))];
    let busy = || {
        Err(TeacherCallError::Busy {
            reason: "live_traffic".to_string(),
            retry_after: None,
        })
    };
    let backend = ScriptedTeacher::default()
        .on(1, busy())
        .on(1, busy())
        .on(1, Ok(answer(GOOD)));
    let started = Instant::now();
    let (examples, report) = run_teacher_stage(&config, &backend, &entries).await;
    assert_eq!(report.calls, 3);
    assert_eq!(report.busy_responses, 2);
    assert_eq!(report.sent, 1);
    assert_eq!(report.teacher_examples, 1);
    assert!(matches!(examples[0].source, ExampleSource::Teacher(_)));
    // 5 s then 10 s of back-off before the third call.
    assert!(started.elapsed() >= Duration::from_secs(15));
}

#[tokio::test(start_paused = true)]
async fn a_stage_that_never_finds_gail_idle_ends_at_its_budget() {
    let config = TrainerTeacherConfig {
        stage_budget_seconds: 60,
        busy_backoff_initial_ms: 5_000,
        busy_backoff_max_ms: 20_000,
        ..enabled_config()
    };
    let entries = vec![
        entry(1, "first", Some(SHORT_ORIGINAL)),
        entry(2, "second", Some(SHORT_ORIGINAL)),
    ];
    let mut backend = ScriptedTeacher::default();
    for _ in 0..100 {
        backend = backend.on(
            1,
            Err(TeacherCallError::Busy {
                reason: "live_traffic".to_string(),
                retry_after: None,
            }),
        );
    }
    let (examples, report) = run_teacher_stage(&config, &backend, &entries).await;
    assert!(report.budget_exhausted);
    assert_eq!(kept(&report, KeptOriginal::BudgetExhausted), 2);
    assert_eq!(examples.len(), 2);
    assert!(
        examples
            .iter()
            .all(|example| example.source == ExampleSource::Original)
    );
    assert!(backend.calls.load(Ordering::SeqCst) < 10);
}

#[tokio::test(start_paused = true)]
async fn at_most_the_configured_rows_are_sent_one_at_a_time() {
    let config = TrainerTeacherConfig {
        max_examples_per_snapshot: 3,
        ..enabled_config()
    };
    let mut entries = (1..=6)
        .map(|id| entry(id, "prompt", Some(SHORT_ORIGINAL)))
        .collect::<Vec<_>>();
    entries[0].prompt_text = "<redacted chars=120>".to_string();
    entries[1].prompt_text = "x".repeat(config.max_prompt_chars + 1);
    let backend = Arc::new(ScriptedTeacher::default());
    let (examples, report) = run_teacher_stage(&config, backend.as_ref(), &entries).await;
    assert_eq!(examples.len(), 6);
    assert_eq!(backend.calls.load(Ordering::SeqCst), 3);
    assert_eq!(backend.max_in_flight.load(Ordering::SeqCst), 1);
    assert_eq!(report.eligible, 4);
    assert_eq!(report.not_selected, 1);
    assert_eq!(report.teacher_examples, 3);
    assert_eq!(kept(&report, KeptOriginal::Redacted), 1);
    assert_eq!(kept(&report, KeptOriginal::PromptTooLong), 1);
}

#[tokio::test(start_paused = true)]
async fn calls_are_spaced_by_the_minimum_interval() {
    let config = TrainerTeacherConfig {
        min_interval_ms: 10_000,
        ..enabled_config()
    };
    let entries = (1..=3)
        .map(|id| entry(id, "prompt", Some(SHORT_ORIGINAL)))
        .collect::<Vec<_>>();
    let backend = ScriptedTeacher::default();
    let started = Instant::now();
    let _ = run_teacher_stage(&config, &backend, &entries).await;
    // Three calls of 0.5 s each, two pauses of 10 s.
    assert!(started.elapsed() >= Duration::from_secs(20));
}
