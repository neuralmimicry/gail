//! Teacher gateway (serve role) for the trainer's distillation stage.
//!
//! The trainer worker (`trainer.teacher`, see `crate::trainer_teacher`) asks a
//! larger teacher model to answer ledger prompts. Those calls come here, to
//! `POST /v1/internal/teacher/completions`, so that the teacher model string
//! resolves through Gail's normal routing and so that Gail itself decides
//! when the teacher may run. Teacher work is strictly lower priority than
//! everything else Gail serves:
//!
//! * a call is refused (503) while any live completion is in flight: HTTP
//!   callers, the trading advisor and the other in-process users all count;
//! * a call that is running is preempted (503) the moment a live completion
//!   starts: its future is dropped, which closes the upstream HTTP request,
//!   and llama.cpp cancels a task whose client disconnects;
//! * at most `trainer.teacher.concurrency` teacher calls run at once (429);
//! * an orchestrated model (`gail-auto`) is refused: it would fan out;
//! * the call runs without learning (no ledger row, no AARNN mirror, so no
//!   training data or comparative validation can come from it) and is not
//!   counted as user traffic (request-flow, response-time and per-candidate
//!   routing metrics are skipped).
//!
//! The gateway refuses every call (403) unless `trainer.teacher.enabled` is
//! set in the serve role's own configuration, and it requires a bearer token
//! with the `teacher` scope. An invalid `trainer.teacher` section never stops
//! the serve role: it loads as a disabled teacher and the gateway answers
//! 403 `teacher_config_invalid`.

use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header::RETRY_AFTER},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::{models::CompletionResponse, orchestration::GailService};

/// Route of the teacher gateway on the serve role.
pub const ROUTE: &str = "/v1/internal/teacher/completions";
/// Token scope required to call the gateway.
pub const SCOPE: &str = "teacher";
/// Workflow label carried by every teacher request. Ledger rows with this
/// workflow are never written to a training dataset (defence in depth: the
/// gateway already keeps teacher calls out of the ledger).
pub const TEACHER_WORKFLOW: &str = "gail_teacher";
/// `source` of every teacher request.
pub const TEACHER_SOURCE: &str = "gail-teacher";

tokio::task_local! { static TEACHER_TRAFFIC: (); }

/// True inside a teacher call. Orchestration uses it to skip user-traffic
/// accounting, specialist (AARNN) stimulation and live-request signalling.
pub(crate) fn is_teacher_traffic() -> bool {
    TEACHER_TRAFFIC.try_with(|_| ()).is_ok()
}

/// Run `future` as teacher traffic: marked for orchestration and without
/// learning (no ledger capture, mirror or content audit).
pub(crate) async fn as_teacher_traffic<F: Future>(future: F) -> F::Output {
    TEACHER_TRAFFIC
        .scope((), crate::business_context::without_learning(future))
        .await
}

/// Live-versus-teacher admission state shared by every completion path of
/// one serve process.
#[derive(Debug)]
pub struct TeacherGate {
    live_in_flight: AtomicUsize,
    teacher_in_flight: AtomicUsize,
    live_epoch: watch::Sender<u64>,
}

impl Default for TeacherGate {
    fn default() -> Self {
        let (live_epoch, _) = watch::channel(0);
        Self {
            live_in_flight: AtomicUsize::new(0),
            teacher_in_flight: AtomicUsize::new(0),
            live_epoch,
        }
    }
}

/// Why a teacher call was not admitted or did not finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeacherRefusal {
    /// Live completions were in flight at admission.
    LiveTraffic { live_in_flight: usize },
    /// Every teacher slot was taken.
    SlotTaken { teacher_in_flight: usize },
}

impl TeacherGate {
    /// Mark one live (non-teacher) completion as started. Any running
    /// teacher call is preempted; new ones are refused until the returned
    /// guard is dropped.
    pub(crate) fn begin_live(self: &Arc<Self>) -> LiveRequestGuard {
        self.live_in_flight.fetch_add(1, Ordering::SeqCst);
        self.live_epoch
            .send_modify(|epoch| *epoch = epoch.wrapping_add(1));
        LiveRequestGuard { gate: self.clone() }
    }

    pub fn live_in_flight(&self) -> usize {
        self.live_in_flight.load(Ordering::SeqCst)
    }

    pub fn teacher_in_flight(&self) -> usize {
        self.teacher_in_flight.load(Ordering::SeqCst)
    }

    /// Admit one teacher call if Gail is idle and a teacher slot is free.
    pub(crate) fn admit_teacher(
        self: &Arc<Self>,
        max_concurrent: usize,
    ) -> Result<TeacherPermit, TeacherRefusal> {
        // Subscribe before the checks: a live completion that starts after
        // this point is either seen by the checks or observed as a change.
        let epoch = self.live_epoch.subscribe();
        let live = self.live_in_flight();
        if live > 0 {
            return Err(TeacherRefusal::LiveTraffic {
                live_in_flight: live,
            });
        }
        let max_concurrent = max_concurrent.max(1);
        let mut current = self.teacher_in_flight.load(Ordering::SeqCst);
        loop {
            if current >= max_concurrent {
                return Err(TeacherRefusal::SlotTaken {
                    teacher_in_flight: current,
                });
            }
            match self.teacher_in_flight.compare_exchange(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        let permit = TeacherPermit {
            gate: self.clone(),
            epoch,
        };
        let live = self.live_in_flight();
        if live > 0 {
            // Dropping the permit releases the slot again.
            return Err(TeacherRefusal::LiveTraffic {
                live_in_flight: live,
            });
        }
        Ok(permit)
    }
}

/// Held for the lifetime of one live completion.
#[derive(Debug)]
pub(crate) struct LiveRequestGuard {
    gate: Arc<TeacherGate>,
}

impl Drop for LiveRequestGuard {
    fn drop(&mut self) {
        self.gate.live_in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Held for the lifetime of one admitted teacher call.
#[derive(Debug)]
pub(crate) struct TeacherPermit {
    gate: Arc<TeacherGate>,
    epoch: watch::Receiver<u64>,
}

impl TeacherPermit {
    /// Resolves as soon as a live completion starts after admission.
    pub(crate) async fn preempted(&mut self) {
        if self.epoch.changed().await.is_err() {
            // The gate (and its sender) outlives every permit; a closed
            // channel cannot happen, but never report a false preemption.
            std::future::pending::<()>().await;
        }
    }
}

impl Drop for TeacherPermit {
    fn drop(&mut self) {
        self.gate.teacher_in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Body of a teacher call (trainer worker -> serve role).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCompletionRequest {
    /// Teacher model string, resolved like any request model.
    pub model: String,
    #[serde(default)]
    pub system: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub request_category: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
    /// Ledger row the prompt came from; used for logs only.
    #[serde(default)]
    pub ledger_id: Option<i64>,
}

/// Successful teacher answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TeacherCompletionResponse {
    /// Always true; lets the trainer refuse a body from any other route.
    pub teacher: bool,
    pub request_id: String,
    pub text: String,
    /// The model string the trainer asked for (for example `qwen-latest`).
    pub model_requested: String,
    /// Provider profile that answered.
    pub provider: String,
    /// Model Gail routed the call to.
    pub model: String,
    /// Model id reported by the serving endpoint, when it reports one.
    pub served_model: Option<String>,
    /// Serving-runtime build reported by the endpoint (llama.cpp
    /// `system_fingerprint`), when it reports one.
    pub system_fingerprint: Option<String>,
    /// `llm` for a model answer. Anything else (a degraded placeholder, an
    /// AARNN reply) is never returned as a teacher answer.
    pub final_source: String,
    pub finish_reason: Option<String>,
    pub completion_tokens: Option<u32>,
    pub latency_ms: u64,
}

/// Body of a 429/503 answer: the teacher must back off.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TeacherBusyResponse {
    pub busy: bool,
    /// `live_traffic`, `teacher_slot_taken`, `preempted` or `upstream_busy`.
    pub reason: String,
    pub live_in_flight: usize,
    pub teacher_in_flight: usize,
    pub retry_after_seconds: u64,
}

pub async fn teacher_completion(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<TeacherCompletionRequest>,
) -> Response {
    if let Err(error) = service.authorize(&headers, SCOPE) {
        return error.into_response();
    }
    let config = service.config().trainer.teacher.clone();
    if let Some(error) = config.config_error.as_deref() {
        // An invalid section is a disabled teacher: the serve role keeps
        // running and only teacher calls are refused.
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "teacher_config_invalid",
                "message": format!("the teacher is off because trainer.teacher is invalid: {error}"),
            })),
        )
            .into_response();
    }
    if !config.enabled {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "teacher_gateway_disabled",
                "message": "set trainer.teacher.enabled in the serve role configuration",
            })),
        )
            .into_response();
    }
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return bad_request("teacher prompt must not be empty");
    }
    let prompt_chars = prompt.chars().count()
        + request
            .system
            .as_deref()
            .map(|system| system.chars().count())
            .unwrap_or(0);
    if prompt_chars > config.max_prompt_chars {
        return bad_request("teacher prompt exceeds trainer.teacher.max_prompt_chars");
    }
    let max_tokens = request
        .max_tokens
        .unwrap_or(config.max_tokens)
        .clamp(16, config.max_tokens);
    let temperature = request
        .temperature
        .filter(|value| value.is_finite())
        .unwrap_or(config.temperature)
        .clamp(0.0, 2.0);
    let timeout_seconds = request
        .timeout_seconds
        .unwrap_or(config.request_timeout_seconds)
        .clamp(10, config.request_timeout_seconds);
    let completion = match crate::app::teacher_completion_request(
        &service,
        request.model.as_str(),
        request.system.clone(),
        prompt.to_string(),
        request.request_category.clone(),
        max_tokens,
        temperature,
        timeout_seconds,
    ) {
        Ok(completion) => completion,
        Err(error) => return error.into_response(),
    };
    let retry_after = config.busy_backoff_initial_ms.div_ceil(1_000).max(1);
    let gate = service.teacher_gate().clone();
    let mut permit = match gate.admit_teacher(config.concurrency) {
        Ok(permit) => permit,
        Err(refusal) => {
            let (status, reason) = match refusal {
                TeacherRefusal::LiveTraffic { .. } => {
                    (StatusCode::SERVICE_UNAVAILABLE, "live_traffic")
                }
                TeacherRefusal::SlotTaken { .. } => {
                    (StatusCode::TOO_MANY_REQUESTS, "teacher_slot_taken")
                }
            };
            return busy_response(status, reason, &gate, retry_after);
        }
    };
    tracing::info!(
        ledger_id = ?request.ledger_id,
        model = %request.model,
        max_tokens,
        timeout_seconds,
        "teacher call admitted"
    );
    // Boxed: the orchestration future is large, and nesting it in the
    // task-local scopes, the timeout and the select would otherwise be
    // copied on the handler's stack.
    let call = Box::pin(as_teacher_traffic(service.complete(completion)));
    // Leaving the select drops the losing future. When preemption wins,
    // dropping the call closes its upstream HTTP request.
    let outcome = tokio::select! {
        biased;
        _ = permit.preempted() => None,
        outcome = tokio::time::timeout(Duration::from_secs(timeout_seconds), call) => Some(outcome),
    };
    drop(permit);
    let Some(outcome) = outcome else {
        tracing::info!(ledger_id = ?request.ledger_id, "teacher call preempted by live traffic");
        return busy_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "preempted",
            &gate,
            retry_after,
        );
    };
    match outcome {
        Err(_) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json!({"error": "teacher_timeout", "timeout_seconds": timeout_seconds})),
        )
            .into_response(),
        Ok(Err(error)) => {
            let message = error.to_string();
            let response = error.into_response();
            if matches!(
                response.status(),
                StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
            ) {
                tracing::info!(error = %message, "teacher upstream is busy");
                return busy_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "upstream_busy",
                    &gate,
                    retry_after,
                );
            }
            response
        }
        Ok(Ok(response)) => {
            let body = teacher_response_body(request.model.as_str(), &response);
            if body.final_source != "llm" {
                // All candidates failed and orchestration returned its
                // degraded placeholder. That is never a teacher answer.
                let throttled = response
                    .raw
                    .as_ref()
                    .and_then(|raw| raw.get("throttled_provider_types"))
                    .and_then(Value::as_array)
                    .is_some_and(|items| !items.is_empty());
                if throttled {
                    return busy_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "upstream_busy",
                        &gate,
                        retry_after,
                    );
                }
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({
                        "error": "teacher_unavailable",
                        "final_source": body.final_source,
                    })),
                )
                    .into_response();
            }
            Json(body).into_response()
        }
    }
}

fn bad_request(message: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": "bad_request", "message": message})),
    )
        .into_response()
}

fn busy_response(
    status: StatusCode,
    reason: &str,
    gate: &TeacherGate,
    retry_after_seconds: u64,
) -> Response {
    let body = TeacherBusyResponse {
        busy: true,
        reason: reason.to_string(),
        live_in_flight: gate.live_in_flight(),
        teacher_in_flight: gate.teacher_in_flight(),
        retry_after_seconds,
    };
    let mut response = (status, Json(body)).into_response();
    if let Ok(value) = HeaderValue::from_str(retry_after_seconds.to_string().as_str()) {
        response.headers_mut().insert(RETRY_AFTER, value);
    }
    response
}

fn teacher_response_body(
    model_requested: &str,
    response: &CompletionResponse,
) -> TeacherCompletionResponse {
    let raw = response.raw.as_ref();
    let raw_string = |key: &str| {
        raw.and_then(|raw| raw.get(key))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    };
    let finish_reason = raw
        .and_then(|raw| raw.get("choices"))
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| raw_string("done_reason"))
        .or_else(|| raw_string("stop_reason"));
    TeacherCompletionResponse {
        teacher: true,
        request_id: response.request_id.clone(),
        text: response.text.clone(),
        model_requested: model_requested.to_string(),
        provider: response.provider.clone(),
        model: response.model.clone(),
        served_model: raw_string("model"),
        system_fingerprint: raw_string("system_fingerprint"),
        final_source: response
            .trace
            .as_ref()
            .map(|trace| trace.final_source.clone())
            .unwrap_or_else(|| "llm".to_string()),
        finish_reason,
        completion_tokens: response.usage.as_ref().and_then(|usage| usage.completion),
        latency_ms: response.latency_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_gate_admits_up_to_the_concurrency_cap() {
        let gate = Arc::new(TeacherGate::default());
        let first = gate.admit_teacher(1).expect("idle gate admits");
        assert_eq!(gate.teacher_in_flight(), 1);
        assert_eq!(
            gate.admit_teacher(1).unwrap_err(),
            TeacherRefusal::SlotTaken {
                teacher_in_flight: 1
            }
        );
        drop(first);
        assert_eq!(gate.teacher_in_flight(), 0);
        let _again = gate.admit_teacher(1).expect("slot released on drop");
    }

    #[test]
    fn live_traffic_refuses_teacher_admission() {
        let gate = Arc::new(TeacherGate::default());
        let live = gate.begin_live();
        assert_eq!(
            gate.admit_teacher(4).unwrap_err(),
            TeacherRefusal::LiveTraffic { live_in_flight: 1 }
        );
        assert_eq!(gate.teacher_in_flight(), 0, "a refusal holds no slot");
        drop(live);
        assert_eq!(gate.live_in_flight(), 0);
        let _permit = gate.admit_teacher(4).expect("idle again");
    }

    #[tokio::test]
    async fn a_live_request_preempts_a_running_teacher_call() {
        let gate = Arc::new(TeacherGate::default());
        let mut permit = gate.admit_teacher(1).expect("admitted");
        // No live request: the preemption future stays pending.
        assert!(
            tokio::time::timeout(Duration::from_millis(30), permit.preempted())
                .await
                .is_err()
        );
        let _live = gate.begin_live();
        tokio::time::timeout(Duration::from_secs(2), permit.preempted())
            .await
            .expect("a live request preempts the teacher");
    }

    #[tokio::test]
    async fn teacher_scope_marks_traffic_and_suppresses_learning() {
        assert!(!is_teacher_traffic());
        as_teacher_traffic(async {
            assert!(is_teacher_traffic());
            assert!(crate::business_context::learning_suppressed());
        })
        .await;
        assert!(!is_teacher_traffic());
        assert!(!crate::business_context::learning_suppressed());
    }

    #[test]
    fn response_body_carries_provenance_from_the_provider_payload() {
        let response = CompletionResponse {
            request_id: "req-1".into(),
            text: "answer".into(),
            provider: "llamacpp-qc01".into(),
            model: "qwen4:35b-a3b".into(),
            latency_ms: 1200,
            processing_time_estimate_ms: None,
            usage: Some(crate::models::TokenUsage {
                prompt: Some(10),
                completion: Some(42),
                total: Some(52),
                cached: None,
                cost: None,
            }),
            trace: None,
            raw: Some(json!({
                "model": "Qwen4-35B-A3B-Q4_K_M.gguf",
                "system_fingerprint": "b13141-759d43c1",
                "choices": [{"finish_reason": "stop"}],
            })),
            tool_calls: None,
            reasoning_content: None,
            finish_reason: None,
        };
        let body = teacher_response_body("qwen-latest", &response);
        assert!(body.teacher);
        assert_eq!(body.model_requested, "qwen-latest");
        assert_eq!(body.model, "qwen4:35b-a3b");
        assert_eq!(
            body.served_model.as_deref(),
            Some("Qwen4-35B-A3B-Q4_K_M.gguf")
        );
        assert_eq!(body.system_fingerprint.as_deref(), Some("b13141-759d43c1"));
        assert_eq!(body.finish_reason.as_deref(), Some("stop"));
        assert_eq!(body.completion_tokens, Some(42));
        assert_eq!(body.final_source, "llm");
    }

    // ------------------------------------------------ gateway end to end

    use axum::{body::to_bytes, http::Request};
    use tower::ServiceExt;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    use crate::config::{ApiTokenConfig, GailConfig, ProviderProfile};

    const TEACHER_TOKEN: &str = "teacher-secret";
    const USER_TOKEN: &str = "user-secret";
    const TEACHER_ANSWER: &str =
        "A complete teacher answer with enough detail to be a useful training target.";

    async fn llama_mock(delay: Duration) -> MockServer {
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen4-35b-a3b"}]
            })))
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(delay)
                    .set_body_json(json!({
                        "id": "chatcmpl-teacher",
                        "object": "chat.completion",
                        "model": "Qwen4-35B-A3B-Q4_K_M.gguf",
                        "system_fingerprint": "b13141-759d43c1",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": TEACHER_ANSWER},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 17, "total_tokens": 29}
                    })),
            )
            .mount(&upstream)
            .await;
        upstream
    }

    async fn gateway_service(
        teacher_enabled: bool,
        upstream: &MockServer,
        temp: &tempfile::TempDir,
    ) -> GailService {
        let mut config = GailConfig::default();
        config.trainer.teacher.enabled = teacher_enabled;
        config.trainer.teacher.request_timeout_seconds = 30;
        gateway_service_from(config, upstream, temp).await
    }

    /// A serve-role service for `config` with local storage, test tokens and
    /// one provider pointing at `upstream`.
    async fn gateway_service_from(
        mut config: GailConfig,
        upstream: &MockServer,
        temp: &tempfile::TempDir,
    ) -> GailService {
        crate::providers::ollama::reset_test_runtime_state().await;
        let root = temp.path();
        config.storage.metrics_path = root.join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path = root.join("adaptive.json").display().to_string();
        config.storage.api_issues_path = root.join("issues.json").display().to_string();
        config.storage.llm_ledger_path = root.join("ledger.jsonl").display().to_string();
        config.storage.trainer_output_path = root.join("training").display().to_string();
        config.trainer.output_root = root.join("training").display().to_string();
        config.storage.postgres_dsn = None;
        config.llm_ledger.enabled = true;
        config.security.api_tokens = vec![
            ApiTokenConfig {
                client_id: "trainer".to_string(),
                token: TEACHER_TOKEN.to_string(),
                scopes: vec![SCOPE.to_string()],
            },
            ApiTokenConfig {
                client_id: "user".to_string(),
                token: USER_TOKEN.to_string(),
                scopes: vec!["llm".to_string()],
            },
        ];
        config.providers = vec![ProviderProfile {
            name: "LlamaCppQwen4".to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen4-35b-a3b".to_string()),
            api_key: Some("llamacpp-local".to_string()),
            base_url: Some(upstream.uri()),
            ..ProviderProfile::default()
        }];
        GailService::new(config).await.expect("service")
    }

    fn teacher_request(token: &str, model: &str, prompt: &str) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri(ROUTE)
            .header("authorization", format!("Bearer {token}"))
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                json!({
                    "model": model,
                    "system": "You are Gail.",
                    "prompt": prompt,
                    "max_tokens": 256,
                    "timeout_seconds": 20,
                    "ledger_id": 42,
                })
                .to_string(),
            ))
            .unwrap()
    }

    async fn status_and_json(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test]
    async fn teacher_requests_are_marked_and_limited_to_one_candidate() {
        let upstream = llama_mock(Duration::ZERO).await;
        let temp = tempfile::tempdir().unwrap();
        let service = gateway_service(true, &upstream, &temp).await;
        let request = crate::app::teacher_completion_request(
            &service,
            "openai/qwen4-35b-a3b",
            Some("You are Gail.".to_string()),
            "prompt".to_string(),
            Some("json".to_string()),
            512,
            0.2,
            60,
        )
        .expect("explicit model resolves");
        assert_eq!(request.workflow.as_deref(), Some(TEACHER_WORKFLOW));
        assert_eq!(request.source.as_deref(), Some(TEACHER_SOURCE));
        assert_eq!(request.max_candidates, Some(1));
        assert_eq!(request.max_tokens, Some(512));
        assert_eq!(request.timeout_seconds, Some(60));
        assert_eq!(request.request_category.as_deref(), Some("json"));
        assert_eq!(request.preferred_model.as_deref(), Some("qwen4-35b-a3b"));
        for orchestrated in ["gail-auto", "auto", "aarnn/auto"] {
            assert!(
                crate::app::teacher_completion_request(
                    &service,
                    orchestrated,
                    None,
                    "prompt".to_string(),
                    None,
                    512,
                    0.2,
                    60,
                )
                .is_err(),
                "{orchestrated} fans out and is refused"
            );
        }
    }

    #[tokio::test]
    async fn gateway_is_closed_unless_enabled_and_needs_the_teacher_scope() {
        let upstream = llama_mock(Duration::ZERO).await;
        let temp = tempfile::tempdir().unwrap();
        let disabled = crate::app::build_router(gateway_service(false, &upstream, &temp).await);
        let (status, body) = status_and_json(
            disabled
                .oneshot(teacher_request(TEACHER_TOKEN, "openai/qwen4-35b-a3b", "hi"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"], "teacher_gateway_disabled");

        let temp = tempfile::tempdir().unwrap();
        let enabled = crate::app::build_router(gateway_service(true, &upstream, &temp).await);
        let response = enabled
            .oneshot(teacher_request(USER_TOKEN, "openai/qwen4-35b-a3b", "hi"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert!(
            upstream
                .received_requests()
                .await
                .unwrap_or_default()
                .iter()
                .all(|request| request.method.as_str() != "POST"),
            "a refused teacher call never reaches the model endpoint"
        );
    }

    #[tokio::test]
    async fn serve_with_an_invalid_teacher_section_loads_and_keeps_serving() {
        let upstream = llama_mock(Duration::ZERO).await;
        for (case, teacher_yaml) in [
            (
                "fan-out model",
                "  teacher:\n    enabled: true\n    model: gail-auto\n",
            ),
            (
                "unparseable section",
                "  teacher:\n    enabled: true\n    mode: relable\n    concurrency: many\n",
            ),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("gail.yaml");
            std::fs::write(&path, format!("trainer:\n{teacher_yaml}")).unwrap();
            let config = GailConfig::load(&path)
                .unwrap_or_else(|error| panic!("{case}: serve config must load: {error}"));
            assert!(!config.trainer.teacher.enabled, "{case}");
            assert!(config.trainer.teacher.config_error.is_some(), "{case}");
            let app =
                crate::app::build_router(gateway_service_from(config, &upstream, &temp).await);

            // Live traffic is served as usual.
            let (status, body) = status_and_json(
                app.clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header("authorization", format!("Bearer {USER_TOKEN}"))
                            .header("content-type", "application/json")
                            .body(axum::body::Body::from(
                                json!({
                                    "model": "openai/qwen4-35b-a3b",
                                    "messages": [{"role": "user", "content": "live-prompt-marker"}]
                                })
                                .to_string(),
                            ))
                            .unwrap(),
                    )
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{case}: {body}");
            assert!(body.to_string().contains(TEACHER_ANSWER), "{case}: {body}");

            // The teacher is off: every teacher call is refused before it
            // reaches a model.
            let (status, body) = status_and_json(
                app.oneshot(teacher_request(
                    TEACHER_TOKEN,
                    "openai/qwen4-35b-a3b",
                    "invalid-teacher-marker",
                ))
                .await
                .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{case}: {body}");
            assert_eq!(body["error"], "teacher_config_invalid", "{case}");
        }
        let upstream_bodies = upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|request| String::from_utf8_lossy(&request.body).to_string())
            .collect::<Vec<_>>();
        assert!(
            upstream_bodies
                .iter()
                .any(|body| body.contains("live-prompt-marker"))
        );
        assert!(
            !upstream_bodies
                .iter()
                .any(|body| body.contains("invalid-teacher-marker")),
            "an invalid teacher section never sends a teacher call upstream"
        );
    }

    #[tokio::test]
    async fn teacher_answers_are_not_recorded_or_counted_as_user_traffic() {
        let upstream = llama_mock(Duration::ZERO).await;
        let temp = tempfile::tempdir().unwrap();
        let service = gateway_service(true, &upstream, &temp).await;
        let app = crate::app::build_router(service.clone());

        let (status, body) = status_and_json(
            app.clone()
                .oneshot(teacher_request(
                    TEACHER_TOKEN,
                    "openai/qwen4-35b-a3b",
                    "teacher-prompt-marker",
                ))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let answer: TeacherCompletionResponse = serde_json::from_value(body).unwrap();
        assert!(answer.teacher);
        assert_eq!(answer.text, TEACHER_ANSWER);
        assert_eq!(answer.model_requested, "openai/qwen4-35b-a3b");
        assert_eq!(answer.final_source, "llm");
        assert_eq!(
            answer.served_model.as_deref(),
            Some("Qwen4-35B-A3B-Q4_K_M.gguf")
        );
        assert_eq!(
            answer.system_fingerprint.as_deref(),
            Some("b13141-759d43c1")
        );
        assert_eq!(answer.finish_reason.as_deref(), Some("stop"));
        let upstream_bodies = upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|request| String::from_utf8_lossy(&request.body).to_string())
            .collect::<Vec<_>>();
        assert!(
            upstream_bodies
                .iter()
                .any(|body| body.contains("teacher-prompt-marker")),
            "the teacher call was routed to the configured endpoint"
        );
        let metrics = service.metrics().prometheus_metrics().await;
        assert!(
            metrics.contains("gail_requests_received_total 0\n"),
            "teacher calls are not user traffic"
        );
        assert_eq!(service.teacher_gate().teacher_in_flight(), 0);
        assert_eq!(service.teacher_gate().live_in_flight(), 0);

        // An ordinary request is recorded and counted as before.
        let ordinary = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", format!("Bearer {USER_TOKEN}"))
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "openai/qwen4-35b-a3b",
                            "messages": [{"role": "user", "content": "ordinary-prompt-marker"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ordinary.status(), StatusCode::OK);
        let ledger = temp.path().join("ledger.jsonl");
        let mut contents = String::new();
        for _ in 0..100 {
            contents = tokio::fs::read_to_string(&ledger).await.unwrap_or_default();
            if contents.contains("ordinary-prompt-marker") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(contents.contains("ordinary-prompt-marker"));
        assert!(
            !contents.contains("teacher-prompt-marker") && !contents.contains(TEACHER_WORKFLOW),
            "teacher calls never enter the ledger, so never become training data"
        );
        let metrics = service.metrics().prometheus_metrics().await;
        assert!(metrics.contains("gail_requests_received_total 1\n"));
    }

    #[tokio::test]
    async fn live_traffic_refuses_teacher_calls_and_fan_out_models_are_refused() {
        let upstream = llama_mock(Duration::ZERO).await;
        let temp = tempfile::tempdir().unwrap();
        let service = gateway_service(true, &upstream, &temp).await;
        let app = crate::app::build_router(service.clone());

        let live = service.teacher_gate().begin_live();
        let response = app
            .clone()
            .oneshot(teacher_request(
                TEACHER_TOKEN,
                "openai/qwen4-35b-a3b",
                "busy",
            ))
            .await
            .unwrap();
        assert!(response.headers().get(RETRY_AFTER).is_some());
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["busy"], true);
        assert_eq!(body["reason"], "live_traffic");
        assert_eq!(body["live_in_flight"], 1);
        drop(live);

        let (status, _) = status_and_json(
            app.oneshot(teacher_request(TEACHER_TOKEN, "gail-auto", "fan out"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            upstream
                .received_requests()
                .await
                .unwrap_or_default()
                .iter()
                .all(|request| request.method.as_str() != "POST"),
            "neither refused call reached the model endpoint"
        );
    }

    #[tokio::test]
    async fn a_live_request_preempts_a_running_teacher_call_end_to_end() {
        let upstream = llama_mock(Duration::from_secs(10)).await;
        let temp = tempfile::tempdir().unwrap();
        let service = gateway_service(true, &upstream, &temp).await;
        let app = crate::app::build_router(service.clone());

        let call = tokio::spawn(app.oneshot(teacher_request(
            TEACHER_TOKEN,
            "openai/qwen4-35b-a3b",
            "slow",
        )));
        let gate = service.teacher_gate().clone();
        for _ in 0..200 {
            if gate.teacher_in_flight() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(gate.teacher_in_flight(), 1, "teacher call admitted");
        let started = std::time::Instant::now();
        let _live = gate.begin_live();
        let response = tokio::time::timeout(Duration::from_secs(5), call)
            .await
            .expect("preemption is prompt")
            .unwrap()
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["reason"], "preempted");
        assert_eq!(gate.teacher_in_flight(), 0, "the slot is released");
    }
}
