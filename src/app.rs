use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    env,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Extension, Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Multipart, Path, Query, State},
    http::{
        HeaderMap, HeaderValue, StatusCode,
        header::{CACHE_CONTROL, CONTENT_TYPE, PRAGMA},
    },
    response::{
        Html, IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use futures::stream;
use once_cell::sync::Lazy;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::signal;
use uuid::Uuid;

use crate::{
    adaptive_schema,
    alexa::AlexaRuntime,
    api_issues,
    config::ProviderProfile,
    errors::{GailError, Result},
    model_credentials::ProviderCredentials,
    models::{
        AerDecodeRequest, AerDecodeResponse, AerEncodeRequest, AerEncodeResponse, ChatExtensions,
        ChatMessage, CompletionRequest, CompletionResponse, ContentPart, HealthResponse,
        ImageUrlValue, MessageContent, NeuromorphicAnalyzeRequest, NeuromorphicPredictRequest,
        NeuromorphicPredictResponse, OpenAIChatCompletionRequest, OpenAIResponseFormat,
        OpenAIResponseRequest, ProviderCompletionRequest, SpecialistAnalysisResponse,
        TranscriptionResponse,
    },
    orchestration::GailService,
    providers::{TranscriptionInput, normalize_provider_type},
    trading::{
        config::TradingConfigOverride,
        state::{TradeAction, TradeOverride},
    },
};

#[derive(Debug, Default, Deserialize)]
pub struct StatusQuery {
    pub limit: Option<usize>,
    pub probe_engines: Option<bool>,
    pub probe_providers: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
pub struct TrainingStatusQuery {
    pub limit: Option<usize>,
}

#[derive(Clone, Debug)]
enum OpenAIResolvedRoute {
    Orchestrated {
        public_model: String,
        request_category: Option<String>,
        system_suffix: Option<String>,
    },
    Explicit {
        public_model: String,
        provider: String,
        model: Option<String>,
        profile: Option<ProviderProfile>,
        /// Route only to `profile`'s endpoint (a model-rotation family alias
        /// already chose the newest healthy generation); no configured pool.
        pinned: bool,
    },
}

#[derive(Clone, Debug, Default)]
struct OpenAIToolContext {
    tool_names: Vec<String>,
}

impl OpenAIToolContext {
    fn from_tools(tools: Option<&Value>) -> Option<Self> {
        let tool_names = tools
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(openai_tool_name)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        (!tool_names.is_empty()).then_some(Self { tool_names })
    }

    fn contains(&self, name: &str) -> bool {
        self.tool_names.iter().any(|tool| tool == name)
    }

    fn first_name(&self) -> Option<&str> {
        self.tool_names.first().map(String::as_str)
    }
}

#[derive(Clone, Debug, Default)]
struct OpenAIResponseSchemaContext {
    manager_tool_call: bool,
    structured_json: bool,
    signal_synthesis_output: bool,
}

impl OpenAIResponseSchemaContext {
    fn from_chat_request(request: &OpenAIChatCompletionRequest) -> Self {
        let mut context = String::new();
        if let Some(instructions) = request.instructions.as_deref() {
            context.push_str(instructions);
            context.push('\n');
        }
        if let Some(format) = request.response_format.as_ref()
            && let Ok(text) = serde_json::to_string(format)
        {
            context.push_str(&text);
            context.push('\n');
        }
        for message in &request.messages {
            context.push_str(&message.flattened_text());
            context.push('\n');
        }
        let signal_synthesis_output = prompt_requests_signal_synthesis_output(&context);
        let manager_tool_call =
            prompt_requests_manager_tool_call(&context) && !signal_synthesis_output;
        let structured_json = response_format_expects_json(request.response_format.as_ref())
            || signal_synthesis_output;
        Self {
            manager_tool_call,
            structured_json,
            signal_synthesis_output,
        }
    }

    fn from_response_request(request: &OpenAIResponseRequest) -> Self {
        let structured_json = response_format_expects_json(
            request.text.as_ref().and_then(|item| item.format.as_ref()),
        );
        Self {
            structured_json,
            ..Self::default()
        }
    }

    fn normalize_response_text(&self, text: &str) -> Option<String> {
        if self.manager_tool_call {
            normalize_manager_tool_call_text(text)
        } else if self.structured_json {
            normalize_json_response_text(text)
        } else {
            None
        }
    }
}

const EXECUTION_PLAN_CACHE_MAX_ENTRIES: usize = 64;
static EXECUTION_PLAN_CACHE: Lazy<Mutex<HashMap<String, Value>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

pub fn build_router(service: GailService) -> Router {
    let alexa = Arc::new(AlexaRuntime::new(
        service.config().alexa.clone(),
        alexa_asker(service.clone()),
    ));
    build_router_with_alexa(service, alexa)
}

/// Build the router with an explicit Alexa runtime (tests inject trust
/// anchors and mocked completions here).
pub fn build_router_with_alexa(service: GailService, alexa: Arc<AlexaRuntime>) -> Router {
    let governance_state = (service.clone(), service.governance().clone());
    let trading_dashboard_api = Router::new()
        .route(
            "/dashboard/trading/api/access",
            get(crate::trading_dashboard::access),
        )
        .route("/dashboard/trading/api/status", get(trading_status))
        .route("/dashboard/trading/api/logs", get(trading_logs))
        .route("/dashboard/trading/api/pause", post(trading_pause))
        .route("/dashboard/trading/api/resume", post(trading_resume))
        .route("/dashboard/trading/api/evaluate", post(trading_evaluate))
        .route_layer(axum::middleware::from_fn_with_state(
            service.clone(),
            crate::trading_dashboard::authorise,
        ));
    let trading_dashboard_assets = Router::new()
        .route("/dashboard/trading", get(crate::trading_dashboard::page))
        .route("/dashboard/trading/", get(crate::trading_dashboard::page))
        .route(
            "/dashboard/trading/assets/dashboard.js",
            get(crate::trading_dashboard::javascript),
        )
        .route(
            "/dashboard/trading/assets/dashboard.css",
            get(crate::trading_dashboard::stylesheet),
        );
    Router::new()
        .merge(trading_dashboard_api)
        .merge(trading_dashboard_assets)
        // Public: authenticated by Amazon's request signature, not a Gail token.
        .route(
            crate::alexa::ROUTE,
            post(alexa_skill)
                .layer::<_, Infallible>(Extension(alexa))
                .layer::<_, Infallible>(DefaultBodyLimit::max(crate::alexa::MAX_REQUEST_BYTES)),
        )
        .route("/v1/internal/aria/assess", post(crate::governance::assess))
        .route(
            "/v1/internal/advisors/{endpoint}/maintenance",
            get(advisor_maintenance_status).post(advisor_maintenance_request),
        )
        .route(
            "/v1/internal/aria/status",
            get(crate::governance::assessment_status),
        )
        .route(
            "/v1/internal/model-download-credential",
            get(get_model_download_credential),
        )
        .route(
            crate::teacher_gateway::ROUTE,
            post(crate::teacher_gateway::teacher_completion),
        )
        .route("/v1/status/governance", get(crate::governance::status))
        .route("/admin/model-intake", get(model_intake_dashboard))
        .route("/admin/model-intake.js", get(model_intake_javascript))
        .route("/admin/model-intake.css", get(model_intake_stylesheet))
        .route(
            "/v1/admin/model-provider-credentials",
            get(list_model_provider_credentials)
                .post(save_model_provider_credentials)
                .delete(delete_model_provider_credentials),
        )
        .route("/healthz", get(health))
        .route("/readyz", get(readiness))
        .route("/v1/models", get(openai_models))
        .route(
            crate::anthropic_messages::ROUTE,
            post(crate::anthropic_messages::messages).layer::<_, Infallible>(
                DefaultBodyLimit::max(crate::anthropic_messages::MAX_REQUEST_BYTES),
            ),
        )
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/responses", post(openai_responses))
        .route(
            "/v1/audio/transcriptions",
            post(openai_audio_transcriptions),
        )
        .route("/v1/llm/complete", post(complete))
        .route("/v1/llm/direct-complete", post(direct_complete))
        .route("/v1/llm/transcribe", post(transcribe))
        .route("/v1/neuromorphic/analyze", post(analyze_neuromorphic))
        .route("/v1/neuromorphic/predict", post(predict_neuromorphic))
        .route("/v1/mirror/speech", post(mirror_speech))
        .route("/v1/aer/encode", post(encode_aer))
        .route("/v1/aer/decode", post(decode_aer))
        .route("/v1/status/orchestration", get(orchestration_status))
        .route("/v1/status/training", get(training_status))
        .route("/v1/model-rotation", get(model_rotation_status))
        .route("/v1/model-rotation/plan", get(model_rotation_plan))
        .route("/v1/model-rotation/gate", get(model_rotation_gate))
        .route("/v1/model-rotation/status", post(model_rotation_report))
        .route(
            "/v1/model-rotation/lease",
            post(model_rotation_lease).delete(model_rotation_lease_release),
        )
        .route("/v1/status/api-schema", get(adaptive_api_schema_status))
        .route("/v1/status/api-issues", get(api_issues_status))
        .route("/v1/elm/status", get(elm_status))
        .route("/v1/numerical/predict", post(crate::numerical::predict))
        .route(
            "/v1/business/briefings",
            post(crate::business_context::briefing),
        )
        .route("/v1/elm/models", get(elm_models))
        .route("/v1/elm/models/{model_id}/evaluations", get(elm_evaluation))
        .route("/metrics", get(prometheus_metrics))
        // Trading bridge endpoints
        .route("/v1/trading/status", get(trading_status))
        .route("/v1/trading/maker-grid", get(trading_maker_grid))
        .route("/v1/trading/portfolio", get(trading_portfolio))
        .route("/v1/trading/positions", get(trading_positions))
        .route("/v1/trading/history", get(trading_history))
        .route("/v1/trading/logs", get(trading_logs))
        .route("/v1/trading/api-schema", get(trading_api_schema))
        .route("/v1/trading/exchanges", get(trading_exchanges))
        .route("/v1/trading/currencies", get(trading_currencies))
        .route(
            "/v1/trading/config",
            get(trading_get_config).post(trading_set_config),
        )
        .route("/v1/trading/pause", post(trading_pause))
        .route("/v1/trading/resume", post(trading_resume))
        .route("/v1/trading/override", post(trading_override))
        .route("/v1/trading/evaluate", post(trading_evaluate))
        .route(
            "/v1/trading/backtest",
            get(trading_backtest_result).post(trading_run_backtest),
        )
        .layer(axum::middleware::from_fn_with_state(
            governance_state,
            crate::governance::guard,
        ))
        .with_state(service)
}

async fn alexa_skill(
    Extension(alexa): Extension<Arc<AlexaRuntime>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    alexa.handle(&headers, &body).await
}

/// Route spoken questions through the same orchestrated path as
/// `/v1/chat/completions` with `model: gail-auto`. `GailService::complete`
/// applies Aria governance and ledger auditing, attributed to `alexa`.
pub(crate) fn alexa_asker(service: GailService) -> crate::alexa::Asker {
    let max_tokens = service.config().alexa.max_answer_tokens;
    Arc::new(move |messages: Vec<ChatMessage>| {
        let service = service.clone();
        Box::pin(async move {
            let request = OpenAIChatCompletionRequest {
                model: "gail-auto".to_string(),
                messages,
                instructions: None,
                max_tokens: Some(max_tokens),
                temperature: None,
                stream: Some(false),
                response_format: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                reasoning: None,
                reasoning_effort: None,
                chat_template_kwargs: None,
                prompt_cache_key: None,
                workflow: None,
                role: None,
                provider: None,
                api_key: None,
                access_token: None,
                base_url: None,
                include_configured: None,
                selection_mode: None,
                max_candidates: None,
                request_category: None,
                metadata: None,
            };
            dispatch_openai_chat_completion(&service, request, Some(crate::alexa::CLIENT_ID))
                .await
                .map(|(_, response)| response.text)
                .map_err(|error| {
                    tracing::warn!(error = %error, client_id = crate::alexa::CLIENT_ID, "Alexa completion failed");
                    crate::alexa::AskError::from_gail(&error)
                })
        })
    })
}

async fn elm_status(State(service): State<GailService>, headers: HeaderMap) -> Response {
    let auth = match service.authorize(&headers, "status") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    Json(service.elm_status_value(service.personal_data_principal(&auth))).into_response()
}

async fn elm_models(State(service): State<GailService>, headers: HeaderMap) -> Response {
    let auth = match service.authorize(&headers, "status") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    Json(service.elm_models_value(service.personal_data_principal(&auth))).into_response()
}

async fn elm_evaluation(
    State(service): State<GailService>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Response {
    let auth = match service.authorize(&headers, "status") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    match service.elm_evaluation_value(model_id.as_str(), service.personal_data_principal(&auth)) {
        Some(value) => Json(value).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "model evaluation not found" })),
        )
            .into_response(),
    }
}

const MODEL_INTAKE_HTML: &str = include_str!("../web/model-intake.html");
const MODEL_INTAKE_JS: &str = include_str!("../web/model-intake.js");
const MODEL_INTAKE_CSS: &str = include_str!("../web/model-intake.css");

#[derive(Default, Deserialize)]
struct ModelCredentialWriteRequest {
    provider: String,
    username: Option<String>,
    password: Option<String>,
    token: Option<String>,
}

impl Drop for ModelCredentialWriteRequest {
    fn drop(&mut self) {
        use zeroize::Zeroize;

        if let Some(value) = &mut self.username {
            value.zeroize();
        }
        if let Some(value) = &mut self.password {
            value.zeroize();
        }
        if let Some(value) = &mut self.token {
            value.zeroize();
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct ModelCredentialProviderQuery {
    provider: String,
}

async fn model_intake_dashboard() -> Response {
    let mut response = Html(MODEL_INTAKE_HTML).into_response();
    set_model_intake_security_headers(&mut response, "text/html; charset=utf-8");
    response
}

async fn model_intake_javascript() -> Response {
    let mut response = MODEL_INTAKE_JS.into_response();
    set_model_intake_security_headers(&mut response, "text/javascript; charset=utf-8");
    response
}

async fn model_intake_stylesheet() -> Response {
    let mut response = MODEL_INTAKE_CSS.into_response();
    set_model_intake_security_headers(&mut response, "text/css; charset=utf-8");
    response
}

async fn list_model_provider_credentials(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = service.authorize(&headers, "model-admin") {
        return openai_error_response(error);
    }
    let Some(vault) = service.model_credential_vault() else {
        return model_credential_store_unavailable();
    };
    match vault.list().await {
        Ok(providers) => no_store_json(Json(json!({ "providers": providers }))),
        Err(_) => model_credential_store_unavailable(),
    }
}

async fn save_model_provider_credentials(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(mut request): Json<ModelCredentialWriteRequest>,
) -> Response {
    let auth = match service.authorize(&headers, "model-admin") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    let Some(vault) = service.model_credential_vault() else {
        return model_credential_store_unavailable();
    };
    if request.provider.len() > 64
        || request
            .username
            .as_deref()
            .is_some_and(|value| value.len() > 1024)
        || request
            .password
            .as_deref()
            .is_some_and(|value| value.len() > 8192)
        || request
            .token
            .as_deref()
            .is_some_and(|value| value.len() > 8192)
    {
        return no_store_json((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "credential fields exceed their maximum length" })),
        ));
    }
    let provider = request.provider.trim().to_ascii_lowercase();
    if !valid_model_provider_id(provider.as_str()) {
        return no_store_json((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": "provider identifier must contain letters, digits, '-' or '_'" }),
            ),
        ));
    }
    let credentials = ProviderCredentials {
        username: request.username.take(),
        password: request.password.take(),
        token: request.token.take(),
    };
    if !credentials.has_any_value() {
        return no_store_json((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "at least one provider credential is required" })),
        ));
    }
    match vault.put(provider.clone(), credentials).await {
        Ok(()) => {
            tracing::info!(
                provider = %provider,
                client_id = ?auth.client_id,
                action = "credential_saved",
                "model-provider credential updated"
            );
            no_store_json(Json(json!({
                "provider": provider,
                "credential_present": true,
                "secret_returned": false
            })))
        }
        Err(_) => model_credential_store_unavailable(),
    }
}

async fn delete_model_provider_credentials(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<ModelCredentialProviderQuery>,
) -> Response {
    let auth = match service.authorize(&headers, "model-admin") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    let Some(vault) = service.model_credential_vault() else {
        return model_credential_store_unavailable();
    };
    let provider = query.provider.trim().to_ascii_lowercase();
    if !valid_model_provider_id(provider.as_str()) {
        return no_store_json((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": "provider identifier must contain letters, digits, '-' or '_'" }),
            ),
        ));
    }
    match vault.delete(provider.clone()).await {
        Ok(removed) => {
            if removed {
                tracing::info!(
                    provider = %provider,
                    client_id = ?auth.client_id,
                    action = "credential_revoked",
                    "model-provider credential revoked"
                );
            }
            no_store_json(Json(json!({ "provider": provider, "removed": removed })))
        }
        Err(_) => model_credential_store_unavailable(),
    }
}

/// Delivers only the Hugging Face access token to the authorised Slurm
/// downloader. The endpoint is deliberately separate from the model-admin
/// dashboard API so a Slurm client cannot list, replace or revoke credentials.
async fn get_model_download_credential(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Response {
    let auth = match service.authorize(&headers, "model-download") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    let Some(vault) = service.model_credential_vault() else {
        return model_credential_store_unavailable();
    };
    match vault.get("huggingface".to_string()).await {
        Ok(credentials) => {
            let access_token = credentials
                .as_ref()
                .and_then(|credentials| credentials.token.as_deref())
                .map(str::trim)
                .filter(|token| !token.is_empty());
            tracing::info!(
                client_id = ?auth.client_id,
                provider = "huggingface",
                credential_present = access_token.is_some(),
                action = "model_download_credential_read",
                "authorised model downloader checked provider credential"
            );
            no_store_json(Json(json!({
                "provider": "huggingface",
                "credential_present": access_token.is_some(),
                "access_token": access_token
            })))
        }
        Err(_) => model_credential_store_unavailable(),
    }
}

fn valid_model_provider_id(provider: &str) -> bool {
    !provider.is_empty()
        && provider.len() <= 64
        && provider
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"-_".contains(&byte))
}

fn model_credential_store_unavailable() -> Response {
    no_store_json((
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({
            "error": "model-provider credential intake is not configured for this installation"
        })),
    ))
}

fn no_store_json(body: impl IntoResponse) -> Response {
    let mut response = body.into_response();
    response.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-store, max-age=0"),
    );
    response
        .headers_mut()
        .insert(PRAGMA, HeaderValue::from_static("no-cache"));
    response
}

fn set_model_intake_security_headers(response: &mut Response, content_type: &'static str) {
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-store, max-age=0"),
    );
    headers.insert(PRAGMA, HeaderValue::from_static("no-cache"));
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    headers.insert(
        "content-security-policy",
        HeaderValue::from_static(
            "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        ),
    );
}

async fn health(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Result<Json<HealthResponse>> {
    if !service.can_access_health_unauthenticated() {
        let _ = service.authorize(&headers, "health")?;
    }
    Ok(Json(service.health().await))
}

async fn readiness(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if !service.can_access_health_unauthenticated()
        && let Err(error) = service.authorize(&headers, "health")
    {
        return error.into_response();
    }
    let readiness = service.readiness().await;
    let status = if readiness.ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(readiness)).into_response()
}

async fn openai_models(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Err(error) = service.authorize(&headers, "llm") {
        return openai_error_response(error);
    }
    Json(json!({
        "object": "list",
        "data": openai_model_cards(&service),
    }))
    .into_response()
}

async fn openai_chat_completions(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(mut request): Json<OpenAIChatCompletionRequest>,
) -> Response {
    let auth = match service.authorize(&headers, "llm") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    if request.prompt_cache_key.is_none() {
        request.prompt_cache_key = session_header(&headers);
    }
    let stream_response = request.stream.unwrap_or(false);
    let tool_context = OpenAIToolContext::from_tools(request.tools.as_ref());
    let response_schema_context = OpenAIResponseSchemaContext::from_chat_request(&request);
    let request_for_fallback = request.clone();
    match dispatch_openai_chat_completion(&service, request, auth.client_id.as_deref()).await {
        Ok((public_model, mut response)) => {
            if tool_context.is_none()
                && let Some(normalized) =
                    response_schema_context.normalize_response_text(response.text.as_str())
            {
                response.text = normalized;
            }
            maybe_cache_execution_plan_from_chat_success(&request_for_fallback, &response);
            if stream_response {
                openai_chat_completion_stream(public_model, response).into_response()
            } else {
                Json(openai_chat_completion_body(
                    &public_model,
                    &response,
                    tool_context.as_ref(),
                ))
                .into_response()
            }
        }
        Err(error) => {
            if let Some((public_model, fallback)) = degraded_chat_completion_for_upstream_error(
                &request_for_fallback,
                &response_schema_context,
                tool_context.as_ref(),
                &error,
            ) {
                if stream_response {
                    openai_chat_completion_stream(public_model, fallback).into_response()
                } else {
                    Json(openai_chat_completion_body(
                        &public_model,
                        &fallback,
                        tool_context.as_ref(),
                    ))
                    .into_response()
                }
            } else {
                openai_error_response(error)
            }
        }
    }
}

async fn openai_responses(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<OpenAIResponseRequest>,
) -> Response {
    let auth = match service.authorize(&headers, "llm") {
        Ok(auth) => auth,
        Err(error) => return openai_error_response(error),
    };
    let stream_response = request.stream.unwrap_or(false);
    let request_for_fallback = request.clone();
    let response_schema_context = OpenAIResponseSchemaContext::from_response_request(&request);
    match dispatch_openai_responses(&service, request, auth.client_id.as_deref()).await {
        Ok((public_model, mut response)) => {
            if let Some(normalized) =
                response_schema_context.normalize_response_text(response.text.as_str())
            {
                response.text = normalized;
            }
            maybe_cache_execution_plan_from_responses_success(&request_for_fallback, &response);
            if stream_response {
                openai_responses_stream(public_model, response).into_response()
            } else {
                Json(openai_responses_body(&public_model, &response)).into_response()
            }
        }
        Err(error) => {
            if let Some((public_model, fallback)) =
                degraded_responses_completion_for_upstream_error(&request_for_fallback, &error)
            {
                if stream_response {
                    openai_responses_stream(public_model, fallback).into_response()
                } else {
                    Json(openai_responses_body(&public_model, &fallback)).into_response()
                }
            } else {
                openai_error_response(error)
            }
        }
    }
}

async fn openai_audio_transcriptions(
    State(service): State<GailService>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if let Err(error) = service.authorize(&headers, "llm") {
        return openai_error_response(error);
    }

    let mut requested_model = Some("whisper-1".to_string());
    let mut explicit_provider = None;
    let mut api_key = None;
    let mut access_token = None;
    let mut base_url = None;
    let mut timeout_seconds = None;
    let mut file_name = None;
    let mut mime_type = None;
    let mut file_bytes = None;

    while let Some(field) = match multipart.next_field().await {
        Ok(field) => field,
        Err(error) => return openai_error_response(GailError::Multipart(error.to_string())),
    } {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                file_name = field.file_name().map(ToOwned::to_owned);
                mime_type = field.content_type().map(ToOwned::to_owned);
                match field.bytes().await {
                    Ok(bytes) => file_bytes = Some(bytes.to_vec()),
                    Err(error) => {
                        return openai_error_response(GailError::Multipart(error.to_string()));
                    }
                }
            }
            "model" => match field.text().await {
                Ok(value) => requested_model = Some(value),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            "provider" => match field.text().await {
                Ok(value) => explicit_provider = Some(value),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            "api_key" => match field.text().await {
                Ok(value) => api_key = Some(value),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            "access_token" => match field.text().await {
                Ok(value) => access_token = Some(value),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            "base_url" => match field.text().await {
                Ok(value) => base_url = Some(value),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            "timeout_seconds" => match field.text().await {
                Ok(value) => timeout_seconds = value.trim().parse::<u64>().ok(),
                Err(error) => {
                    return openai_error_response(GailError::Multipart(error.to_string()));
                }
            },
            _ => {
                let _ = field.text().await;
            }
        }
    }

    let Some(requested_model) = requested_model
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
    else {
        return openai_error_response(GailError::bad_request(
            "OpenAI transcription requests require `model`",
        ));
    };

    let input = TranscriptionInput {
        filename: file_name.unwrap_or_else(|| "upload.bin".to_string()),
        mime_type,
        bytes: match file_bytes {
            Some(bytes) => bytes,
            None => {
                return openai_error_response(GailError::bad_request(
                    "multipart field `file` is required",
                ));
            }
        },
        timeout_seconds,
    };

    let route = match resolve_openai_route(&service, &requested_model, explicit_provider.as_deref())
    {
        Ok(route) => route,
        Err(error) => return openai_error_response(error),
    };

    let OpenAIResolvedRoute::Explicit {
        public_model,
        provider,
        model,
        profile,
        ..
    } = route
    else {
        return openai_error_response(GailError::bad_request(
            "audio transcription requests require a provider-backed model such as `whisper-1`, `openai/whisper-1`, or `gemini/gemini-2.5-flash`",
        ));
    };

    let profile_credentials = profile_credentials_follow(base_url.as_deref(), profile.as_ref());
    match service
        .transcribe(
            provider,
            model.or_else(|| profile.as_ref().and_then(|item| item.model.clone())),
            api_key.or_else(|| {
                profile_credentials
                    .then(|| profile.as_ref().and_then(|item| item.api_key.clone()))
                    .flatten()
            }),
            access_token.or_else(|| {
                profile_credentials
                    .then(|| profile.as_ref().and_then(|item| item.access_token.clone()))
                    .flatten()
            }),
            base_url.or_else(|| profile.as_ref().and_then(|item| item.base_url.clone())),
            input,
        )
        .await
    {
        Ok(response) => Json(json!({
            "text": response.text,
            "model": public_model,
            "gail": {
                "provider": response.provider,
                "resolved_model": response.model,
                "request_id": response.request_id,
                "latency_ms": response.latency_ms,
            }
        }))
        .into_response(),
        Err(error) => openai_error_response(error),
    }
}

async fn complete(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(mut request): Json<CompletionRequest>,
) -> Result<Json<CompletionResponse>> {
    let auth = service.authorize(&headers, "llm")?;
    request.source = auth.client_id;
    Ok(Json(service.complete(request).await?))
}

async fn direct_complete(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(mut request): Json<ProviderCompletionRequest>,
) -> Result<Json<CompletionResponse>> {
    let auth = service.authorize(&headers, "llm")?;
    request.source = auth.client_id;
    Ok(Json(service.direct_complete(request).await?))
}

async fn transcribe(
    State(service): State<GailService>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Json<TranscriptionResponse>> {
    let _ = service.authorize(&headers, "llm")?;
    let mut provider = None;
    let mut model = None;
    let mut api_key = None;
    let mut access_token = None;
    let mut base_url = None;
    let mut timeout_seconds = None;
    let mut file_name = None;
    let mut mime_type = None;
    let mut file_bytes = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| GailError::Multipart(error.to_string()))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                file_name = field.file_name().map(ToOwned::to_owned);
                mime_type = field.content_type().map(ToOwned::to_owned);
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|error| GailError::Multipart(error.to_string()))?;
                file_bytes = Some(bytes.to_vec());
            }
            "provider" => {
                provider = Some(
                    field
                        .text()
                        .await
                        .map_err(|error| GailError::Multipart(error.to_string()))?,
                )
            }
            "model" => {
                model = Some(
                    field
                        .text()
                        .await
                        .map_err(|error| GailError::Multipart(error.to_string()))?,
                )
            }
            "api_key" => {
                api_key = Some(
                    field
                        .text()
                        .await
                        .map_err(|error| GailError::Multipart(error.to_string()))?,
                )
            }
            "access_token" => {
                access_token = Some(
                    field
                        .text()
                        .await
                        .map_err(|error| GailError::Multipart(error.to_string()))?,
                )
            }
            "base_url" => {
                base_url = Some(
                    field
                        .text()
                        .await
                        .map_err(|error| GailError::Multipart(error.to_string()))?,
                )
            }
            "timeout_seconds" => {
                let raw = field
                    .text()
                    .await
                    .map_err(|error| GailError::Multipart(error.to_string()))?;
                timeout_seconds = raw.trim().parse::<u64>().ok();
            }
            _ => {
                let _ = field.text().await;
            }
        }
    }

    let provider = provider.unwrap_or_else(|| "openai".to_string());
    let input = TranscriptionInput {
        filename: file_name.unwrap_or_else(|| "upload.bin".to_string()),
        mime_type,
        bytes: file_bytes
            .ok_or_else(|| GailError::bad_request("multipart field `file` is required"))?,
        timeout_seconds,
    };
    Ok(Json(
        service
            .transcribe(provider, model, api_key, access_token, base_url, input)
            .await?,
    ))
}

/// nmstt -> AARNN speech mirroring: auditory band spikes paired with text.
async fn mirror_speech(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(pair): Json<crate::aarnn_bridge::SpeechMirrorPair>,
) -> Response {
    if let Err(err) = service.authorize(&headers, "llm") {
        return err.into_response();
    }
    if let Err(message) = pair.validate() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": message }))).into_response();
    }
    let pair_id = pair.pair_id.clone();
    let events: usize = pair.frames.iter().map(Vec::len).sum();
    if service.mirror_speech_background(pair) {
        (
            StatusCode::ACCEPTED,
            Json(json!({ "accepted": true, "pair_id": pair_id, "events": events })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "accepted": false, "error": "aarnn bridge unavailable or busy" })),
        )
            .into_response()
    }
}

async fn analyze_neuromorphic(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<NeuromorphicAnalyzeRequest>,
) -> Result<Json<SpecialistAnalysisResponse>> {
    let _ = service.authorize(&headers, "neuromorphic")?;
    Ok(Json(service.analyze_neuromorphic(request).await?))
}

async fn predict_neuromorphic(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<NeuromorphicPredictRequest>,
) -> Result<Json<NeuromorphicPredictResponse>> {
    let _ = service.authorize(&headers, "neuromorphic")?;
    Ok(Json(service.predict_neuromorphic(request).await?))
}

async fn encode_aer(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<AerEncodeRequest>,
) -> Result<Json<AerEncodeResponse>> {
    let _ = service.authorize(&headers, "aer")?;
    Ok(Json(service.encode_aer(request)?))
}

async fn decode_aer(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<AerDecodeRequest>,
) -> Result<Json<AerDecodeResponse>> {
    let _ = service.authorize(&headers, "aer")?;
    Ok(Json(service.decode_aer(request)?))
}

async fn orchestration_status(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<StatusQuery>,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    Ok(Json(
        service
            .orchestration_status_value(
                query.limit.unwrap_or(20),
                query.probe_engines.unwrap_or(false),
                query.probe_providers.unwrap_or(false),
            )
            .await,
    ))
}

async fn training_status(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<TrainingStatusQuery>,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    Ok(Json(
        service
            .metrics()
            .training_status_snapshot(
                std::path::Path::new(service.config().trainer.output_root.as_str()),
                query.limit.unwrap_or(10),
            )
            .await,
    ))
}

#[derive(Debug, Deserialize)]
struct ModelRotationGateQuery {
    host: String,
}

fn model_rotation_disabled() -> GailError {
    GailError::not_found("model rotation is not enabled on this Gail")
}

/// Rotation status: catalog, plan, endpoint observations and host reports.
async fn model_rotation_status(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    Ok(Json(runtime.status_value()))
}

/// The current plan (the contract `gail --role model-rotator` reads).
async fn model_rotation_plan(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    let plan = runtime
        .state()
        .plan
        .or_else(|| runtime.replan_and_publish())
        .ok_or_else(|| GailError::not_found("no model rotation plan yet"))?;
    Ok(Json(serde_json::to_value(plan)?))
}

/// An executor's status report: host facts, canary, eval and failures. The
/// planner uses fresh reports instead of the configured capacities. Needs a
/// token that lists the `model_rotation` scope itself (not `*`, not
/// unscoped) with client id `model-rotator-<host>`, and reports only for
/// that host.
async fn model_rotation_report(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(status): Json<crate::model_rotation::executor::HostStatus>,
) -> Result<Json<Value>> {
    let auth = service.authorize_explicit(&headers, "model_rotation")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    // The lease file is read and written under a file lock: off the async
    // workers.
    let blocking = runtime.clone();
    let host = tokio::task::spawn_blocking(move || {
        blocking.accept_status(auth.client_id.as_deref(), status)
    })
    .await
    .map_err(|error| GailError::Io(std::io::Error::other(error)))?
    .map_err(GailError::bad_request)?;
    let plan = runtime.replan_and_publish();
    Ok(Json(json!({
        "stored": true,
        "host": host,
        "plan_id": plan.map(|plan| plan.plan_id),
    })))
}

#[derive(Debug, Deserialize)]
struct ModelRotationLeaseRequest {
    host: String,
    #[serde(default)]
    purpose: String,
}

/// Take or renew the rotation lease for a canary, swap or incumbent eval
/// (same token rules as the status report). `granted: false` names the
/// holders.
async fn model_rotation_lease(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(request): Json<ModelRotationLeaseRequest>,
) -> Result<Json<Value>> {
    let auth = service.authorize_explicit(&headers, "model_rotation")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    let runtime = runtime.clone();
    let decision = tokio::task::spawn_blocking(move || {
        runtime.acquire_lease(auth.client_id.as_deref(), &request.host, &request.purpose)
    })
    .await
    .map_err(|error| GailError::Io(std::io::Error::other(error)))?
    .map_err(GailError::bad_request)?;
    Ok(Json(serde_json::to_value(decision)?))
}

async fn model_rotation_lease_release(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<ModelRotationGateQuery>,
) -> Result<Json<Value>> {
    let auth = service.authorize_explicit(&headers, "model_rotation")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    let runtime = runtime.clone();
    let host = query.host.clone();
    let released = tokio::task::spawn_blocking(move || {
        runtime.release_lease(auth.client_id.as_deref(), &host)
    })
    .await
    .map_err(|error| GailError::Io(std::io::Error::other(error)))?
    .map_err(GailError::bad_request)?;
    Ok(Json(
        json!({"released": released, "host": query.host.trim()}),
    ))
}

/// May this host's endpoint restart now? Idle (no Gail request in flight or
/// waiting on its profile) and covered by a healthy peer of its tier.
async fn model_rotation_gate(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<ModelRotationGateQuery>,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    let runtime = service
        .model_rotation()
        .ok_or_else(model_rotation_disabled)?;
    let endpoint = runtime
        .config()
        .endpoints
        .iter()
        .find(|endpoint| endpoint.host.eq_ignore_ascii_case(query.host.trim()))
        .cloned();
    let in_flight = match endpoint
        .as_ref()
        .and_then(|endpoint| runtime.profile_for(endpoint))
    {
        Some(profile) => service.profile_in_flight(profile).await,
        None => 0,
    };
    Ok(Json(serde_json::to_value(
        runtime.gate(query.host.trim(), in_flight),
    )?))
}

async fn adaptive_api_schema_status(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    Ok(Json(json!({
        "adaptive_api_schema": adaptive_schema::snapshot().await,
    })))
}

async fn api_issues_status(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Result<Json<Value>> {
    let _ = service.authorize(&headers, "status")?;
    Ok(Json(json!({
        "api_issues": api_issues::snapshot().await,
    })))
}

async fn prometheus_metrics(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if !service.can_access_metrics_unauthenticated()
        && let Err(error) = service.authorize(&headers, "status")
    {
        return error.into_response();
    }
    let mut rendered = api_issues::prometheus_metrics().await;
    rendered.push_str(&service.provider_prometheus_metrics().await);
    rendered.push_str(&service.advisor_maintenance().prometheus());
    if let Some(runtime) = service.model_rotation() {
        rendered.push_str(&runtime.prometheus());
    }
    if let Some(bridge) = service.trading_bridge() {
        rendered.push_str(&crate::trading::research_block::prometheus_metrics());
        rendered.push_str(&crate::trading::second_round::prometheus_metrics());
        // Bounded wait: a scrape must never queue behind a long trading-state
        // holder. A contended scrape omits the overlay series once.
        if let Ok(state) =
            tokio::time::timeout(std::time::Duration::from_millis(250), bridge.state.0.lock()).await
        {
            rendered.push_str(&crate::trading::regime_overlay::prometheus_metrics(
                &state,
                &bridge.config,
            ));
        }
        if let Ok(grid) = tokio::time::timeout(
            std::time::Duration::from_millis(250),
            bridge.maker_grid.lock(),
        )
        .await
        {
            rendered.push_str(&crate::trading::maker_grid::prometheus_metrics(
                &grid,
                &bridge.config,
            ));
        }
    }
    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], rendered).into_response()
}

// ---------------------------------------------------------------------------
// Trading bridge HTTP handlers
// ---------------------------------------------------------------------------

/// Helper: require the `trading` scope and return an error response if missing.
fn require_trading_scope(service: &GailService, headers: &HeaderMap) -> Option<Response> {
    match service.authorize(headers, "trading") {
        Ok(_) => None,
        Err(err) => Some(err.into_response()),
    }
}

/// Helper: require `trading` scope AND verify the client_id is in admin_client_ids.
fn require_trading_admin(service: &GailService, headers: &HeaderMap) -> Option<Response> {
    match service.authorize(headers, "trading") {
        Ok(ctx) => {
            let admin_ids = &service.config().trading.admin_client_ids;
            if admin_ids.is_empty() {
                return None; // no admin restriction configured
            }
            let client_id = ctx.client_id.as_deref().unwrap_or("");
            if admin_ids.iter().any(|id| id == client_id) {
                None
            } else {
                Some(GailError::unauthorized().into_response())
            }
        }
        Err(err) => Some(err.into_response()),
    }
}

/// Helper: return a 503 when the trading bridge is disabled/not configured.
fn trading_unavailable() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": "trading bridge is not enabled or configured" })),
    )
        .into_response()
}

fn trading_dashboard_operator(
    identity: Option<Extension<crate::trading_dashboard::DashboardAccess>>,
) -> String {
    identity
        .map(|Extension(access)| format!(" by {}", access.user))
        .unwrap_or_default()
}

pub(crate) async fn trading_status(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            // Taken before the state lock, as the execution path does.
            let elm_fingerprint = service.trading_elm_fingerprint();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|elapsed| elapsed.as_secs_f64())
                .unwrap_or(0.0);
            let state = bridge.state.0.lock().await;
            let snapshot = state.status_snapshot(bridge.is_enabled());
            let mut response = json!(snapshot);
            response["decision_policy"] =
                crate::trading::decision::DecisionEngine::policy_status(&state, &bridge.config);
            response["decision_policy"]["live_execution_effective"] =
                crate::trading::live_execution_status(
                    &state,
                    &bridge.config,
                    elm_fingerprint.as_deref(),
                    now,
                );
            response["regime_overlay"] =
                crate::trading::regime_overlay::status_json(&state, &bridge.config);
            response["risk_gate"] = state.risk_gate.status_json(&bridge.config.risk_gate);
            response["evidence"] = state.evidence.status_json();
            response["bgb_fee_float"] =
                crate::trading::bgb_float::status_json(&state.bgb_float, &bridge.config);
            drop(state);
            // The grid trial has its own lock; a status read never waits on a
            // cycle in progress for long.
            response["maker_grid"] = match tokio::time::timeout(
                std::time::Duration::from_millis(250),
                bridge.maker_grid.lock(),
            )
            .await
            {
                Ok(grid) => crate::trading::maker_grid::summary_json(&grid, &bridge.config),
                Err(_) => json!({ "busy": true }),
            };
            response["advisor_maintenance"] =
                crate::advisor_maintenance::status_all(&service).await;
            Json(response).into_response()
        }
    }
}

fn advisor_maintenance_refusal(status: StatusCode, code: &str, message: String) -> Response {
    (
        status,
        Json(json!({"error": {"type": "advisor_maintenance", "code": code, "message": message}})),
    )
        .into_response()
}

/// The configured name of an allow-listed endpoint, or the 403 to return.
/// A maintenance token acts only on the endpoints `advisor_maintenance.
/// allowed_endpoints` names; every refusal is logged.
fn advisor_maintenance_endpoint(
    service: &GailService,
    endpoint: &str,
    client_id: Option<&str>,
) -> std::result::Result<String, Response> {
    match service.advisor_maintenance().allowed_endpoint(endpoint) {
        Some(name)
            if service
                .advisor_maintenance()
                .endpoint_profile(&name)
                .is_some() =>
        {
            Ok(name)
        }
        Some(name) => Err(advisor_maintenance_refusal(
            StatusCode::NOT_FOUND,
            "endpoint_not_configured",
            format!("{name} is allow-listed but no provider profile has that name"),
        )),
        None => {
            tracing::warn!(
                endpoint = %endpoint.chars().take(80).collect::<String>(),
                client_id = ?client_id,
                "advisor maintenance: refused a request for an endpoint outside the allow-list"
            );
            Err(advisor_maintenance_refusal(
                StatusCode::FORBIDDEN,
                "endpoint_not_allowed",
                "this endpoint is not in advisor_maintenance.allowed_endpoints".to_string(),
            ))
        }
    }
}

/// `GET /v1/internal/advisors/{endpoint}/maintenance`: the maintenance token
/// (allow-listed endpoints only) or a `status` token.
async fn advisor_maintenance_status(
    State(service): State<GailService>,
    Path(endpoint): Path<String>,
    headers: HeaderMap,
) -> Response {
    let client_id = match service.authorize_explicit(&headers, crate::advisor_maintenance::SCOPE) {
        Ok(auth) => auth.client_id,
        Err(_) => match service.authorize(&headers, "status") {
            Ok(auth) => auth.client_id,
            Err(error) => return error.into_response(),
        },
    };
    let name = match advisor_maintenance_endpoint(&service, &endpoint, client_id.as_deref()) {
        Ok(name) => name,
        Err(response) => return response,
    };
    Json(crate::advisor_maintenance::status_json(&service, &name).await).into_response()
}

/// `POST /v1/internal/advisors/{endpoint}/maintenance`: begin, extend or end
/// a window. Needs a token that lists the `advisor_maintenance` scope itself.
async fn advisor_maintenance_request(
    State(service): State<GailService>,
    Path(endpoint): Path<String>,
    headers: HeaderMap,
    Json(request): Json<crate::advisor_maintenance::MaintenanceRequest>,
) -> Response {
    use crate::advisor_maintenance::RequestError;
    let auth = match service.authorize_explicit(&headers, crate::advisor_maintenance::SCOPE) {
        Ok(auth) => auth,
        Err(error) => return error.into_response(),
    };
    let name = match advisor_maintenance_endpoint(&service, &endpoint, auth.client_id.as_deref()) {
        Ok(name) => name,
        Err(response) => return response,
    };
    let registry = service.advisor_maintenance().clone();
    if !registry.is_enabled() {
        return advisor_maintenance_refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "storage_unavailable",
            "advisor maintenance needs storage.postgres_dsn".to_string(),
        );
    }
    let action = request.action.trim().to_ascii_lowercase();
    let result = match action.as_str() {
        "begin" => {
            let admission = crate::advisor_maintenance::admission_for(&service, &name).await;
            registry
                .begin(&name, &request, auth.client_id.as_deref(), admission)
                .await
        }
        "extend" => registry.extend(&name, &request).await,
        "end" => registry.end(&name, &request).await,
        other => {
            return advisor_maintenance_refusal(
                StatusCode::BAD_REQUEST,
                "unknown_action",
                format!(
                    "action `{}` is not begin, extend or end",
                    other.chars().take(32).collect::<String>()
                ),
            );
        }
    };
    match result {
        Ok(window) => {
            let mut status = crate::advisor_maintenance::status_json(&service, &name).await;
            if action == "begin" {
                // `begin` answers {admit, reason, checks} for this request
                // (200 either way: a refusal is a decision, not an error).
                status["admit"] = json!(window.admission.admit);
                status["reason"] = json!(window.admission.reason);
                status["checks"] = window.admission.checks.clone();
                status["window_id"] = json!(window.window_id);
            }
            Json(status).into_response()
        }
        Err(RequestError::BadRequest(message)) => {
            advisor_maintenance_refusal(StatusCode::BAD_REQUEST, "bad_request", message)
        }
        Err(RequestError::Conflict(window)) => advisor_maintenance_refusal(
            StatusCode::CONFLICT,
            "window_conflict",
            format!(
                "{} already has window {} ({})",
                window.endpoint,
                window.window_id,
                window.state.as_str()
            ),
        ),
        Err(RequestError::NotActive(latest)) => advisor_maintenance_refusal(
            StatusCode::CONFLICT,
            "no_active_window",
            match latest {
                Some(window) => format!(
                    "no active window; the last one ({}) is {}",
                    window.window_id,
                    window.state.as_str()
                ),
                None => "no active window".to_string(),
            },
        ),
        Err(RequestError::Store(message)) => {
            tracing::warn!(error = %message, "advisor maintenance: store error");
            advisor_maintenance_refusal(
                StatusCode::SERVICE_UNAVAILABLE,
                "storage_error",
                "the maintenance state could not be stored; retry".to_string(),
            )
        }
    }
}

/// The maker-grid trial: status plus its recent paper and live round trips.
async fn trading_maker_grid(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let grid = bridge.maker_grid.lock().await;
            Json(crate::trading::maker_grid::detail_json(
                &grid,
                &bridge.config,
            ))
            .into_response()
        }
    }
}

async fn trading_portfolio(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            Json(json!({ "portfolio": state.current_portfolio })).into_response()
        }
    }
}

async fn trading_positions(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            Json(json!({ "positions": state.open_positions })).into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
struct HistoryQuery {
    limit: Option<usize>,
}

async fn trading_history(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<HistoryQuery>,
) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let limit = query.limit.unwrap_or(50).min(500);
            let state = bridge.state.0.lock().await;
            // OctoBot is the execution venue and retains fills from before Gail
            // took ownership. Gail imports that complete ledger at startup and
            // periodically, then appends its own fills to the same durable
            // history. The bounded response is only a presentation limit.
            Json(json!({
                "trades": state.trade_history.iter().rev().take(limit).collect::<Vec<_>>(),
                "total": state.trade_history.len(),
                "gail_trade_count": state.trade_count,
                "source": "gail_unified_octobot_trade_history",
                "execution_authority": "gail",
                "venue": "octobot",
                "includes_pre_gail_octobot_history": true
            }))
            .into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct LogsQuery {
    limit: Option<usize>,
}

pub(crate) async fn trading_logs(
    State(service): State<GailService>,
    headers: HeaderMap,
    Query(query): Query<LogsQuery>,
) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let limit = query.limit.unwrap_or(100).min(1000);
            let state = bridge.state.0.lock().await;
            let logs: Vec<_> = state.activity_log.iter().rev().take(limit).collect();
            Json(json!({ "logs": logs })).into_response()
        }
    }
}

async fn trading_api_schema(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let octobot_schema = {
                let state = bridge.state.0.lock().await;
                state.api_schema.clone()
            };
            let global_registry = adaptive_schema::snapshot().await;
            Json(json!({
                "api": "octobot",
                "api_schema": octobot_schema,
                "global_registry": global_registry,
            }))
            .into_response()
        }
    }
}

async fn trading_exchanges(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            Json(json!({ "exchanges": state.available_exchanges })).into_response()
        }
    }
}

async fn trading_currencies(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            let currencies: Vec<String> = state
                .available_exchanges
                .iter()
                .flat_map(|e| e.symbols.iter().cloned())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();
            Json(json!({ "currencies": currencies })).into_response()
        }
    }
}

async fn trading_get_config(State(service): State<GailService>, headers: HeaderMap) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            // Return effective non-secret config. Internal config contains
            // upstream credentials and must never be serialized directly.
            let mut payload = json!({
                "config": *bridge.config,
                "overrides": state.config_overrides,
                "enabled": bridge.is_enabled()
            });
            crate::redaction::redact_sensitive_json(&mut payload);
            Json(payload).into_response()
        }
    }
}

async fn trading_set_config(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(mut overrides): Json<TradingConfigOverride>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    if let Err(error) = overrides.validate() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "message": "config override refused; nothing was changed",
                "error": error
            })),
        )
            .into_response();
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            {
                let mut state = bridge.state.0.lock().await;
                let previous_exclusions = state
                    .config_overrides
                    .as_ref()
                    .and_then(|current| current.regime_overlay_excluded_assets.clone());
                if previous_exclusions != overrides.regime_overlay_excluded_assets {
                    state.log(
                        "info",
                        "regime_overlay",
                        match &overrides.regime_overlay_excluded_assets {
                            Some(excluded) => format!(
                                "Regime overlay excluded assets set via API: [{}]",
                                excluded.join(", ")
                            ),
                            None => "Regime overlay excluded-assets override cleared via API; \
                                     the configured list applies"
                                .to_string(),
                        },
                        json!({
                            "previous": previous_exclusions,
                            "current": overrides.regime_overlay_excluded_assets,
                        }),
                    );
                }
                state.set_config_overrides(
                    Some(overrides),
                    crate::trading::setting_overrides::OverrideSource::Operator,
                );
                state.log_info("config", "Runtime config overrides updated via API");
            }
            if let Err(error) = bridge
                .state
                .persist_checked(&std::path::PathBuf::from(&bridge.config.data_path))
                .await
            {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "ok": false,
                        "message": "config override was not durably persisted",
                        "error": error
                    })),
                )
                    .into_response();
            }
            Json(json!({ "ok": true, "message": "config overrides applied and persisted" }))
                .into_response()
        }
    }
}

pub(crate) async fn trading_pause(
    State(service): State<GailService>,
    headers: HeaderMap,
    identity: Option<Extension<crate::trading_dashboard::DashboardAccess>>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    let operator = trading_dashboard_operator(identity);
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            {
                let mut state = bridge.state.0.lock().await;
                state.paused = true;
                state.log_info(
                    "control",
                    format!("Trading bridge PAUSED via API{operator}"),
                );
            }
            if let Err(error) = bridge
                .state
                .persist_checked(&std::path::PathBuf::from(&bridge.config.data_path))
                .await
            {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "message": "pause was not durably persisted", "error": error })),
                )
                    .into_response();
            }
            Json(json!({ "ok": true, "paused": true })).into_response()
        }
    }
}

pub(crate) async fn trading_resume(
    State(service): State<GailService>,
    headers: HeaderMap,
    identity: Option<Extension<crate::trading_dashboard::DashboardAccess>>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    let operator = trading_dashboard_operator(identity);
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            // Resuming is also the operator's acknowledgement of a fail-safe
            // start after an unreadable state file (GAIL-G06).
            let acknowledged_restore_failure = {
                let mut state = bridge.state.0.lock().await;
                state.paused = false;
                state.log_info(
                    "control",
                    format!("Trading bridge RESUMED via API{operator}"),
                );
                state.acknowledge_state_restore_failure()
            };
            if let Err(error) = bridge
                .state
                .persist_checked(&std::path::PathBuf::from(&bridge.config.data_path))
                .await
            {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "message": "resume was not durably persisted", "error": error })),
                )
                    .into_response();
            }
            if let Some(failure) = acknowledged_restore_failure.as_ref() {
                api_issues::observe_state_restore_resolved(
                    "trading",
                    &failure.state_path,
                    &format!("Operator resumed trading{operator} after a fail-safe state restore"),
                )
                .await;
            }
            Json(json!({
                "ok": true,
                "paused": false,
                "acknowledged_state_restore_failure": acknowledged_restore_failure,
            }))
            .into_response()
        }
    }
}

async fn trading_override(
    State(service): State<GailService>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    let auth_ctx = match service.authorize(&headers, "trading") {
        Ok(ctx) => ctx,
        Err(err) => return err.into_response(),
    };
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let action_str = body.get("action").and_then(Value::as_str).unwrap_or("hold");
            let action = match action_str {
                "buy" => TradeAction::Buy,
                "sell" => TradeAction::Sell,
                "strong_buy" => TradeAction::StrongBuy,
                "strong_sell" => TradeAction::StrongSell,
                "cancel" => TradeAction::Cancel,
                _ => TradeAction::Hold,
            };
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            let override_req = TradeOverride {
                action,
                exchange: body
                    .get("exchange")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                symbol: body
                    .get("symbol")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                amount_usd: body.get("amount_usd").and_then(Value::as_f64),
                reason: body
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                issued_at: now,
                issued_by: auth_ctx.client_id.unwrap_or_else(|| "unknown".to_string()),
            };
            {
                let mut state = bridge.state.0.lock().await;
                state.pending_override = Some(override_req);
                state.log_info("control", format!("Trade override set: {action_str}"));
            }
            if let Err(error) = bridge
                .state
                .persist_checked(&std::path::PathBuf::from(&bridge.config.data_path))
                .await
            {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "message": "override was not durably persisted", "error": error })),
                )
                    .into_response();
            }
            Json(json!({ "ok": true, "message": "override queued and persisted for next evaluation" }))
                .into_response()
        }
    }
}

pub(crate) async fn trading_evaluate(
    State(service): State<GailService>,
    headers: HeaderMap,
    identity: Option<Extension<crate::trading_dashboard::DashboardAccess>>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    let operator = trading_dashboard_operator(identity);
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let requested = bridge.request_evaluation();
            let mut state = bridge.state.0.lock().await;
            state.log_info(
                "control",
                format!("Trading evaluation requested via API{operator}; accepted={requested}"),
            );
            let snapshot = state.status_snapshot(bridge.is_enabled());
            Json(json!({
                "ok": requested,
                "message": if requested {
                    "evaluation requested"
                } else {
                    "evaluation request queue is full"
                },
                "status": snapshot
            }))
            .into_response()
        }
    }
}

/// GET /v1/trading/backtest — return the most recent backtest summary and history.
async fn trading_backtest_result(
    State(service): State<GailService>,
    headers: HeaderMap,
) -> Response {
    if let Some(err_resp) = require_trading_scope(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let state = bridge.state.0.lock().await;
            Json(json!({
                "last_backtest": state.last_backtest,
                "backtest_history": state.backtest_history,
                "backtesting_enabled": bridge.config.backtesting_enabled,
                "backtest_interval_seconds": bridge.config.backtest_interval_seconds,
                "backtest_profitability_threshold": bridge.config.backtest_profitability_threshold,
                "backtest_backend": if bridge.config.uses_native_backtest() { "gail_native" } else { "octobot_compatibility" },
                "backtest_in_progress": state.backtest_in_progress,
                "backtest_queued": bridge.backtest_is_queued(),
                "native_validation": state.last_native_quant_backtest.as_ref().map(|report| json!({
                    "frames": report.frames,
                    "walk_forward_folds": report.walk_forward_folds.len(),
                    "promotion_qualified": report.promotion_qualified,
                    "selected_parameter_id": report.selected_parameter_id,
                    "out_of_sample_statistics": report.out_of_sample_statistics,
                    "rejection_reasons": report.rejection_reasons,
                })),
            }))
            .into_response()
        }
    }
}

/// POST /v1/trading/backtest — trigger an immediate backtesting run (admin only).
///
/// Optional JSON body: `{"files": [...], "start_timestamp": ms, "end_timestamp": ms}`
/// OctoBot file/time overrides apply only in compatibility mode. Native replay
/// uses Gail's configured datalake and policy; default/empty fields are accepted.
async fn trading_run_backtest(
    State(service): State<GailService>,
    headers: HeaderMap,
    body: Option<Json<serde_json::Value>>,
) -> Response {
    if let Some(err_resp) = require_trading_admin(&service, &headers) {
        return err_resp;
    }
    match service.trading_bridge() {
        None => trading_unavailable(),
        Some(bridge) => {
            let config = bridge.config.clone();
            let state = bridge.state.clone();
            if config.uses_native_backtest() {
                if !config.backtesting_enabled {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"ok":false,"error":"backtesting_disabled"})),
                    )
                        .into_response();
                }
                if body.as_ref().is_some_and(|Json(value)| {
                    value.as_object().is_none_or(|fields| {
                        fields.iter().any(|(key, value)| match key.as_str() {
                            "files" => value.as_array().is_none_or(|files| !files.is_empty()),
                            "start_timestamp" | "end_timestamp" => !value.is_null(),
                            "enable_logs" => value != &Value::Bool(false),
                            _ => true,
                        })
                    })
                }) {
                    return (StatusCode::BAD_REQUEST, Json(json!({
                        "ok":false,"error":"native_replay_uses_configured_datalake",
                        "message":"Gail-native replay does not accept OctoBot file or time overrides"
                    }))).into_response();
                }
                if state.0.lock().await.backtest_in_progress {
                    return Json(json!({"ok":false,"backtest_backend":"gail_native","message":"a backtest is already running"})).into_response();
                }
                let queued = bridge.request_backtest();
                return Json(json!({
                    "ok":queued,"backtest_backend":"gail_native","queued":queued,
                    "message":if queued {"configured native replay queued; poll /v1/trading/backtest"} else {"scheduler is busy or a native replay is already queued"}
                })).into_response();
            }
            {
                let mut current = state.0.lock().await;
                if current.backtest_in_progress {
                    return Json(json!({
                        "ok": false,
                        "message": "a backtest is already running; poll /v1/trading/backtest"
                    }))
                    .into_response();
                }
                current.backtest_in_progress = true;
            }
            // Run the backtest in a background task so the HTTP response is immediate.
            tokio::spawn(async move {
                use crate::trading::backtest::BacktestEngine;
                use crate::trading::octobot::{BacktestStartRequest as OctoReq, OctobotClient};
                let engine = BacktestEngine::new(
                    OctobotClient::new(
                        &config.octobot_base_url,
                        config.octobot_password.as_deref(),
                        config.octobot_timeout_seconds,
                    ),
                    config.backtest_profitability_threshold,
                );
                let summary = if let Some(Json(val)) = body {
                    let octo_req: OctoReq = serde_json::from_value(val).unwrap_or_default();
                    if octo_req.files.is_empty() {
                        engine.run_with_config(&config).await
                    } else {
                        engine.run(&octo_req).await
                    }
                } else {
                    engine.run_with_config(&config).await
                };
                let should_pause = config.backtest_pause_on_failure
                    && summary.assessment
                        == crate::trading::backtest::ApproachAssessment::Unprofitable;
                let mut s = state.0.lock().await;
                s.record_backtest(summary);
                if should_pause {
                    s.paused = true;
                }
            });
            Json(json!({
                "ok": true,
                "message": "backtesting run started in background; poll /v1/trading/backtest for results"
            }))
            .into_response()
        }
    }
}

async fn dispatch_openai_chat_completion(
    service: &GailService,
    request: OpenAIChatCompletionRequest,
    source: Option<&str>,
) -> Result<(String, CompletionResponse)> {
    let explicit_request_provider_override = explicit_request_has_provider_override(
        request.api_key.as_deref(),
        request.access_token.as_deref(),
        request.base_url.as_deref(),
    );
    let route = resolve_openai_route_sized(
        service,
        &request.model,
        request.provider.as_deref(),
        Some(estimated_prompt_tokens(
            &request.messages,
            request.instructions.as_deref(),
        )),
    )?;
    let public_model = match &route {
        OpenAIResolvedRoute::Orchestrated { public_model, .. }
        | OpenAIResolvedRoute::Explicit { public_model, .. } => public_model.clone(),
    };
    let extensions = openai_chat_extensions(&request);
    let reasoning_effort = request
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.clone())
        .or_else(|| request.reasoning_effort.clone());
    let (system_from_messages, messages) = split_system_messages(request.messages);
    let request_category = route_request_category(&route, request.request_category);
    let role = role_for_request(request.role, request_category.as_deref());
    let system = combine_text_segments(vec![
        system_from_messages,
        request.instructions,
        response_format_system_hint(request.response_format.as_ref()),
        tool_call_system_hint(request.tools.as_ref()),
        route_system_suffix(&route),
    ]);

    let mut completion_request = build_completion_request(
        route.clone(),
        request.workflow.clone(),
        role.clone(),
        request_category.clone(),
        messages.clone(),
        system.clone(),
        request.max_tokens,
        request.temperature,
        reasoning_effort.clone(),
        request.include_configured,
        request.selection_mode,
        request.max_candidates,
        request.api_key.clone(),
        request.access_token.clone(),
        request.base_url.clone(),
        source.map(str::to_string),
        request.metadata.as_ref().and_then(metadata_request_profile),
    );
    completion_request.extensions = extensions.clone();
    if let Some(profile) = route_named_profile(&route, request.provider.as_deref()) {
        service.check_named_provider_workload(&completion_request, profile)?;
    }
    let response = match route {
        OpenAIResolvedRoute::Orchestrated { .. } => service.complete(completion_request).await?,
        OpenAIResolvedRoute::Explicit {
            provider,
            model,
            profile,
            ..
        } if explicit_request_provider_override => {
            let mut direct_request = build_direct_provider_request(
                provider,
                model,
                profile,
                request.workflow,
                role,
                request_category,
                messages,
                system,
                request.max_tokens,
                request.temperature,
                reasoning_effort,
                request.api_key,
                request.access_token,
                request.base_url,
                source.map(str::to_string),
                request.metadata.as_ref().and_then(metadata_request_profile),
            );
            direct_request.extensions = extensions;
            service.direct_complete(direct_request).await?
        }
        OpenAIResolvedRoute::Explicit { .. } => service.complete(completion_request).await?,
    };
    Ok((public_model, response))
}

async fn dispatch_openai_responses(
    service: &GailService,
    request: OpenAIResponseRequest,
    source: Option<&str>,
) -> Result<(String, CompletionResponse)> {
    let explicit_request_provider_override = explicit_request_has_provider_override(
        request.api_key.as_deref(),
        request.access_token.as_deref(),
        request.base_url.as_deref(),
    );
    let route = resolve_openai_route(service, &request.model, request.provider.as_deref())?;
    let public_model = match &route {
        OpenAIResolvedRoute::Orchestrated { public_model, .. }
        | OpenAIResolvedRoute::Explicit { public_model, .. } => public_model.clone(),
    };
    let (system_from_input, messages) = openai_response_input_to_messages(&request.input)?;
    let request_category = route_request_category(&route, request.request_category);
    let role = role_for_request(request.role, request_category.as_deref());
    let system = combine_text_segments(vec![
        request.instructions,
        system_from_input,
        response_format_system_hint(request.text.as_ref().and_then(|item| item.format.as_ref())),
        route_system_suffix(&route),
    ]);

    let completion_request = build_completion_request(
        route.clone(),
        request.workflow.clone(),
        role.clone(),
        request_category.clone(),
        messages.clone(),
        system.clone(),
        request.max_output_tokens,
        request.temperature,
        request
            .reasoning
            .clone()
            .and_then(|reasoning| reasoning.effort),
        request.include_configured,
        request.selection_mode,
        request.max_candidates,
        request.api_key.clone(),
        request.access_token.clone(),
        request.base_url.clone(),
        source.map(str::to_string),
        request.metadata.as_ref().and_then(metadata_request_profile),
    );
    if let Some(profile) = route_named_profile(&route, request.provider.as_deref()) {
        service.check_named_provider_workload(&completion_request, profile)?;
    }
    let response = match route {
        OpenAIResolvedRoute::Orchestrated { .. } => service.complete(completion_request).await?,
        OpenAIResolvedRoute::Explicit {
            provider,
            model,
            profile,
            ..
        } if explicit_request_provider_override => {
            let direct_request = build_direct_provider_request(
                provider,
                model,
                profile,
                request.workflow,
                role,
                request_category,
                messages,
                system,
                request.max_output_tokens,
                request.temperature,
                request.reasoning.and_then(|reasoning| reasoning.effort),
                request.api_key,
                request.access_token,
                request.base_url,
                source.map(str::to_string),
                request.metadata.as_ref().and_then(metadata_request_profile),
            );
            service.direct_complete(direct_request).await?
        }
        OpenAIResolvedRoute::Explicit { .. } => service.complete(completion_request).await?,
    };
    Ok((public_model, response))
}

#[allow(clippy::too_many_arguments)]
fn build_direct_provider_request(
    provider: String,
    model: Option<String>,
    profile: Option<ProviderProfile>,
    workflow: Option<String>,
    role: Option<String>,
    request_category: Option<String>,
    messages: Vec<ChatMessage>,
    system: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning_effort: Option<String>,
    api_key: Option<String>,
    access_token: Option<String>,
    base_url: Option<String>,
    source: Option<String>,
    request_profile: Option<String>,
) -> ProviderCompletionRequest {
    let profile_credentials = profile_credentials_follow(base_url.as_deref(), profile.as_ref());
    ProviderCompletionRequest {
        provider,
        model: model.or_else(|| profile.as_ref().and_then(|item| item.model.clone())),
        api_key: api_key.or_else(|| {
            profile_credentials
                .then(|| profile.as_ref().and_then(|item| item.api_key.clone()))
                .flatten()
        }),
        access_token: access_token.or_else(|| {
            profile_credentials
                .then(|| profile.as_ref().and_then(|item| item.access_token.clone()))
                .flatten()
        }),
        base_url: base_url.or_else(|| profile.as_ref().and_then(|item| item.base_url.clone())),
        messages,
        system,
        max_tokens,
        temperature,
        timeout_seconds: None,
        reasoning_effort,
        request_category,
        workflow,
        role,
        min_model_size_b: None,
        strict_no_downgrade: None,
        source,
        request_profile,
        extensions: ChatExtensions::default(),
    }
}

/// Whether a resolved profile's own credentials may be attached to a
/// request (GAIL-G01).
///
/// They may when the caller named no endpoint, or named exactly that
/// profile's endpoint. When the caller named a different endpoint, it gets
/// only the caller's own credentials. Gail separately admits or refuses the
/// endpoint itself (see `crate::request_endpoints`).
fn profile_credentials_follow(
    caller_base_url: Option<&str>,
    profile: Option<&ProviderProfile>,
) -> bool {
    let Some(requested) = caller_base_url
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return true;
    };
    profile
        .and_then(|item| item.base_url.as_deref())
        .is_some_and(|configured| crate::request_endpoints::same_endpoint(requested, configured))
}

/// The configured profile a request named itself through the `provider`
/// hint (for example `LlamaCppN1SDP`), as opposed to a provider type such
/// as `openai`. Such a request is refused when the profile's `workloads`
/// exclude it, rather than served by a different endpoint.
fn route_named_profile<'a>(
    route: &'a OpenAIResolvedRoute,
    provider_hint: Option<&str>,
) -> Option<&'a ProviderProfile> {
    let OpenAIResolvedRoute::Explicit {
        profile: Some(profile),
        ..
    } = route
    else {
        return None;
    };
    let hint = provider_hint
        .map(str::trim)
        .filter(|value| !value.is_empty())?;
    (hint.eq_ignore_ascii_case(profile.name.trim())
        && !is_supported_provider(hint.to_ascii_lowercase().as_str()))
    .then_some(profile)
}

fn explicit_request_has_provider_override(
    api_key: Option<&str>,
    access_token: Option<&str>,
    base_url: Option<&str>,
) -> bool {
    api_key
        .map(str::trim)
        .is_some_and(|value| !value.is_empty())
        || access_token
            .map(str::trim)
            .is_some_and(|value| !value.is_empty())
        || base_url
            .map(str::trim)
            .is_some_and(|value| !value.is_empty())
}

/// Completion request for one teacher call (`crate::teacher_gateway`).
///
/// The model string resolves exactly as on `/v1/chat/completions`, so a
/// model-rotation family alias (`qwen-latest`) follows the newest healthy
/// generation. An orchestrated route (`gail-auto`, specialist aliases) is
/// refused: it fans out to several candidates, and teacher load must stay
/// one call on one endpoint. `max_candidates` is 1 for the same reason.
#[allow(clippy::too_many_arguments)]
pub(crate) fn teacher_completion_request(
    service: &GailService,
    model: &str,
    system: Option<String>,
    prompt: String,
    request_category: Option<String>,
    max_tokens: u32,
    temperature: f32,
    timeout_seconds: u64,
) -> Result<CompletionRequest> {
    let route = resolve_openai_route(service, model, None)?;
    if matches!(route, OpenAIResolvedRoute::Orchestrated { .. }) {
        return Err(GailError::bad_request(format!(
            "teacher model `{model}` resolves to orchestrated routing, which fans out; name one model or alias"
        )));
    }
    let mut request = build_completion_request(
        route,
        Some(crate::teacher_gateway::TEACHER_WORKFLOW.to_string()),
        None,
        request_category,
        vec![ChatMessage {
            role: "user".to_string(),
            content: MessageContent::Text(prompt),
            ..Default::default()
        }],
        system.filter(|value| !value.trim().is_empty()),
        Some(max_tokens),
        Some(temperature),
        None,
        None,
        None,
        Some(1),
        None,
        None,
        None,
        Some(crate::teacher_gateway::TEACHER_SOURCE.to_string()),
        None,
    );
    request.timeout_seconds = Some(timeout_seconds);
    Ok(request)
}

fn build_completion_request(
    route: OpenAIResolvedRoute,
    workflow: Option<String>,
    role: Option<String>,
    request_category: Option<String>,
    messages: Vec<ChatMessage>,
    system: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning_effort: Option<String>,
    include_configured: Option<bool>,
    selection_mode: Option<crate::models::SelectionMode>,
    max_candidates: Option<usize>,
    api_key: Option<String>,
    access_token: Option<String>,
    base_url: Option<String>,
    source: Option<String>,
    request_profile: Option<String>,
) -> CompletionRequest {
    match route {
        OpenAIResolvedRoute::Orchestrated { .. } => CompletionRequest {
            request_id: None,
            workflow,
            role,
            preferred_provider: None,
            preferred_model: None,
            preferred_api_key: None,
            preferred_access_token: None,
            fallback_provider: None,
            fallback_model: None,
            fallback_api_key: None,
            fallback_access_token: None,
            base_url,
            include_configured,
            selection_mode,
            max_candidates,
            messages,
            system,
            max_tokens,
            temperature,
            timeout_seconds: None,
            reasoning_effort,
            request_category,
            source,
            request_profile,
            extensions: ChatExtensions::default(),
        },
        OpenAIResolvedRoute::Explicit {
            provider,
            model,
            profile,
            pinned,
            ..
        } => {
            let profile_model_compatible = pinned
                || model.as_deref().is_none_or(|requested| {
                    profile.as_ref().is_some_and(|item| {
                        item.model
                            .as_deref()
                            .is_some_and(|configured| configured.eq_ignore_ascii_case(requested))
                    })
                });
            let explicit_provider_override = explicit_request_has_provider_override(
                api_key.as_deref(),
                access_token.as_deref(),
                base_url.as_deref(),
            );
            // A profile endpoint is an implicit routing detail, not a caller
            // override.  Leave it to the configured endpoint pool so an
            // explicit model request cannot probe whichever profile happens
            // to be returned first (for example an inactive trained replica).
            let profile_credentials =
                profile_credentials_follow(base_url.as_deref(), profile.as_ref());
            CompletionRequest {
                request_id: None,
                workflow,
                role,
                preferred_provider: Some(provider),
                preferred_model: model
                    .or_else(|| profile.as_ref().and_then(|item| item.model.clone())),
                preferred_api_key: api_key.or_else(|| {
                    profile_credentials
                        .then(|| profile.as_ref().and_then(|item| item.api_key.clone()))
                        .flatten()
                }),
                preferred_access_token: access_token.or_else(|| {
                    profile_credentials
                        .then(|| profile.as_ref().and_then(|item| item.access_token.clone()))
                        .flatten()
                }),
                fallback_provider: None,
                fallback_model: None,
                fallback_api_key: None,
                fallback_access_token: None,
                base_url: base_url.or_else(|| {
                    profile_model_compatible
                        .then(|| profile.as_ref().and_then(|item| item.base_url.clone()))
                        .flatten()
                }),
                include_configured: if explicit_provider_override || pinned {
                    Some(false)
                } else {
                    Some(include_configured.unwrap_or(true))
                },
                selection_mode: if explicit_provider_override {
                    selection_mode
                } else {
                    Some(selection_mode.unwrap_or(crate::models::SelectionMode::Fastest))
                },
                max_candidates: if explicit_provider_override || pinned {
                    Some(1)
                } else {
                    Some(max_candidates.unwrap_or(2).max(1))
                },
                messages,
                system,
                max_tokens,
                temperature,
                timeout_seconds: None,
                reasoning_effort,
                request_category,
                source,
                request_profile,
                extensions: ChatExtensions::default(),
            }
        }
    }
}

fn metadata_request_profile(metadata: &Value) -> Option<String> {
    ["request_profile", "profile", "request_type", "kind"]
        .iter()
        .find_map(|key| metadata.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn resolve_openai_route(
    service: &GailService,
    requested_model: &str,
    explicit_provider: Option<&str>,
) -> Result<OpenAIResolvedRoute> {
    resolve_openai_route_sized(service, requested_model, explicit_provider, None)
}

/// Rough prompt size in tokens (four characters a token), for routing
/// prefill-heavy requests away from endpoints with slow prompts.
fn estimated_prompt_tokens(messages: &[ChatMessage], instructions: Option<&str>) -> u64 {
    let chars = serde_json::to_string(messages)
        .map(|text| text.len())
        .unwrap_or_default()
        + instructions.map(str::len).unwrap_or_default();
    (chars / 4) as u64
}

/// As [`resolve_openai_route`], with the prompt size steering family-alias
/// routing.
fn resolve_openai_route_sized(
    service: &GailService,
    requested_model: &str,
    explicit_provider: Option<&str>,
    prompt_tokens: Option<u64>,
) -> Result<OpenAIResolvedRoute> {
    let model = requested_model.trim();
    if model.is_empty() {
        return Err(GailError::bad_request(
            "OpenAI requests require a non-empty `model`",
        ));
    }

    let lowered = model.to_ascii_lowercase();
    if is_gail_auto_model(&lowered) {
        return Ok(OpenAIResolvedRoute::Orchestrated {
            public_model: "gail-auto".to_string(),
            request_category: None,
            system_suffix: None,
        });
    }
    // Family aliases (`qwen-latest`, `qwen`): the newest healthy generation
    // that model rotation has observed, falling back to older generations.
    // Explicit names keep their existing routes.
    if let Some(runtime) = service.model_rotation()
        && runtime.config().family_for_alias(&lowered).is_some()
    {
        if let Some((profile, served)) = runtime.resolve_alias_for(&lowered, prompt_tokens) {
            tracing::debug!(
                alias = %model,
                profile = %profile.name,
                served = %served,
                "model rotation alias resolved"
            );
            let served_model = Some(served).filter(|value| !value.is_empty());
            return Ok(OpenAIResolvedRoute::Explicit {
                public_model: model.to_string(),
                provider: normalize_provider_type(profile.provider_type.as_str()),
                model: served_model.or_else(|| profile.model.clone()),
                profile: Some(profile),
                pinned: true,
            });
        }
        return Err(GailError::bad_request(format!(
            "no healthy endpoint currently serves model family alias `{model}`"
        )));
    }
    if is_generic_specialist_alias(&lowered) {
        return Ok(OpenAIResolvedRoute::Orchestrated {
            public_model: model.to_string(),
            request_category: Some("neuromorphic".to_string()),
            system_suffix: Some("Use Gail's neuromorphic specialist context where it materially improves the answer.".to_string()),
        });
    }

    // Refiner and older OpenAI-compatible clients can retain a historical
    // local model name after the estate has moved to a different model pool.
    // Treat an unavailable Qwen/local model as an orchestration request when
    // no explicit endpoint was supplied. This preserves the public model name
    // for tracing while letting Gail select a live, qualified local provider.
    if env_flag("GAIL_FALLBACK_UNAVAILABLE_LOCAL_MODELS", false)
        && is_local_model_name(&lowered)
        && find_profile_for_model(service, model).is_none()
    {
        return Ok(OpenAIResolvedRoute::Orchestrated {
            public_model: model.to_string(),
            request_category: None,
            system_suffix: None,
        });
    }

    if let Some((prefix, routed_model)) = split_routed_model(model) {
        if matches!(prefix.as_str(), "gail" | "gateway") {
            if is_gail_auto_model(&routed_model.to_ascii_lowercase()) {
                return Ok(OpenAIResolvedRoute::Orchestrated {
                    public_model: "gail-auto".to_string(),
                    request_category: None,
                    system_suffix: None,
                });
            }
            return Err(GailError::bad_request(format!(
                "unsupported Gail model route `{model}`. Use `gail-auto` or `provider/model`"
            )));
        }
        if is_specialist_prefix(prefix.as_str()) {
            return Ok(OpenAIResolvedRoute::Orchestrated {
                public_model: format!("{}/{}", prefix, routed_model),
                request_category: Some(format!("neuromorphic {routed_model}")),
                system_suffix: Some(specialist_system_suffix(&routed_model)),
            });
        }
        let profile = select_provider_profile(service, prefix.as_str(), Some(&routed_model));
        let provider = profile
            .as_ref()
            .map(|item| normalize_provider_type(item.provider_type.as_str()))
            .unwrap_or_else(|| normalize_provider_type(prefix.as_str()));
        return Ok(OpenAIResolvedRoute::Explicit {
            public_model: model.to_string(),
            provider,
            model: (!routed_model.eq_ignore_ascii_case("default")).then_some(routed_model),
            profile,
            pinned: false,
        });
    }

    if let Some(provider_hint) = explicit_provider.filter(|value| !value.trim().is_empty()) {
        let normalized = provider_hint.trim().to_ascii_lowercase();
        if is_specialist_prefix(normalized.as_str()) {
            return Ok(OpenAIResolvedRoute::Orchestrated {
                public_model: model.to_string(),
                request_category: Some(format!("neuromorphic {model}")),
                system_suffix: Some(specialist_system_suffix(model)),
            });
        }
        let profile = select_provider_profile(service, provider_hint, Some(model));
        let provider = profile
            .as_ref()
            .map(|item| normalize_provider_type(item.provider_type.as_str()))
            .unwrap_or_else(|| normalize_provider_type(provider_hint));
        if !is_supported_provider(provider.as_str()) {
            return Err(GailError::bad_request(format!(
                "unsupported provider hint `{provider_hint}` for OpenAI-compatible routing"
            )));
        }
        return Ok(OpenAIResolvedRoute::Explicit {
            public_model: model.to_string(),
            provider,
            model: Some(model.to_string()),
            profile,
            pinned: false,
        });
    }

    if let Some((provider, profile)) = find_profile_for_model(service, model) {
        return Ok(OpenAIResolvedRoute::Explicit {
            public_model: model.to_string(),
            provider,
            model: Some(model.to_string()),
            profile: Some(profile),
            pinned: false,
        });
    }

    if let Some(provider) = infer_provider_from_model(model) {
        return Ok(OpenAIResolvedRoute::Explicit {
            public_model: model.to_string(),
            profile: select_provider_profile(service, &provider, Some(model)),
            provider,
            model: Some(model.to_string()),
            pinned: false,
        });
    }

    Err(GailError::bad_request(format!(
        "unable to route OpenAI model `{model}`. Use `gail-auto` for orchestration or `provider/model` for an explicit backend"
    )))
}

fn is_local_model_name(model: &str) -> bool {
    [
        "qwen",
        "llama",
        "mistral",
        "mixtral",
        "phi",
        "gemma",
        "deepseek",
        "codellama",
        "dolphin",
        "orca",
        "nous",
    ]
    .iter()
    .any(|prefix| model.starts_with(prefix))
}

fn env_flag(name: &str, default: bool) -> bool {
    match env::var(name).ok().as_deref().map(str::trim) {
        Some(value)
            if matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ) =>
        {
            true
        }
        Some(value)
            if matches!(
                value.to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ) =>
        {
            false
        }
        _ => default,
    }
}

fn split_system_messages(messages: Vec<ChatMessage>) -> (Option<String>, Vec<ChatMessage>) {
    let mut system_segments = Vec::new();
    let mut non_system = Vec::new();
    for message in messages {
        if message.role.eq_ignore_ascii_case("system") {
            let text = message.flattened_text();
            if !text.trim().is_empty() {
                system_segments.push(Some(text));
            }
        } else {
            non_system.push(message);
        }
    }
    (combine_text_segments(system_segments), non_system)
}

fn openai_response_input_to_messages(input: &Value) -> Result<(Option<String>, Vec<ChatMessage>)> {
    match input {
        Value::String(text) => Ok((
            None,
            if text.trim().is_empty() {
                Vec::new()
            } else {
                vec![user_text_message(text)]
            },
        )),
        Value::Array(items) => parse_openai_input_items(items),
        Value::Object(_) => parse_openai_input_items(std::slice::from_ref(input)),
        _ => Err(GailError::bad_request(
            "OpenAI responses input must be a string, object, or array",
        )),
    }
}

fn parse_openai_input_items(items: &[Value]) -> Result<(Option<String>, Vec<ChatMessage>)> {
    let mut system_segments = Vec::new();
    let mut messages = Vec::new();

    for item in items {
        match item {
            Value::String(text) if !text.trim().is_empty() => {
                messages.push(user_text_message(text));
            }
            Value::Object(object) => {
                if let Some(item_type) = object.get("type").and_then(Value::as_str) {
                    match item_type {
                        "input_text" | "text" | "output_text" => {
                            if let Some(text) = object.get("text").and_then(Value::as_str)
                                && !text.trim().is_empty()
                            {
                                messages.push(user_text_message(text));
                            }
                            continue;
                        }
                        "message" => {
                            let role = object.get("role").and_then(Value::as_str).unwrap_or("user");
                            let (system, message) = openai_role_content(
                                role,
                                object.get("content").unwrap_or(&Value::Null),
                            )?;
                            if let Some(system) = system {
                                system_segments.push(Some(system));
                            }
                            if let Some(message) = message {
                                messages.push(message);
                            }
                            continue;
                        }
                        "input_image" => {
                            if let Some(content) = openai_message_content_from_value(item)? {
                                messages.push(ChatMessage {
                                    role: "user".to_string(),
                                    content,
                                    ..ChatMessage::default()
                                });
                            }
                            continue;
                        }
                        _ => {}
                    }
                }

                if let Some(role) = object.get("role").and_then(Value::as_str) {
                    let (system, message) =
                        openai_role_content(role, object.get("content").unwrap_or(&Value::Null))?;
                    if let Some(system) = system {
                        system_segments.push(Some(system));
                    }
                    if let Some(message) = message {
                        messages.push(message);
                    }
                } else if let Some(text) = object.get("text").and_then(Value::as_str)
                    && !text.trim().is_empty()
                {
                    messages.push(user_text_message(text));
                }
            }
            _ => {}
        }
    }

    Ok((combine_text_segments(system_segments), messages))
}

fn openai_role_content(
    role: &str,
    content: &Value,
) -> Result<(Option<String>, Option<ChatMessage>)> {
    let Some(content) = openai_message_content_from_value(content)? else {
        return Ok((None, None));
    };
    if role.eq_ignore_ascii_case("system") {
        let text = content.flattened_text();
        if text.trim().is_empty() {
            return Ok((None, None));
        }
        return Ok((Some(text), None));
    }
    Ok((
        None,
        Some(ChatMessage {
            role: role.to_string(),
            content,
            ..ChatMessage::default()
        }),
    ))
}

fn openai_message_content_from_value(value: &Value) -> Result<Option<MessageContent>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => {
            if text.trim().is_empty() {
                Ok(None)
            } else {
                Ok(Some(MessageContent::Text(text.to_string())))
            }
        }
        Value::Array(parts) => {
            let mut converted = Vec::new();
            for part in parts {
                if let Some(converted_part) = openai_content_part_from_value(part)? {
                    converted.push(converted_part);
                }
            }
            if converted.is_empty() {
                return Ok(None);
            }
            if converted.len() == 1
                && let ContentPart::Text { text } = &converted[0]
            {
                return Ok(Some(MessageContent::Text(text.clone())));
            }
            Ok(Some(MessageContent::Parts(converted)))
        }
        Value::Object(object) => {
            if let Some(text) = object.get("text").and_then(Value::as_str)
                && !text.trim().is_empty()
            {
                return Ok(Some(MessageContent::Text(text.to_string())));
            }
            if let Some(url) = extract_image_url(object) {
                return Ok(Some(MessageContent::Parts(vec![ContentPart::ImageUrl {
                    image_url: ImageUrlValue { url },
                }])));
            }
            Ok(None)
        }
        _ => Ok(Some(MessageContent::Text(value.to_string()))),
    }
}

fn openai_content_part_from_value(value: &Value) -> Result<Option<ContentPart>> {
    match value {
        Value::String(text) => {
            if text.trim().is_empty() {
                Ok(None)
            } else {
                Ok(Some(ContentPart::Text {
                    text: text.to_string(),
                }))
            }
        }
        Value::Object(object) => {
            let part_type = object
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            match part_type {
                "text" | "input_text" | "output_text" => Ok(object
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                    .map(|text| ContentPart::Text {
                        text: text.to_string(),
                    })),
                "image_url" | "input_image" => {
                    Ok(extract_image_url(object).map(|url| ContentPart::ImageUrl {
                        image_url: ImageUrlValue { url },
                    }))
                }
                _ => {
                    if let Some(text) = object.get("text").and_then(Value::as_str)
                        && !text.trim().is_empty()
                    {
                        return Ok(Some(ContentPart::Text {
                            text: text.to_string(),
                        }));
                    }
                    Ok(extract_image_url(object).map(|url| ContentPart::ImageUrl {
                        image_url: ImageUrlValue { url },
                    }))
                }
            }
        }
        _ => Ok(None),
    }
}

fn extract_image_url(object: &serde_json::Map<String, Value>) -> Option<String> {
    object
        .get("image_url")
        .and_then(|value| {
            value.as_str().map(ToOwned::to_owned).or_else(|| {
                value
                    .get("url")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
        })
        .or_else(|| {
            object
                .get("url")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
}

fn openai_tool_name(tool: &Value) -> Option<String> {
    crate::agentic::openai_tool_name(tool)
}

fn response_format_system_hint(format: Option<&OpenAIResponseFormat>) -> Option<String> {
    let format = format?;
    let kind = format
        .format_type
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if kind == "json_object" {
        return Some("Return only valid JSON with no markdown fences or commentary.".to_string());
    }
    if kind == "json_schema" || format.json_schema.is_some() {
        return Some(crate::agentic::json_schema_system_hint(
            format.json_schema.as_ref(),
        ));
    }
    None
}

fn tool_call_system_hint(tools: Option<&Value>) -> Option<String> {
    crate::agentic::tool_call_system_hint(tools)
}

/// Native-forwarding fields of an OpenAI chat request (see
/// `crate::agentic`). Tools and a `json_schema` format still also produce
/// their system hints, which providers without the native feature use.
fn openai_chat_extensions(request: &OpenAIChatCompletionRequest) -> ChatExtensions {
    let tools = request
        .tools
        .clone()
        .filter(|tools| tools.as_array().is_some_and(|items| !items.is_empty()));
    let has_tools = tools.is_some();
    let response_format = request
        .response_format
        .as_ref()
        .filter(|format| {
            format
                .format_type
                .as_deref()
                .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("json_schema"))
                || (format.format_type.is_none() && format.json_schema.is_some())
        })
        .and_then(|format| format.json_schema.clone())
        .map(|json_schema| json!({"type": "json_schema", "json_schema": json_schema}));
    ChatExtensions {
        tools,
        tool_choice: request.tool_choice.clone().filter(|_| has_tools),
        parallel_tool_calls: request.parallel_tool_calls.filter(|_| has_tools),
        response_format,
        enable_thinking: crate::agentic::explicit_thinking_request(
            request.reasoning_effort.as_deref(),
            request.chat_template_kwargs.as_ref(),
        ),
        chat_template_kwargs: request
            .chat_template_kwargs
            .clone()
            .filter(Value::is_object),
        prompt_cache_key: request
            .prompt_cache_key
            .as_deref()
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .map(ToOwned::to_owned),
    }
}

/// Session id from `X-Gail-Session-Id` (or `X-Session-Id`), used like
/// `prompt_cache_key` for endpoint affinity.
fn session_header(headers: &HeaderMap) -> Option<String> {
    ["x-gail-session-id", "x-session-id"]
        .iter()
        .find_map(|name| headers.get(*name)?.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty() && value.len() <= 256)
        .map(ToOwned::to_owned)
}

fn route_request_category(
    route: &OpenAIResolvedRoute,
    request_category: Option<String>,
) -> Option<String> {
    match route {
        OpenAIResolvedRoute::Orchestrated {
            request_category: route_category,
            ..
        } => merge_request_categories(request_category, route_category.clone()),
        OpenAIResolvedRoute::Explicit { .. } => request_category,
    }
}

fn route_system_suffix(route: &OpenAIResolvedRoute) -> Option<String> {
    match route {
        OpenAIResolvedRoute::Orchestrated { system_suffix, .. } => system_suffix.clone(),
        OpenAIResolvedRoute::Explicit { .. } => None,
    }
}

fn role_for_request(role: Option<String>, request_category: Option<&str>) -> Option<String> {
    if role.is_some() {
        return role;
    }
    if wants_specialist_support(request_category) {
        return Some("assistant".to_string());
    }
    None
}

fn wants_specialist_support(request_category: Option<&str>) -> bool {
    request_category
        .map(|value| {
            let lowered = value.to_ascii_lowercase();
            lowered.contains("neuromorphic") || lowered.contains("aarnn") || lowered.contains("snn")
        })
        .unwrap_or(false)
}

fn merge_request_categories(left: Option<String>, right: Option<String>) -> Option<String> {
    let mut merged = Vec::new();
    for value in [left, right].into_iter().flatten() {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if merged
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
        {
            continue;
        }
        merged.push(trimmed.to_string());
    }
    if merged.is_empty() {
        None
    } else {
        Some(merged.join(" "))
    }
}

fn combine_text_segments(segments: Vec<Option<String>>) -> Option<String> {
    let mut merged = Vec::new();
    for value in segments.into_iter().flatten() {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if merged.iter().any(|existing: &String| existing == trimmed) {
            continue;
        }
        merged.push(trimmed.to_string());
    }
    if merged.is_empty() {
        None
    } else {
        Some(merged.join("\n\n"))
    }
}

fn user_text_message(text: &str) -> ChatMessage {
    ChatMessage {
        role: "user".to_string(),
        content: MessageContent::Text(text.to_string()),
        ..ChatMessage::default()
    }
}

fn select_provider_profile(
    service: &GailService,
    provider_hint: &str,
    model_hint: Option<&str>,
) -> Option<ProviderProfile> {
    let provider_hint = provider_hint.trim();
    if provider_hint.is_empty() {
        return None;
    }
    let normalized = normalize_provider_type(provider_hint);
    let mut matches = service
        .config()
        .providers
        .iter()
        .filter(|profile| {
            profile.name.eq_ignore_ascii_case(provider_hint)
                || normalize_provider_type(profile.provider_type.as_str()) == normalized
        })
        .cloned()
        .collect::<Vec<_>>();
    if matches.is_empty() {
        return None;
    }
    if let Some(model_hint) = model_hint
        .filter(|value| !value.trim().is_empty() && !value.eq_ignore_ascii_case("default"))
    {
        let exact_matches = matches
            .iter()
            .filter(|profile| {
                profile
                    .model
                    .as_deref()
                    .is_some_and(|model| model.eq_ignore_ascii_case(model_hint))
            })
            .cloned()
            .collect::<Vec<_>>();
        if !exact_matches.is_empty() {
            matches = exact_matches;
        }
    }
    matches.sort_by(|left, right| {
        right
            .preferred
            .cmp(&left.preferred)
            .then_with(|| left.name.cmp(&right.name))
    });
    matches.into_iter().next()
}

fn find_profile_for_model(service: &GailService, model: &str) -> Option<(String, ProviderProfile)> {
    let matches = service
        .config()
        .providers
        .iter()
        .filter(|profile| {
            profile
                .model
                .as_deref()
                .is_some_and(|configured| configured.eq_ignore_ascii_case(model))
        })
        .cloned()
        .collect::<Vec<_>>();
    if matches.is_empty() {
        return None;
    }
    let provider_types = matches
        .iter()
        .map(|profile| normalize_provider_type(profile.provider_type.as_str()))
        .collect::<HashSet<_>>();
    if provider_types.len() != 1 {
        return None;
    }
    let provider = provider_types.into_iter().next()?;
    let profile = select_provider_profile(service, &provider, Some(model))
        .unwrap_or_else(|| matches[0].clone());
    Some((provider, profile))
}

fn infer_provider_from_model(model: &str) -> Option<String> {
    let lowered = model.trim().to_ascii_lowercase();
    if lowered.starts_with("gpt-")
        || lowered.starts_with("chatgpt")
        || lowered.starts_with("o1")
        || lowered.starts_with("o3")
        || lowered.starts_with("o4")
        || lowered.starts_with("codex")
        || lowered.starts_with("whisper")
    {
        return Some("openai".to_string());
    }
    if lowered.starts_with("gemini") {
        return Some("gemini".to_string());
    }
    if lowered.starts_with("claude") {
        return Some("anthropic".to_string());
    }
    if [
        "llama",
        "mistral",
        "mixtral",
        "qwen",
        "phi",
        "deepseek",
        "gemma",
        "codellama",
        "dolphin",
        "orca",
        "nous",
    ]
    .iter()
    .any(|prefix| lowered.starts_with(prefix))
    {
        return Some("ollama".to_string());
    }
    None
}

fn is_supported_provider(provider: &str) -> bool {
    matches!(
        provider,
        "anthropic" | "openai" | "nvidia" | "gemini" | "ollama"
    )
}

fn is_specialist_prefix(prefix: &str) -> bool {
    matches!(prefix, "aarnn" | "snn" | "specialist" | "neuromorphic")
}

fn is_generic_specialist_alias(model: &str) -> bool {
    matches!(model, "aarnn" | "snn" | "specialist" | "neuromorphic")
}

fn is_known_route_prefix(prefix: &str) -> bool {
    is_supported_provider(prefix)
        || is_specialist_prefix(prefix)
        || matches!(prefix, "gail" | "gateway")
}

fn split_routed_model(model: &str) -> Option<(String, String)> {
    for delimiter in ['/', ':'] {
        if let Some((prefix, routed_model)) = model.split_once(delimiter) {
            let normalized = prefix.trim().to_ascii_lowercase();
            let routed_model = routed_model.trim();
            if is_known_route_prefix(normalized.as_str()) && !routed_model.is_empty() {
                return Some((normalized, routed_model.to_string()));
            }
        }
    }
    None
}

fn is_gail_auto_model(model: &str) -> bool {
    matches!(model.trim(), "gail-auto" | "auto" | "orchestrated")
}

fn specialist_system_suffix(label: &str) -> String {
    let label = label.trim();
    if label.is_empty() || label.eq_ignore_ascii_case("auto") {
        "Use Gail's neuromorphic specialist context where it materially improves the answer."
            .to_string()
    } else {
        format!(
            "Use Gail's neuromorphic specialist context and bias towards the `{label}` specialist when it is relevant."
        )
    }
}

fn openai_model_cards(service: &GailService) -> Vec<Value> {
    let created = current_unix_timestamp();
    let mut cards = Vec::new();
    let mut seen = HashSet::new();

    push_openai_model_card(
        &mut cards,
        &mut seen,
        "gail-auto".to_string(),
        created,
        json!({
            "routing": "orchestrated",
            "kind": "gateway",
            "provider": "gail",
        }),
    );

    let mut plain_model_counts = HashMap::new();
    for profile in &service.config().providers {
        if let Some(model) = profile
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            *plain_model_counts
                .entry(model.to_ascii_lowercase())
                .or_insert(0usize) += 1;
        }
    }

    for profile in &service.config().providers {
        let provider = normalize_provider_type(profile.provider_type.as_str());
        let model = profile
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("default");
        let provider_model_id = format!("{provider}/{model}");
        push_openai_model_card(
            &mut cards,
            &mut seen,
            provider_model_id,
            created,
            json!({
                "routing": "explicit",
                "provider": provider,
                "profile": profile.name,
                "preferred": profile.preferred,
                "specialties": profile.specialties,
                "roles": profile.roles,
                "base_url": profile.base_url,
            }),
        );

        if model != "default"
            && plain_model_counts
                .get(&model.to_ascii_lowercase())
                .copied()
                .unwrap_or_default()
                == 1
        {
            push_openai_model_card(
                &mut cards,
                &mut seen,
                model.to_string(),
                created,
                json!({
                    "routing": "explicit",
                    "provider": provider,
                    "profile": profile.name,
                    "preferred": profile.preferred,
                }),
            );
        }
    }

    attach_model_capabilities(service, &mut cards);

    for specialist in &service.config().specialists {
        let prefix = if specialist.engine_type.eq_ignore_ascii_case("aarnn") {
            "aarnn"
        } else {
            "specialist"
        };
        let slug = slugify_model_segment(&specialist.name);
        let model_id = format!(
            "{prefix}/{}",
            if slug.is_empty() {
                "auto"
            } else {
                slug.as_str()
            }
        );
        push_openai_model_card(
            &mut cards,
            &mut seen,
            model_id,
            created,
            json!({
                "routing": "specialist",
                "engine_name": specialist.name,
                "engine_type": specialist.engine_type,
                "roles": specialist.roles,
                "specialties": specialist.specialties,
            }),
        );
    }

    cards
}

/// What a caller can rely on for one model id, across every endpoint that
/// can serve it: the smallest context window and the features all of them
/// support. `workloads` is the union of the classes those endpoints serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelCapabilitySummary {
    context_window_tokens: Option<usize>,
    native_tools: bool,
    json_schema: bool,
    thinking: bool,
    /// Bit `i` set: the class `PROVIDER_WORKLOAD_CLASSES[i]` is served.
    workloads: u8,
}

impl ModelCapabilitySummary {
    fn of(service: &GailService, profile: &ProviderProfile) -> Self {
        let capabilities = crate::agentic::provider_capabilities(profile);
        let workloads = service
            .profile_workload_labels(profile)
            .iter()
            .filter_map(|label| {
                crate::config::PROVIDER_WORKLOAD_CLASSES
                    .iter()
                    .position(|class| class == label)
            })
            .fold(0u8, |mask, index| mask | (1 << index));
        Self {
            context_window_tokens: service.effective_context_window_tokens(profile),
            native_tools: capabilities.native_tools,
            json_schema: capabilities.json_schema,
            thinking: capabilities.thinking,
            workloads,
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            context_window_tokens: match (self.context_window_tokens, other.context_window_tokens) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (left, right) => left.or(right),
            },
            native_tools: self.native_tools && other.native_tools,
            json_schema: self.json_schema && other.json_schema,
            thinking: self.thinking && other.thinking,
            workloads: self.workloads | other.workloads,
        }
    }

    fn serves(self, workload: &str) -> bool {
        crate::config::PROVIDER_WORKLOAD_CLASSES
            .iter()
            .position(|class| *class == workload)
            .is_some_and(|index| self.workloads & (1 << index) != 0)
    }

    fn to_value(self) -> Value {
        let workloads = crate::config::PROVIDER_WORKLOAD_CLASSES
            .iter()
            .filter(|class| self.serves(class))
            .collect::<Vec<_>>();
        json!({
            "context_window_tokens": self.context_window_tokens,
            "native_tools": self.native_tools,
            "json_schema": self.json_schema,
            "thinking": self.thinking,
            "workloads": workloads,
        })
    }
}

/// Add `capabilities` to the gateway and provider model cards. `gail-auto`
/// aggregates every usable configured provider, since orchestration may
/// pick any of them, and adds `by_workload`: the same summary over only the
/// providers each workload class may reach, with the features that class
/// actually gets (trading keeps the text emulation by default).
fn attach_model_capabilities(service: &GailService, cards: &mut [Value]) {
    let mut by_id: HashMap<String, ModelCapabilitySummary> = HashMap::new();
    let mut gateway: Option<ModelCapabilitySummary> = None;
    let mut gateway_by_workload: Vec<Option<ModelCapabilitySummary>> =
        vec![None; crate::config::PROVIDER_WORKLOAD_CLASSES.len()];
    for profile in &service.config().providers {
        let summary = ModelCapabilitySummary::of(service, profile);
        let provider = normalize_provider_type(profile.provider_type.as_str());
        let model = profile
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("default");
        for id in [format!("{provider}/{model}"), model.to_string()] {
            by_id
                .entry(id)
                .and_modify(|existing| *existing = existing.merge(summary))
                .or_insert(summary);
        }
        if crate::orchestration::provider_profile_is_usable(profile) {
            gateway = Some(gateway.map_or(summary, |existing| existing.merge(summary)));
            for (index, workload) in crate::config::PROVIDER_WORKLOAD_CLASSES.iter().enumerate() {
                if summary.serves(workload) {
                    // What this class actually gets: native tools only for
                    // `native_tools_workloads`, no native json_schema or
                    // thinking for trading.
                    let mut for_workload = summary;
                    if let Some(capabilities) = service.workload_capabilities_for(profile, workload)
                    {
                        for_workload.native_tools = capabilities.native_tools;
                        for_workload.json_schema = capabilities.json_schema;
                        for_workload.thinking = capabilities.thinking;
                    }
                    let slot = &mut gateway_by_workload[index];
                    *slot =
                        Some(slot.map_or(for_workload, |existing| existing.merge(for_workload)));
                }
            }
        }
    }
    for card in cards.iter_mut() {
        let Some(id) = card.get("id").and_then(Value::as_str) else {
            continue;
        };
        let is_gateway = id == "gail-auto";
        let summary = if is_gateway {
            gateway
        } else {
            by_id.get(id).copied()
        };
        if let Some(summary) = summary {
            let mut value = summary.to_value();
            if is_gateway {
                let by_workload = crate::config::PROVIDER_WORKLOAD_CLASSES
                    .iter()
                    .zip(&gateway_by_workload)
                    .filter_map(|(workload, summary)| {
                        summary.map(|summary| ((*workload).to_string(), summary.to_value()))
                    })
                    .collect::<serde_json::Map<_, _>>();
                value["by_workload"] = Value::Object(by_workload);
            }
            card["capabilities"] = value;
        }
    }
}

fn push_openai_model_card(
    cards: &mut Vec<Value>,
    seen: &mut HashSet<String>,
    id: String,
    created: u64,
    metadata: Value,
) {
    if !seen.insert(id.clone()) {
        return;
    }
    cards.push(json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "gail",
        "metadata": metadata,
    }));
}

fn slugify_model_segment(value: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in value.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    slug.trim_matches('-').to_string()
}

fn current_unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}

fn chunk_text_for_streaming(text: &str, target_chars: usize) -> Vec<String> {
    let chunk_size = target_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;
    for ch in text.chars() {
        current.push(ch);
        count += 1;
        if count >= chunk_size {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn openai_chat_completion_stream(
    public_model: String,
    response: CompletionResponse,
) -> Sse<impl futures::Stream<Item = std::result::Result<Event, Infallible>>> {
    let id = format!("chatcmpl_{}", response.request_id);
    let created = current_unix_timestamp();
    let chunks = chunk_text_for_streaming(&response.text, 56);
    let mut events: Vec<std::result::Result<Event, Infallible>> = Vec::new();

    let role_chunk = json!({
        "id": id.clone(),
        "object": "chat.completion.chunk",
        "created": created,
        "model": public_model.clone(),
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": Value::Null,
            }
        ]
    });
    events.push(Ok(Event::default().data(role_chunk.to_string())));

    let delta_chunk = |delta: Value| {
        json!({
            "id": id.clone(),
            "object": "chat.completion.chunk",
            "created": created,
            "model": public_model.clone(),
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": Value::Null,
                }
            ]
        })
    };
    if let Some(reasoning) = response.reasoning_content.as_ref() {
        events.push(Ok(Event::default().data(
            delta_chunk(json!({"reasoning_content": reasoning})).to_string(),
        )));
    }

    for chunk in chunks {
        events.push(Ok(
            Event::default().data(delta_chunk(json!({"content": chunk})).to_string())
        ));
    }

    // Native tool calls go out whole, one indexed delta per call.
    let tool_calls = native_tool_calls(&response).map(|calls| {
        calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                let mut call = call.clone();
                if let Some(object) = call.as_object_mut() {
                    object.insert("index".to_string(), json!(index));
                }
                call
            })
            .collect::<Vec<_>>()
    });
    let finish_reason = if let Some(tool_calls) = tool_calls {
        events.push(Ok(
            Event::default().data(delta_chunk(json!({"tool_calls": tool_calls})).to_string())
        ));
        "tool_calls"
    } else {
        "stop"
    };

    let terminal_chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": public_model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }
        ],
        "usage": openai_usage_body(response.usage.as_ref()),
        "gail": gail_response_body(&response),
    });
    events.push(Ok(Event::default().data(terminal_chunk.to_string())));
    events.push(Ok(Event::default().data("[DONE]")));

    Sse::new(stream::iter(events))
}

fn openai_responses_stream(
    public_model: String,
    response: CompletionResponse,
) -> Sse<impl futures::Stream<Item = std::result::Result<Event, Infallible>>> {
    let id = format!("resp_{}", response.request_id);
    let created = current_unix_timestamp();
    let chunks = chunk_text_for_streaming(&response.text, 56);
    let mut events: Vec<std::result::Result<Event, Infallible>> = Vec::new();

    let created_event = json!({
        "id": id.clone(),
        "object": "response",
        "created_at": created,
        "status": "in_progress",
        "model": public_model.clone(),
    });
    events.push(Ok(Event::default()
        .event("response.created")
        .data(created_event.to_string())));

    for chunk in chunks {
        let delta_event = json!({
            "id": id,
            "delta": chunk,
            "output_index": 0,
            "content_index": 0,
        });
        events.push(Ok(Event::default()
            .event("response.output_text.delta")
            .data(delta_event.to_string())));
    }

    let output_done = json!({
        "id": id,
        "text": response.text.clone(),
        "output_index": 0,
        "content_index": 0,
    });
    events.push(Ok(Event::default()
        .event("response.output_text.done")
        .data(output_done.to_string())));

    let completed = openai_responses_body(&public_model, &response);
    events.push(Ok(Event::default()
        .event("response.completed")
        .data(completed.to_string())));
    events.push(Ok(Event::default().data("[DONE]")));

    Sse::new(stream::iter(events))
}

fn synthesize_openai_tool_call(
    request_id: &str,
    text: &str,
    context: &OpenAIToolContext,
) -> Option<Value> {
    let parsed = extract_tool_call_value(text).or_else(|| extract_json_value(text));
    let (tool_name, arguments) = match parsed {
        Some(Value::Object(object)) => tool_call_from_object(object, context)?,
        _ if text.contains("<finish>") || text.contains("</finish>") => {
            ("finish".to_string(), json!({}))
        }
        _ => return None,
    };
    if !context.contains(&tool_name) {
        return None;
    }
    let arguments = match arguments {
        Value::Object(_) => arguments,
        Value::String(raw) => serde_json::from_str::<Value>(&raw)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({})),
        Value::Null => json!({}),
        _ => json!({ "value": arguments }),
    };
    let arguments_text = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
    Some(json!({
        "id": format!("call_{}_0", sanitize_openai_id_fragment(request_id)),
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": arguments_text,
        }
    }))
}

fn tool_call_from_object(
    object: serde_json::Map<String, Value>,
    context: &OpenAIToolContext,
) -> Option<(String, Value)> {
    if let Some(tool_name) = object.get("tool_name").and_then(Value::as_str) {
        let arguments = object
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        return Some((tool_name.to_string(), arguments));
    }
    if let Some(function) = object.get("function").and_then(Value::as_object)
        && let Some(tool_name) = function.get("name").and_then(Value::as_str)
    {
        let arguments = function
            .get("arguments")
            .cloned()
            .or_else(|| object.get("arguments").cloned())
            .unwrap_or_else(|| json!({}));
        return Some((tool_name.to_string(), arguments));
    }
    if let Some(tool_name) = object.get("name").and_then(Value::as_str) {
        let arguments = object
            .get("parameters")
            .cloned()
            .or_else(|| object.get("arguments").cloned())
            .unwrap_or_else(|| json!({}));
        return Some((tool_name.to_string(), arguments));
    }
    if let Some(tool_calls) = object.get("tool_calls").and_then(Value::as_array)
        && let Some(Value::Object(first)) = tool_calls.first()
    {
        return tool_call_from_object(first.clone(), context);
    }
    if object.is_empty() && context.contains("finish") {
        return Some(("finish".to_string(), json!({})));
    }
    if (object.contains_key("team_name") || object.contains_key("current_results"))
        && context.contains("finish")
    {
        return Some(("finish".to_string(), json!({})));
    }
    if object.contains_key("agent_name") && context.contains("run_agent") {
        return Some(("run_agent".to_string(), Value::Object(object)));
    }
    if (object.contains_key("debator_agent_names") || object.contains_key("judge_agent_name"))
        && context.contains("run_debate")
    {
        return Some(("run_debate".to_string(), Value::Object(object)));
    }
    let first_name = context.first_name()?;
    if context.tool_names.len() == 1 {
        return Some((first_name.to_string(), Value::Object(object)));
    }
    None
}

fn normalize_manager_tool_call_text(text: &str) -> Option<String> {
    let (value, already_transformed) = match extract_tool_call_value(text) {
        Some(value) => (value, true),
        None => (extract_json_value(text)?, false),
    };
    let Value::Object(mut object) = value else {
        return None;
    };
    let existing_tool_name = object
        .get("tool_name")
        .and_then(Value::as_str)
        .map(str::to_string);
    if !already_transformed
        && existing_tool_name.is_some()
        && object.get("arguments").is_some_and(Value::is_object)
    {
        return None;
    }

    let tool_name = object
        .remove("tool_name")
        .and_then(|value| value.as_str().map(str::to_string))
        .or_else(|| {
            object
                .remove("name")
                .and_then(|value| value.as_str().map(str::to_string))
        })
        .or_else(|| {
            if object.contains_key("agent_name") {
                Some("run_agent".to_string())
            } else if object.contains_key("debator_agent_names")
                || object.contains_key("judge_agent_name")
            {
                Some("run_debate".to_string())
            } else {
                None
            }
        })?;

    let arguments = match object.remove("arguments") {
        Some(Value::Object(arguments)) => Value::Object(arguments),
        Some(Value::String(raw)) => serde_json::from_str::<Value>(&raw)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({})),
        Some(Value::Null) | None => Value::Object(object),
        Some(value) => json!({ "value": value }),
    };
    let arguments = match arguments {
        Value::Object(mut arguments) if arguments.contains_key("parameters") => arguments
            .remove("parameters")
            .filter(Value::is_object)
            .unwrap_or(Value::Object(arguments)),
        Value::Object(mut arguments) if arguments.len() == 1 && arguments.contains_key("value") => {
            arguments
                .remove("value")
                .unwrap_or(Value::Object(arguments))
        }
        value => value,
    };

    serde_json::to_string(&json!({
        "tool_name": tool_name,
        "arguments": arguments,
    }))
    .ok()
}

fn normalize_json_response_text(text: &str) -> Option<String> {
    let value = extract_json_value(text)?;
    let normalized = serde_json::to_string(&value).ok()?;
    (normalized != text.trim()).then_some(normalized)
}

fn extract_tool_call_value(text: &str) -> Option<Value> {
    extract_minimax_tool_call_value(text).or_else(|| extract_bracket_tool_call_value(text))
}

fn extract_minimax_tool_call_value(text: &str) -> Option<Value> {
    let invoke_start = text.find("<invoke")?;
    let invoke_tag_end = text[invoke_start..].find('>')? + invoke_start;
    let invoke_tag = &text[invoke_start..=invoke_tag_end];
    let tool_name = extract_xml_attr(invoke_tag, "name")?;
    let invoke_body_end = text[invoke_tag_end + 1..].find("</invoke>")? + invoke_tag_end + 1;
    let body = &text[invoke_tag_end + 1..invoke_body_end];
    let mut arguments = serde_json::Map::new();
    let mut cursor = body;
    while let Some(parameter_start) = cursor.find("<parameter") {
        let parameter_tag_end = cursor[parameter_start..].find('>')? + parameter_start;
        let parameter_tag = &cursor[parameter_start..=parameter_tag_end];
        let parameter_name = extract_xml_attr(parameter_tag, "name")?;
        let value_start = parameter_tag_end + 1;
        let value_end = cursor[value_start..].find("</parameter>")? + value_start;
        let value = cursor[value_start..value_end].trim();
        arguments.insert(parameter_name, Value::String(value.to_string()));
        cursor = &cursor[value_end + "</parameter>".len()..];
    }
    Some(json!({
        "tool_name": tool_name,
        "arguments": arguments,
    }))
}

fn extract_xml_attr(tag: &str, name: &str) -> Option<String> {
    let pattern = format!("{name}=\"");
    let start = tag.find(&pattern)? + pattern.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

fn extract_bracket_tool_call_value(text: &str) -> Option<Value> {
    let start = text.find("[TOOL_CALL]")? + "[TOOL_CALL]".len();
    let end = text[start..].find("[/TOOL_CALL]")? + start;
    let body = text[start..end].trim();
    let tool_name = extract_arrow_field(body, "tool")?;
    let args_body = extract_braced_arrow_field(body, "args");
    let mut arguments = serde_json::Map::new();
    if let Some(args_body) = args_body {
        for (name, value) in extract_cli_style_args(args_body.as_str()) {
            arguments.insert(name, Value::String(value));
        }
        for (name, value) in extract_arrow_args(args_body.as_str()) {
            arguments.entry(name).or_insert(Value::String(value));
        }
    }
    Some(json!({
        "tool_name": tool_name,
        "arguments": arguments,
    }))
}

fn extract_arrow_field(text: &str, name: &str) -> Option<String> {
    let pattern = format!("{name} =>");
    let start = text.find(&pattern)? + pattern.len();
    let rest = text[start..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"')?;
        return Some(stripped[..end].to_string());
    }
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    let value = rest[..end].trim();
    (!value.is_empty()).then(|| value.to_string())
}

fn extract_braced_arrow_field(text: &str, name: &str) -> Option<String> {
    let pattern = format!("{name} =>");
    let start = text.find(&pattern)? + pattern.len();
    let rest = text[start..].trim_start();
    let inner_start = rest.find('{')? + 1;
    let inner_end = rest[inner_start..].rfind('}')? + inner_start;
    Some(rest[inner_start..inner_end].trim().to_string())
}

fn extract_cli_style_args(text: &str) -> Vec<(String, String)> {
    let mut args = Vec::new();
    let mut tokens = text.split_whitespace().peekable();
    while let Some(token) = tokens.next() {
        let Some(name) = token.strip_prefix("--") else {
            continue;
        };
        let Some(value) = tokens.next() else {
            break;
        };
        args.push((
            name.trim_matches(|ch: char| ch == ',' || ch == '}')
                .to_string(),
            value
                .trim_matches(|ch: char| ch == '"' || ch == ',' || ch == '}')
                .to_string(),
        ));
    }
    args
}

fn extract_arrow_args(text: &str) -> Vec<(String, String)> {
    let mut args = Vec::new();
    for part in text.split(',') {
        let Some((name, value)) = part.split_once("=>") else {
            continue;
        };
        let name = name
            .trim()
            .trim_start_matches("--")
            .trim_matches(|ch: char| ch == '"' || ch == '{' || ch == '}');
        let value = value
            .trim()
            .trim_matches(|ch: char| ch == '"' || ch == '{' || ch == '}');
        if !name.is_empty() && !value.is_empty() {
            args.push((name.to_string(), value.to_string()));
        }
    }
    args
}

fn extract_json_value(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    serde_json::from_str::<Value>(trimmed).ok().or_else(|| {
        let start = trimmed.find(['{', '['])?;
        let end = trimmed.rfind(['}', ']'])?;
        if end <= start {
            return None;
        }
        serde_json::from_str::<Value>(&trimmed[start..=end]).ok()
    })
}

fn sanitize_openai_id_fragment(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '-')
        .collect::<String>()
}

/// Native tool calls returned by the provider, if any.
fn native_tool_calls(response: &CompletionResponse) -> Option<&[Value]> {
    response
        .tool_calls
        .as_deref()
        .filter(|calls| !calls.is_empty())
}

fn openai_chat_completion_body(
    public_model: &str,
    response: &CompletionResponse,
    tool_context: Option<&OpenAIToolContext>,
) -> Value {
    // Native tool calls are returned verbatim. Without them, a reply to a
    // tools request is parsed for an emulated call as before.
    let synthesized_tool_call = tool_context
        .filter(|_| native_tool_calls(response).is_none())
        .and_then(|context| {
            synthesize_openai_tool_call(&response.request_id, response.text.as_str(), context)
        });
    let (mut message, finish_reason) = match (native_tool_calls(response), synthesized_tool_call) {
        (Some(tool_calls), _) => (
            json!({
                "role": "assistant",
                "content": if response.text.trim().is_empty() {
                    Value::Null
                } else {
                    json!(response.text)
                },
                "tool_calls": tool_calls,
            }),
            "tool_calls",
        ),
        (None, Some(tool_call)) => (
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [tool_call],
            }),
            "tool_calls",
        ),
        (None, None) => (
            json!({
                "role": "assistant",
                "content": response.text,
            }),
            "stop",
        ),
    };
    if let Some(reasoning) = response.reasoning_content.as_ref() {
        message["reasoning_content"] = json!(reasoning);
    }
    json!({
        "id": format!("chatcmpl_{}", response.request_id),
        "object": "chat.completion",
        "created": current_unix_timestamp(),
        "model": public_model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": openai_usage_body(response.usage.as_ref()),
        "gail": gail_response_body(response),
    })
}

fn openai_responses_body(public_model: &str, response: &CompletionResponse) -> Value {
    let mut output = vec![json!({
        "type": "text",
        "text": response.text,
    })];
    if let Some(reasoning) = extract_reasoning_summary(response.raw.as_ref()) {
        output.push(json!({
            "type": "reasoning",
            "summary": [
                {
                    "type": "summary_text",
                    "text": reasoning,
                }
            ]
        }));
    }

    json!({
        "id": format!("resp_{}", response.request_id),
        "object": "response",
        "created_at": current_unix_timestamp(),
        "status": "completed",
        "model": public_model,
        "output": output,
        "output_text": response.text,
        "usage": openai_usage_body(response.usage.as_ref()),
        "gail": gail_response_body(response),
    })
}

fn extract_reasoning_summary(raw: Option<&Value>) -> Option<String> {
    let raw = raw?;
    raw.get("output")
        .and_then(Value::as_array)
        .and_then(|items| {
            items.iter().find_map(|item| {
                (item.get("type").and_then(Value::as_str) == Some("reasoning"))
                    .then(|| {
                        item.get("summary")
                            .and_then(Value::as_array)
                            .and_then(|summaries| summaries.first())
                            .and_then(|summary| summary.get("text").and_then(Value::as_str))
                            .map(ToOwned::to_owned)
                    })
                    .flatten()
            })
        })
}

fn openai_usage_body(usage: Option<&crate::models::TokenUsage>) -> Value {
    let Some(usage) = usage else {
        return json!({
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        });
    };
    let mut payload = json!({
        "prompt_tokens": usage.prompt.unwrap_or(0),
        "completion_tokens": usage.completion.unwrap_or(0),
        "total_tokens": usage.total.unwrap_or_else(|| usage.prompt.unwrap_or(0) + usage.completion.unwrap_or(0)),
    });
    if let Some(cached) = usage.cached {
        payload["prompt_tokens_details"] = json!({"cached_tokens": cached});
    }
    if let Some(cost) = usage.cost.as_ref() {
        payload["cost"] = json!({
            "amount": cost.amount,
            "currency": cost.currency,
        });
    }
    payload
}

fn gail_response_body(response: &CompletionResponse) -> Value {
    let mut payload = json!({
        "provider": response.provider,
        "resolved_model": response.model,
        "request_id": response.request_id,
        "latency_ms": response.latency_ms,
    });
    if let Some(estimate) = response.processing_time_estimate_ms {
        payload["processing_time_estimate_ms"] = json!(estimate);
    }
    if let Some(finish_reason) = response.finish_reason.as_ref() {
        // The provider's own finish reason (for example `length`); the
        // OpenAI `finish_reason` keeps Gail's established values.
        payload["provider_finish_reason"] = json!(finish_reason);
    }
    if let Some(trace) = response.trace.as_ref() {
        payload["trace"] = serde_json::to_value(trace).unwrap_or(Value::Null);
    }
    payload
}

fn degraded_chat_completion_for_upstream_error(
    request: &OpenAIChatCompletionRequest,
    response_schema_context: &OpenAIResponseSchemaContext,
    tool_context: Option<&OpenAIToolContext>,
    error: &GailError,
) -> Option<(String, CompletionResponse)> {
    let reason = transient_openai_fallback_reason(error)?;
    let request_context = openai_chat_request_context_text(request);
    let text = if let Some(schema) =
        schema_value_from_response_format(request.response_format.as_ref())
        && let Some(mut value) = minimal_json_from_schema(schema)
    {
        if response_format_targets_execution_plan(request.response_format.as_ref())
            && execution_plan_is_blank(&value)
            && let Some(cache_key) = execution_plan_cache_key_from_chat_request(request)
            && let Some(cached) = load_cached_execution_plan(cache_key.as_str(), schema)
        {
            value = cached;
        }
        if response_format_targets_execution_plan(request.response_format.as_ref())
            && execution_plan_is_blank(&value)
        {
            fill_execution_plan_steps_from_context(&mut value, request_context.as_str());
        }
        serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string())
    } else if tool_context.is_some_and(|context| context.contains("finish")) {
        json!({
            "tool_name": "finish",
            "arguments": {}
        })
        .to_string()
    } else if response_schema_context.signal_synthesis_output {
        signal_synthesis_degraded_payload(reason.as_str()).to_string()
    } else if response_schema_context.manager_tool_call {
        json!({
            "tool_name": "finish",
            "arguments": {
                "status": "degraded",
                "decision": "hold",
                "action": "hold",
                "should_trade": false,
                "reason": reason,
            }
        })
        .to_string()
    } else if chat_request_expects_json(request) {
        json!({
            "status": "degraded",
            "decision": "hold",
            "action": "hold",
            "signal": "neutral",
            "confidence": 0.0,
            "should_trade": false,
            "orders": [],
            "trades": [],
            "risk": "provider_unavailable",
            "reason": reason,
        })
        .to_string()
    } else {
        format!(
            "HOLD / NO_TRADE: Gail returned a degraded response because upstream providers were unavailable. Reason: {reason}."
        )
    };

    let response = degraded_openai_completion_response(text, reason);
    Some((request.model.trim().to_string(), response))
}

fn degraded_responses_completion_for_upstream_error(
    request: &OpenAIResponseRequest,
    error: &GailError,
) -> Option<(String, CompletionResponse)> {
    let reason = transient_openai_fallback_reason(error)?;
    let request_context = openai_responses_request_context_text(request);
    let text = if let Some(schema) = schema_value_from_response_format(
        request.text.as_ref().and_then(|text| text.format.as_ref()),
    ) && let Some(mut value) = minimal_json_from_schema(schema)
    {
        if response_format_targets_execution_plan(
            request.text.as_ref().and_then(|text| text.format.as_ref()),
        ) && execution_plan_is_blank(&value)
            && let Some(cache_key) = execution_plan_cache_key_from_responses_request(request)
            && let Some(cached) = load_cached_execution_plan(cache_key.as_str(), schema)
        {
            value = cached;
        }
        if response_format_targets_execution_plan(
            request.text.as_ref().and_then(|text| text.format.as_ref()),
        ) && execution_plan_is_blank(&value)
        {
            fill_execution_plan_steps_from_context(&mut value, request_context.as_str());
        }
        serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string())
    } else if responses_request_targets_signal_synthesis_output(request) {
        signal_synthesis_degraded_payload(reason.as_str()).to_string()
    } else if responses_request_expects_json(request) {
        json!({
            "status": "degraded",
            "decision": "hold",
            "action": "hold",
            "signal": "neutral",
            "confidence": 0.0,
            "should_trade": false,
            "orders": [],
            "trades": [],
            "risk": "provider_unavailable",
            "reason": reason,
        })
        .to_string()
    } else {
        format!(
            "HOLD / NO_TRADE: Gail returned a degraded response because upstream providers were unavailable. Reason: {reason}."
        )
    };

    let response = degraded_openai_completion_response(text, reason);
    Some((request.model.trim().to_string(), response))
}

fn transient_openai_fallback_reason(error: &GailError) -> Option<String> {
    match error {
        GailError::Upstream {
            message,
            status,
            quota,
            timeout,
            ..
        } => {
            if *quota {
                return None;
            }
            let status_is_transient = status
                .map(|code| code.as_u16())
                .is_some_and(|code| matches!(code, 502 | 503 | 504));
            if *timeout || status_is_transient || message_indicates_transient_upstream(message) {
                return Some(truncate_openai_reason(message));
            }
            None
        }
        GailError::Reqwest(err) => {
            let text = err.to_string();
            if err.is_timeout() || message_indicates_transient_upstream(&text) {
                Some(truncate_openai_reason(text))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn message_indicates_transient_upstream(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("local ollama request queue is saturated")
        || lowered.contains("local model service is saturated")
        || lowered.contains("adaptive backoff")
        || lowered.contains("upstream error")
        || lowered.contains("gateway timeout")
        || lowered.contains("bad gateway")
        || lowered.contains("connection error")
        || lowered.contains("error sending request")
        || lowered.contains("timed out")
        || lowered.contains("timeout")
        || lowered.contains("status 502")
        || lowered.contains("status 503")
        || lowered.contains("status 504")
        || lowered.contains("http 502")
        || lowered.contains("http 503")
        || lowered.contains("http 504")
}

fn chat_request_expects_json(request: &OpenAIChatCompletionRequest) -> bool {
    if response_format_system_hint(request.response_format.as_ref()).is_some()
        || tool_call_system_hint(request.tools.as_ref()).is_some()
    {
        return true;
    }
    let mut context = String::new();
    if let Some(instructions) = request.instructions.as_deref() {
        context.push_str(instructions);
        context.push('\n');
    }
    for message in &request.messages {
        context.push_str(&message.flattened_text());
        context.push('\n');
    }
    let lowered = context.to_ascii_lowercase();
    lowered.contains("json")
        || lowered.contains("managertoolcall")
        || (lowered.contains("tool_name") && lowered.contains("arguments"))
}

fn responses_request_expects_json(request: &OpenAIResponseRequest) -> bool {
    if response_format_system_hint(request.text.as_ref().and_then(|text| text.format.as_ref()))
        .is_some()
    {
        return true;
    }
    let lowered = request.input.to_string().to_ascii_lowercase();
    lowered.contains("json")
}

fn prompt_requests_signal_synthesis_output(context: &str) -> bool {
    let lowered = context.to_ascii_lowercase();
    lowered.contains("signalsynthesisoutput")
        || (lowered.contains("synthesized_signals")
            && lowered.contains("market_outlook")
            && lowered.contains("summary"))
}

fn prompt_requests_manager_tool_call(context: &str) -> bool {
    let lowered = context.to_ascii_lowercase();
    let has_shape = lowered.contains("tool_name") && lowered.contains("arguments");
    let manager_markers = [
        "managertoolcall",
        "run_agent",
        "run_debate",
        "finish",
        "agent_name",
        "debator_agent_names",
        "judge_agent_name",
        "team execution manager",
    ];
    lowered.contains("managertoolcall")
        || (has_shape
            && manager_markers
                .iter()
                .any(|marker| lowered.contains(marker)))
}

fn responses_request_targets_signal_synthesis_output(request: &OpenAIResponseRequest) -> bool {
    let mut context = String::new();
    if let Some(instructions) = request.instructions.as_deref() {
        context.push_str(instructions);
        context.push('\n');
    }
    if let Some(format) = request.text.as_ref().and_then(|text| text.format.as_ref())
        && let Ok(serialized) = serde_json::to_string(format)
    {
        context.push_str(&serialized);
        context.push('\n');
    }
    context.push_str(&request.input.to_string());
    prompt_requests_signal_synthesis_output(&context)
}

fn signal_synthesis_degraded_payload(reason: &str) -> Value {
    json!({
        "synthesized_signals": [
            {
                "asset": "MARKET",
                "direction": "neutral",
                "strength": 0.0,
                "consensus_level": "weak",
                "trading_instruction": "Hold / no trade while provider health recovers."
            }
        ],
        "market_outlook": "neutral",
        "summary": format!(
            "Degraded fallback: providers unavailable or in adaptive backoff ({reason})."
        )
    })
}

fn maybe_cache_execution_plan_from_chat_success(
    request: &OpenAIChatCompletionRequest,
    response: &CompletionResponse,
) {
    if response.model.eq_ignore_ascii_case("degraded_safety") {
        return;
    }
    let Some(format) = request.response_format.as_ref() else {
        return;
    };
    maybe_cache_execution_plan_response(
        response.text.as_str(),
        Some(format),
        execution_plan_cache_key_from_chat_request(request),
    );
}

fn maybe_cache_execution_plan_from_responses_success(
    request: &OpenAIResponseRequest,
    response: &CompletionResponse,
) {
    if response.model.eq_ignore_ascii_case("degraded_safety") {
        return;
    }
    let Some(format) = request.text.as_ref().and_then(|text| text.format.as_ref()) else {
        return;
    };
    maybe_cache_execution_plan_response(
        response.text.as_str(),
        Some(format),
        execution_plan_cache_key_from_responses_request(request),
    );
}

fn maybe_cache_execution_plan_response(
    response_text: &str,
    format: Option<&OpenAIResponseFormat>,
    cache_key: Option<String>,
) {
    if !response_format_targets_execution_plan(format) {
        return;
    }
    let Some(cache_key) = cache_key else {
        return;
    };
    let Some(schema) = schema_value_from_response_format(format) else {
        return;
    };
    let Some(value) = extract_json_value(response_text) else {
        return;
    };
    if execution_plan_is_blank(&value) {
        return;
    }
    if !execution_plan_has_steps(&value) {
        return;
    }
    if !json_matches_object_schema_requirements(schema, &value) {
        return;
    }
    store_cached_execution_plan(cache_key, value);
}

fn schema_value_from_response_format(format: Option<&OpenAIResponseFormat>) -> Option<&Value> {
    let format = format?;
    let schema = format.json_schema.as_ref()?;
    if let Some(schema_value) = schema.get("schema") {
        Some(schema_value)
    } else {
        Some(schema)
    }
}

fn minimal_json_from_schema(schema: &Value) -> Option<Value> {
    minimal_json_from_schema_inner(schema, schema, 0)
}

fn minimal_json_from_schema_inner(root: &Value, schema: &Value, depth: usize) -> Option<Value> {
    if depth > 24 {
        return Some(Value::Null);
    }

    if let Some(reference) = schema.get("$ref").and_then(Value::as_str)
        && reference.starts_with("#/")
        && let Some(target) = root.pointer(&reference[1..])
    {
        return minimal_json_from_schema_inner(root, target, depth + 1);
    }

    if let Some(value) = schema.get("const") {
        return Some(value.clone());
    }
    if let Some(value) = schema
        .get("enum")
        .and_then(Value::as_array)
        .and_then(|items| items.first())
    {
        return Some(value.clone());
    }
    if let Some(default) = schema.get("default") {
        return Some(default.clone());
    }
    if let Some(any_of) = schema.get("anyOf").and_then(Value::as_array)
        && let Some(first) = any_of.first()
    {
        return minimal_json_from_schema_inner(root, first, depth + 1);
    }
    if let Some(one_of) = schema.get("oneOf").and_then(Value::as_array)
        && let Some(first) = one_of.first()
    {
        return minimal_json_from_schema_inner(root, first, depth + 1);
    }
    if let Some(all_of) = schema.get("allOf").and_then(Value::as_array)
        && let Some(first) = all_of.first()
    {
        return minimal_json_from_schema_inner(root, first, depth + 1);
    }

    let mut selected_type = schema
        .get("type")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    if selected_type.is_none()
        && let Some(types) = schema.get("type").and_then(Value::as_array)
    {
        selected_type = types
            .iter()
            .filter_map(Value::as_str)
            .find(|kind| *kind != "null")
            .map(ToOwned::to_owned);
    }
    if selected_type.is_none()
        && (schema.get("properties").is_some() || schema.get("required").is_some())
    {
        selected_type = Some("object".to_string());
    }

    match selected_type.as_deref().unwrap_or("object") {
        "object" => {
            let properties = schema
                .get("properties")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let required = schema
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();

            let mut object = serde_json::Map::new();
            for key in required.iter().filter_map(Value::as_str) {
                if let Some(prop_schema) = properties.get(key) {
                    if let Some(value) =
                        minimal_json_from_schema_inner(root, prop_schema, depth + 1)
                    {
                        object.insert(key.to_string(), value);
                    }
                } else if key.eq_ignore_ascii_case("steps") {
                    object.insert(key.to_string(), Value::Array(Vec::new()));
                }
            }
            Some(Value::Object(object))
        }
        "array" => Some(Value::Array(Vec::new())),
        "boolean" => Some(Value::Bool(false)),
        "integer" => Some(Value::from(0)),
        "number" => Some(Value::from(0.0)),
        "string" => Some(Value::String(String::new())),
        "null" => Some(Value::Null),
        _ => Some(Value::Null),
    }
}

fn response_format_targets_execution_plan(format: Option<&OpenAIResponseFormat>) -> bool {
    let Some(format) = format else {
        return false;
    };
    let Some(json_schema) = format.json_schema.as_ref() else {
        return false;
    };
    if json_schema
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| name.eq_ignore_ascii_case("executionplan"))
    {
        return true;
    }
    let schema = json_schema.get("schema").unwrap_or(json_schema);
    schema_value_looks_like_execution_plan(schema)
}

fn response_format_expects_json(format: Option<&OpenAIResponseFormat>) -> bool {
    let Some(format) = format else {
        return false;
    };
    let kind = format
        .format_type
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    matches!(kind.as_str(), "json_object" | "json_schema") || format.json_schema.is_some()
}

fn schema_value_looks_like_execution_plan(schema: &Value) -> bool {
    if schema
        .get("title")
        .and_then(Value::as_str)
        .is_some_and(|title| title.eq_ignore_ascii_case("executionplan"))
    {
        return true;
    }
    let has_steps_property = schema
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|properties| properties.contains_key("steps"));
    let required_steps = schema
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|required| {
            required
                .iter()
                .filter_map(Value::as_str)
                .any(|key| key == "steps")
        });
    has_steps_property && required_steps
}

fn execution_plan_steps_len(value: &Value) -> Option<usize> {
    value
        .as_object()
        .and_then(|object| object.get("steps"))
        .and_then(Value::as_array)
        .map(Vec::len)
}

fn execution_plan_is_blank(value: &Value) -> bool {
    execution_plan_steps_len(value).is_some_and(|len| len == 0)
}

fn execution_plan_has_steps(value: &Value) -> bool {
    execution_plan_steps_len(value).is_some_and(|len| len > 0)
}

fn fill_execution_plan_steps_from_context(value: &mut Value, context: &str) -> bool {
    let Some(object) = value.as_object_mut() else {
        return false;
    };
    let Some(steps) = execution_plan_steps_from_context(context) else {
        return false;
    };
    object.insert("steps".to_string(), Value::Array(steps));
    true
}

fn execution_plan_steps_from_context(context: &str) -> Option<Vec<Value>> {
    let agents_section = extract_labeled_section(
        context,
        "Agents:",
        &["Relations:", "Initial Data:", "Instructions:"],
    )?;
    let names = extract_named_values_from_section(agents_section, "name");
    let channels = extract_named_values_from_section(agents_section, "channel");

    let mut ordered_agents = Vec::new();
    let mut seen_agents = HashSet::new();
    let mut channel_to_agent = HashMap::new();
    for (index, name) in names.into_iter().enumerate() {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let dedupe_key = trimmed.to_ascii_lowercase();
        if seen_agents.insert(dedupe_key) {
            ordered_agents.push(trimmed.to_string());
        }
        if let Some(channel) = channels.get(index) {
            let channel_name = channel.trim();
            if !channel_name.is_empty() {
                channel_to_agent.insert(channel_name.to_ascii_lowercase(), trimmed.to_string());
            }
        }
    }

    if ordered_agents.is_empty() {
        return None;
    }

    let mut dependencies: HashMap<String, Vec<String>> = HashMap::new();
    if let Some(relations_section) =
        extract_labeled_section(context, "Relations:", &["Initial Data:", "Instructions:"])
    {
        let sources = extract_named_values_from_section(relations_section, "source");
        let targets = extract_named_values_from_section(relations_section, "target");
        for (source, target) in sources.into_iter().zip(targets) {
            let source_key = source.trim().to_ascii_lowercase();
            let target_key = target.trim().to_ascii_lowercase();
            let Some(source_agent) = channel_to_agent.get(source_key.as_str()) else {
                continue;
            };
            let Some(target_agent) = channel_to_agent.get(target_key.as_str()) else {
                continue;
            };
            let wait_for = dependencies.entry(target_agent.clone()).or_default();
            if !wait_for.iter().any(|existing| existing == source_agent) {
                wait_for.push(source_agent.clone());
            }
        }
    }

    let mut steps = Vec::with_capacity(ordered_agents.len());
    let mut previous_agent: Option<String> = None;
    for agent_name in ordered_agents {
        let mut wait_for = dependencies.remove(agent_name.as_str()).unwrap_or_default();
        if wait_for.is_empty()
            && let Some(previous) = previous_agent.as_ref()
        {
            wait_for.push(previous.clone());
        }
        let current_agent = agent_name.clone();
        steps.push(json!({
            "agent_name": agent_name,
            "instructions": [],
            "wait_for": wait_for,
            "skip": false,
            "step_type": "agent",
            "debate_config": null,
        }));
        previous_agent = Some(current_agent);
    }

    Some(steps)
}

fn json_matches_object_schema_requirements(schema: &Value, value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };

    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !object.contains_key(key) {
                return false;
            }
        }
    }

    if schema
        .get("additionalProperties")
        .and_then(Value::as_bool)
        .is_some_and(|enabled| !enabled)
        && let Some(properties) = schema.get("properties").and_then(Value::as_object)
    {
        for key in object.keys() {
            if !properties.contains_key(key) {
                return false;
            }
        }
    }

    object.get("steps").is_none_or(Value::is_array)
}

fn execution_plan_cache_key_from_chat_request(
    request: &OpenAIChatCompletionRequest,
) -> Option<String> {
    if !response_format_targets_execution_plan(request.response_format.as_ref()) {
        return None;
    }
    execution_plan_cache_key_from_context(openai_chat_request_context_text(request).as_str())
}

fn execution_plan_cache_key_from_responses_request(
    request: &OpenAIResponseRequest,
) -> Option<String> {
    if !response_format_targets_execution_plan(
        request.text.as_ref().and_then(|text| text.format.as_ref()),
    ) {
        return None;
    }
    execution_plan_cache_key_from_context(openai_responses_request_context_text(request).as_str())
}

fn openai_chat_request_context_text(request: &OpenAIChatCompletionRequest) -> String {
    let mut context = String::new();
    if let Some(instructions) = request.instructions.as_deref() {
        context.push_str(instructions);
        context.push('\n');
    }
    for message in &request.messages {
        context.push_str(&message.flattened_text());
        context.push('\n');
    }
    context
}

fn openai_responses_request_context_text(request: &OpenAIResponseRequest) -> String {
    let mut context = String::new();
    if let Some(instructions) = request.instructions.as_deref() {
        context.push_str(instructions);
        context.push('\n');
    }
    append_json_string_values(&request.input, &mut context);
    context
}

fn append_json_string_values(value: &Value, context: &mut String) {
    match value {
        Value::String(text) => {
            context.push_str(text);
            context.push('\n');
        }
        Value::Array(items) => {
            for item in items {
                append_json_string_values(item, context);
            }
        }
        Value::Object(map) => {
            for item in map.values() {
                append_json_string_values(item, context);
            }
        }
        _ => {}
    }
}

fn execution_plan_cache_key_from_context(context: &str) -> Option<String> {
    let team = extract_labeled_line_value(context, "Team:")?;
    let agents_section = extract_labeled_section(
        context,
        "Agents:",
        &["Relations:", "Initial Data:", "Instructions:"],
    )?;
    let mut agent_names = extract_named_values_from_section(agents_section, "name")
        .into_iter()
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    agent_names.sort();
    agent_names.dedup();
    if agent_names.is_empty() {
        return None;
    }
    Some(format!(
        "team={}|agents={}",
        team.trim().to_ascii_lowercase(),
        agent_names.join(",")
    ))
}

fn extract_labeled_line_value(text: &str, label: &str) -> Option<String> {
    let start = text.find(label)?;
    let remainder = &text[start + label.len()..];
    let value = remainder
        .split(['\n', '\r', '\\', '"'])
        .next()
        .unwrap_or_default()
        .trim();
    (!value.is_empty()).then(|| value.to_string())
}

fn extract_labeled_section<'a>(
    text: &'a str,
    label: &str,
    end_markers: &[&str],
) -> Option<&'a str> {
    let start = text.find(label)?;
    let after_label = &text[start + label.len()..];
    let mut end = after_label.len();
    for marker in end_markers {
        if let Some(position) = after_label.find(marker) {
            end = end.min(position);
        }
    }
    Some(after_label[..end].trim())
}

fn extract_named_values_from_section(section: &str, field_name: &str) -> Vec<String> {
    let needle = format!("\"{field_name}\"");
    section
        .split(needle.as_str())
        .skip(1)
        .filter_map(|tail| {
            let (_, after_colon) = tail.split_once(':')?;
            let (_, after_start_quote) = after_colon.split_once('"')?;
            let (value, _) = after_start_quote.split_once('"')?;
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        })
        .collect()
}

fn load_cached_execution_plan(cache_key: &str, schema: &Value) -> Option<Value> {
    let cached = {
        let cache = EXECUTION_PLAN_CACHE.lock().ok()?;
        cache.get(cache_key).cloned()?
    };
    if !execution_plan_has_steps(&cached) {
        return None;
    }
    if !json_matches_object_schema_requirements(schema, &cached) {
        return None;
    }
    Some(cached)
}

fn store_cached_execution_plan(cache_key: String, execution_plan: Value) {
    let Ok(mut cache) = EXECUTION_PLAN_CACHE.lock() else {
        return;
    };
    if cache.len() >= EXECUTION_PLAN_CACHE_MAX_ENTRIES
        && !cache.contains_key(cache_key.as_str())
        && let Some(evicted_key) = cache.keys().next().cloned()
    {
        cache.remove(evicted_key.as_str());
    }
    cache.insert(cache_key, execution_plan);
}

fn degraded_openai_completion_response(text: String, reason: String) -> CompletionResponse {
    let request_id = format!("degraded_{}", Uuid::new_v4().simple());
    CompletionResponse {
        request_id,
        text,
        provider: "gail".to_string(),
        model: "degraded_safety".to_string(),
        latency_ms: 0,
        processing_time_estimate_ms: None,
        usage: None,
        trace: None,
        raw: Some(json!({
            "selected_source": "degraded_openai_gateway_fallback",
            "reason": reason,
            "safety_action": "hold_no_trade",
        })),
        tool_calls: None,
        reasoning_content: None,
        finish_reason: None,
    }
}

fn truncate_openai_reason(reason: impl AsRef<str>) -> String {
    reason.as_ref().trim().chars().take(220).collect::<String>()
}

fn openai_error_response(error: GailError) -> Response {
    let status = openai_error_status(&error);
    let body = json!({
        "error": {
            "message": openai_error_message(&error),
            "type": openai_error_type(&error),
            "param": Value::Null,
            "code": openai_error_code(&error),
        }
    });
    let mut response = (status, Json(body)).into_response();
    if let Some(seconds) = error.retry_after_seconds() {
        response.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from(seconds),
        );
    }
    response
}

fn openai_error_status(error: &GailError) -> StatusCode {
    match error {
        GailError::BadRequest(_) | GailError::Multipart(_) => StatusCode::BAD_REQUEST,
        GailError::Unauthorized => StatusCode::UNAUTHORIZED,
        GailError::NotFound(_) => StatusCode::NOT_FOUND,
        GailError::InvalidConfig(_) => StatusCode::INTERNAL_SERVER_ERROR,
        GailError::Upstream { quota: true, .. } => StatusCode::TOO_MANY_REQUESTS,
        GailError::Upstream { timeout: true, .. } => StatusCode::GATEWAY_TIMEOUT,
        GailError::Upstream {
            status: Some(status),
            ..
        } => *status,
        GailError::Upstream { .. } => StatusCode::BAD_GATEWAY,
        GailError::Io(_) | GailError::Json(_) | GailError::Yaml(_) | GailError::Reqwest(_) => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    }
}

fn openai_error_message(error: &GailError) -> String {
    match error {
        GailError::BadRequest(message)
        | GailError::NotFound(message)
        | GailError::InvalidConfig(message) => message.to_string(),
        GailError::Unauthorized => "unauthorized".to_string(),
        GailError::Multipart(message) => message.clone(),
        GailError::Upstream { message, .. } => message.clone(),
        _ => error.to_string(),
    }
}

fn openai_error_type(error: &GailError) -> &'static str {
    match error {
        GailError::Unauthorized => "authentication_error",
        GailError::BadRequest(_) | GailError::Multipart(_) | GailError::NotFound(_) => {
            "invalid_request_error"
        }
        GailError::Upstream { quota: true, .. } => "rate_limit_error",
        GailError::Upstream { .. } => "api_error",
        _ => "server_error",
    }
}

fn openai_error_code(error: &GailError) -> Option<String> {
    match error {
        GailError::Unauthorized => Some("unauthorized".to_string()),
        GailError::Upstream { provider, .. } => Some(provider.clone()),
        _ => None,
    }
}

pub async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::to_bytes, http::Request};
    use tempfile::tempdir;
    use tower::ServiceExt;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_string_contains, method, path},
    };

    use crate::config::{ApiTokenConfig, GailConfig, ProviderProfile, SpecialistProfile};

    // These tests must prove that the one-second automation cap cancels a
    // genuinely slow upstream request. Keep the assertion ceiling below the
    // synthetic upstream delay, while allowing scheduler overhead on loaded
    // ARM self-hosted runners that execute the full test suite in parallel.
    const AUTOMATION_TIMEOUT_TEST_UPSTREAM_DELAY: std::time::Duration =
        std::time::Duration::from_secs(15);
    const AUTOMATION_TIMEOUT_TEST_MAX_ELAPSED: std::time::Duration =
        std::time::Duration::from_secs(8);

    async fn test_service_with_config(mut config: GailConfig) -> GailService {
        crate::providers::ollama::reset_test_runtime_state().await;
        config.security.allow_unauthenticated_health = false;
        let test_state_root =
            std::env::temp_dir().join(format!("gail-test-state-{}", uuid::Uuid::new_v4()));
        config.storage.metrics_path = test_state_root
            .join("provider_metrics.json")
            .display()
            .to_string();
        config.trainer.output_root = test_state_root.join("training").display().to_string();
        config.storage.adaptive_schema_path = std::env::temp_dir()
            .join(format!(
                "gail-test-adaptive-schema-{}.json",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .to_string();
        config.storage.api_issues_path = std::env::temp_dir()
            .join(format!(
                "gail-test-api-issues-{}.json",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .to_string();
        // Direct-completion tests write audit records. Keep those records out
        // of the tracked development ledger so repeatable test runs do not
        // mutate repository runtime data.
        config.storage.llm_ledger_path = std::env::temp_dir()
            .join(format!(
                "gail-test-llm-ledger-{}.jsonl",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .to_string();
        config.storage.postgres_dsn = None;
        config.security.api_tokens.push(ApiTokenConfig {
            client_id: "test".to_string(),
            token: "secret".to_string(),
            scopes: vec!["*".to_string()],
        });
        GailService::new(config).await.expect("service")
    }

    /// Default config whose `security.allowed_request_endpoints` admits the
    /// given mock servers, for tests that name a provider `base_url` in the
    /// request (GAIL-G01).
    fn config_allowing_request_endpoints(endpoints: &[String]) -> GailConfig {
        let mut config = GailConfig::default();
        config.security.allowed_request_endpoints = endpoints.to_vec();
        config
    }

    async fn read_json(response: Response) -> Value {
        let status = response.status();
        assert!(status.is_success(), "unexpected status: {status}");
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        serde_json::from_slice(&bytes).expect("json")
    }

    // ----- Agentic chat completions -----

    fn agentic_llamacpp_profile(name: &str, model: &str, base_url: &str) -> ProviderProfile {
        ProviderProfile {
            name: name.to_string(),
            provider_type: "openai".to_string(),
            model: Some(model.to_string()),
            api_key: Some("llamacpp-local".to_string()),
            base_url: Some(base_url.to_string()),
            ..ProviderProfile::default()
        }
    }

    async fn agentic_backend(model: &str, reply: Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": model}]})),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
        server
    }

    fn agentic_reply(model: &str, message: Value, finish_reason: &str) -> Value {
        json!({
            "id": "chatcmpl-agentic",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16}
        })
    }

    async fn forwarded_chat_bodies(server: &MockServer) -> Vec<Value> {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path().ends_with("/chat/completions"))
            .filter_map(|request| serde_json::from_slice::<Value>(&request.body).ok())
            // Gail's readiness probe is not part of the exchange under test.
            .filter(|body| !body.to_string().contains("You are a readiness probe"))
            .collect()
    }

    async fn post_openai_chat(
        service: GailService,
        headers: &[(&str, &str)],
        body: Value,
    ) -> Response {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer secret")
            .header("content-type", "application/json");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        build_router(service)
            .oneshot(
                builder
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .expect("response")
    }

    fn lookup_tool() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look a term up.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
            }
        })
    }

    #[tokio::test]
    async fn openai_chat_tool_call_round_trip_is_native() {
        let call = json!({
            "id": "call_2",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\":\"llama.cpp\"}"}
        });
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({"role": "assistant", "content": null, "tool_calls": [call.clone()]}),
                "tool_calls",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![agentic_llamacpp_profile(
                "LlamaCppSM00",
                "qwen3.5:9b",
                &backend.uri(),
            )],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let response = post_openai_chat(
            service,
            &[("x-gail-session-id", "solver-session-7")],
            json!({
                "model": "gail-auto",
                "tools": [lookup_tool()],
                "tool_choice": "auto",
                "messages": [
                    {"role": "user", "content": "Look up gail, then llama.cpp."},
                    {"role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"query\":\"gail\"}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "Gail routes LLM calls."}
                ]
            }),
        )
        .await;
        let payload = read_json(response).await;

        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{payload}");
        assert_eq!(choice["message"]["content"], Value::Null);
        assert_eq!(choice["message"]["tool_calls"], json!([call]));

        let bodies = forwarded_chat_bodies(&backend).await;
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        let forwarded = &bodies[0];
        assert_eq!(forwarded["tools"][0]["function"]["name"], "lookup");
        assert_eq!(forwarded["tool_choice"], "auto");
        assert_eq!(forwarded["prompt_cache_key"], "solver-session-7");
        assert!(forwarded.get("response_format").is_none(), "{forwarded}");
        let messages = forwarded["messages"].as_array().expect("messages");
        assert!(
            messages.iter().all(|message| !message["content"]
                .as_str()
                .unwrap_or_default()
                .contains("\"tool_name\"")),
            "the text tool hint must not reach a native provider: {forwarded}"
        );
        let assistant = messages
            .iter()
            .find(|message| message["role"] == "assistant")
            .expect("assistant turn");
        assert_eq!(assistant["content"], Value::Null);
        assert_eq!(assistant["tool_calls"][0]["id"], "call_1");
        let tool = messages
            .iter()
            .find(|message| message["role"] == "tool")
            .expect("tool turn");
        assert_eq!(tool["tool_call_id"], "call_1");
    }

    #[tokio::test]
    async fn openai_chat_tools_fall_back_to_text_emulation_when_disabled() {
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({
                    "role": "assistant",
                    "content": "{\"tool_name\":\"lookup\",\"arguments\":{\"query\":\"gail\"}}"
                }),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![ProviderProfile {
                supports_native_tools: Some(false),
                ..agentic_llamacpp_profile("LlamaCppSM00", "qwen3.5:9b", &backend.uri())
            }],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let response = post_openai_chat(
            service,
            &[],
            json!({
                "model": "gail-auto",
                "tools": [lookup_tool()],
                "messages": [
                    {"role": "user", "content": "Look up gail."},
                    {"role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"query\":\"x\"}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "nothing"}
                ]
            }),
        )
        .await;
        let payload = read_json(response).await;

        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{payload}");
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        let forwarded = &forwarded_chat_bodies(&backend).await[0];
        assert!(forwarded.get("tools").is_none(), "{forwarded}");
        let messages = forwarded["messages"].as_array().expect("messages");
        assert!(
            messages.iter().all(|message| message["role"] != "tool"),
            "tool history must be rendered as text: {forwarded}"
        );
        assert!(
            messages.iter().any(|message| message["content"]
                .as_str()
                .unwrap_or_default()
                .contains("\"tool_name\"")),
            "the emulation hint must be present: {forwarded}"
        );
    }

    fn octobot_tool_request() -> Value {
        json!({
            "model": "gail-auto",
            "tools": [lookup_tool()],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "You are OctoBot's trading assistant."},
                {"role": "user", "content": "Should I buy BTC/USDT now? Look up the market data first."}
            ]
        })
    }

    #[tokio::test]
    async fn octobot_trading_tool_requests_keep_text_emulation_by_default() {
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({
                    "role": "assistant",
                    "content": "{\"tool_name\":\"lookup\",\"arguments\":{\"query\":\"BTC/USDT\"}}"
                }),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![agentic_llamacpp_profile(
                "LlamaCppSM00",
                "qwen3.5:9b",
                &backend.uri(),
            )],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let payload = read_json(post_openai_chat(service, &[], octobot_tool_request()).await).await;

        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{payload}");
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        let forwarded = &forwarded_chat_bodies(&backend).await[0];
        assert!(forwarded.get("tools").is_none(), "{forwarded}");
        assert!(forwarded.get("tool_choice").is_none(), "{forwarded}");
        assert_eq!(forwarded["response_format"], json!({"type": "json_object"}));
        assert_eq!(
            forwarded["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
        let system = forwarded["messages"][0]["content"]
            .as_str()
            .unwrap_or_default();
        assert!(system.contains("\"tool_name\""), "{forwarded}");
        assert!(system.ends_with("/no_think"), "{forwarded}");
    }

    #[tokio::test]
    async fn trading_native_tools_are_a_configuration_opt_in() {
        let call = json!({
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\":\"BTC/USDT\"}"}
        });
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({"role": "assistant", "content": null, "tool_calls": [call.clone()]}),
                "tool_calls",
            ),
        )
        .await;
        let mut config = GailConfig {
            providers: vec![agentic_llamacpp_profile(
                "LlamaCppSM00",
                "qwen3.5:9b",
                &backend.uri(),
            )],
            ..GailConfig::default()
        };
        config.orchestration.native_tools_workloads = vec![
            "interactive".to_string(),
            "solver".to_string(),
            "trading".to_string(),
        ];
        let service = test_service_with_config(config).await;

        let payload = read_json(post_openai_chat(service, &[], octobot_tool_request()).await).await;

        assert_eq!(
            payload["choices"][0]["message"]["tool_calls"],
            json!([call])
        );
        let forwarded = &forwarded_chat_bodies(&backend).await[0];
        assert_eq!(
            forwarded["tools"][0]["function"]["name"], "lookup",
            "{forwarded}"
        );
        assert!(forwarded.get("response_format").is_none(), "{forwarded}");
    }

    #[tokio::test]
    async fn openai_chat_forwards_json_schema_natively() {
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({"role": "assistant", "content": "{\"verdict\":\"ok\"}"}),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![agentic_llamacpp_profile(
                "LlamaCppSM00",
                "qwen3.5:9b",
                &backend.uri(),
            )],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;
        let schema = json!({
            "type": "object",
            "properties": {"verdict": {"type": "string"}},
            "required": ["verdict"]
        });

        let response = post_openai_chat(
            service,
            &[],
            json!({
                "model": "gail-auto",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "verdict", "strict": true, "schema": schema}
                },
                "messages": [{"role": "user", "content": "Give a verdict."}]
            }),
        )
        .await;
        let payload = read_json(response).await;
        assert_eq!(
            payload["choices"][0]["message"]["content"],
            "{\"verdict\":\"ok\"}"
        );

        let forwarded = &forwarded_chat_bodies(&backend).await[0];
        assert_eq!(forwarded["response_format"]["type"], "json_schema");
        assert_eq!(
            forwarded["response_format"]["json_schema"]["name"],
            "verdict"
        );
        assert_eq!(
            forwarded["response_format"]["json_schema"]["schema"],
            schema
        );
    }

    #[tokio::test]
    async fn openai_chat_thinking_is_opt_in_and_returned_separately() {
        let backend = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({
                    "role": "assistant",
                    "reasoning_content": "Two plus two is four.",
                    "content": "4"
                }),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![agentic_llamacpp_profile(
                "LlamaCppSM00",
                "qwen3.5:9b",
                &backend.uri(),
            )],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let thinking = read_json(
            post_openai_chat(
                service.clone(),
                &[],
                json!({
                    "model": "gail-auto",
                    "reasoning_effort": "high",
                    "messages": [
                        {"role": "system", "content": "Answer briefly."},
                        {"role": "user", "content": "What is 2+2?"}
                    ]
                }),
            )
            .await,
        )
        .await;
        assert_eq!(thinking["choices"][0]["message"]["content"], "4");
        assert_eq!(
            thinking["choices"][0]["message"]["reasoning_content"],
            "Two plus two is four."
        );

        let plain = read_json(
            post_openai_chat(
                service,
                &[],
                json!({
                    "model": "gail-auto",
                    "messages": [
                        {"role": "system", "content": "Answer briefly."},
                        {"role": "user", "content": "What is 3+3?"}
                    ]
                }),
            )
            .await,
        )
        .await;
        assert_eq!(plain["choices"][0]["message"]["content"], "4");

        let bodies = forwarded_chat_bodies(&backend).await;
        assert_eq!(bodies.len(), 2, "{bodies:?}");
        let system_text = |body: &Value| {
            body["messages"]
                .as_array()
                .and_then(|messages| messages.iter().find(|m| m["role"] == "system"))
                .and_then(|message| message["content"].as_str())
                .unwrap_or_default()
                .to_string()
        };
        assert_eq!(bodies[0]["chat_template_kwargs"]["enable_thinking"], true);
        assert!(
            !system_text(&bodies[0]).contains("/no_think"),
            "{}",
            bodies[0]
        );
        assert_eq!(bodies[1]["chat_template_kwargs"]["enable_thinking"], false);
        assert!(
            system_text(&bodies[1]).contains("/no_think"),
            "{}",
            bodies[1]
        );
    }

    #[tokio::test]
    async fn openai_models_report_capabilities_and_workloads() {
        let config = GailConfig {
            providers: vec![
                ProviderProfile {
                    context_window_tokens: Some(16_384),
                    workloads: Some(vec!["trading".to_string(), "interactive".to_string()]),
                    ..agentic_llamacpp_profile(
                        "LlamaCppN1SDP",
                        "qwen3.5:27b",
                        "http://192.168.1.80:8080/v1",
                    )
                },
                ProviderProfile {
                    context_window_tokens: Some(65_536),
                    ..agentic_llamacpp_profile(
                        "LlamaCppQC01",
                        "qwen3.5:9b",
                        "http://192.168.1.81:8080/v1",
                    )
                },
            ],
            ..GailConfig::default()
        };
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let card = |id: &str| {
            payload["data"]
                .as_array()
                .and_then(|cards| cards.iter().find(|card| card["id"] == id))
                .cloned()
                .unwrap_or_else(|| panic!("missing card {id}: {payload}"))
        };

        let n1sdp = card("openai/qwen3.5:27b")["capabilities"].clone();
        let qc01 = card("qwen3.5:9b")["capabilities"].clone();
        for capabilities in [&n1sdp, &qc01] {
            assert_eq!(capabilities["native_tools"], true, "{capabilities}");
            assert_eq!(capabilities["json_schema"], true, "{capabilities}");
            assert_eq!(capabilities["thinking"], true, "{capabilities}");
            assert!(capabilities["context_window_tokens"].as_u64().is_some());
        }
        assert_eq!(n1sdp["workloads"], json!(["interactive", "trading"]));
        assert_eq!(
            qc01["workloads"],
            json!(["interactive", "solver", "trading"])
        );

        let gateway = card("gail-auto")["capabilities"].clone();
        assert_eq!(
            gateway["workloads"],
            json!(["interactive", "solver", "trading"])
        );
        assert_eq!(
            gateway["context_window_tokens"], n1sdp["context_window_tokens"],
            "gail-auto reports the smallest window across its pool"
        );
        assert_eq!(
            gateway["by_workload"]["solver"]["context_window_tokens"],
            qc01["context_window_tokens"],
            "solver work never reaches the restricted provider: {gateway}"
        );
        assert_eq!(
            gateway["by_workload"]["trading"]["context_window_tokens"],
            n1sdp["context_window_tokens"]
        );
        // Trading keeps the text emulation by default.
        assert_eq!(gateway["by_workload"]["solver"]["native_tools"], true);
        assert_eq!(gateway["by_workload"]["trading"]["native_tools"], false);
        assert_eq!(gateway["by_workload"]["trading"]["json_schema"], false);
        assert_eq!(gateway["by_workload"]["trading"]["thinking"], false);
    }

    #[tokio::test]
    async fn openai_chat_bare_model_name_skips_restricted_replica() {
        // `find_profile_for_model` pins the first profile by name
        // (LlamaCppN1SDP); solver work must still be served by the allowed
        // replica of the same model, never by the restricted one.
        let n1sdp = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({"role": "assistant", "content": "from n1sdp"}),
                "stop",
            ),
        )
        .await;
        let qc01 = agentic_backend(
            "qwen3.5:9b",
            agentic_reply(
                "qwen3.5:9b",
                json!({"role": "assistant", "content": "from qc01"}),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![
                ProviderProfile {
                    workloads: Some(vec!["trading".to_string(), "interactive".to_string()]),
                    preferred: true,
                    ..agentic_llamacpp_profile("LlamaCppN1SDP", "qwen3.5:9b", &n1sdp.uri())
                },
                agentic_llamacpp_profile("LlamaCppQC01", "qwen3.5:9b", &qc01.uri()),
            ],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let payload = read_json(
            post_openai_chat(
                service,
                &[],
                json!({
                    "model": "qwen3.5:9b",
                    "workflow": "project_solver",
                    "messages": [{"role": "user", "content": "Plan the code solution."}]
                }),
            )
            .await,
        )
        .await;

        assert_eq!(payload["choices"][0]["message"]["content"], "from qc01");
        assert!(forwarded_chat_bodies(&n1sdp).await.is_empty());
    }

    #[tokio::test]
    async fn openai_chat_named_restricted_provider_is_refused_for_other_workloads() {
        let n1sdp = agentic_backend(
            "qwen3.5:27b",
            agentic_reply(
                "qwen3.5:27b",
                json!({"role": "assistant", "content": "from n1sdp"}),
                "stop",
            ),
        )
        .await;
        let qc01 = agentic_backend(
            "qwen3.5:27b",
            agentic_reply(
                "qwen3.5:27b",
                json!({"role": "assistant", "content": "from qc01"}),
                "stop",
            ),
        )
        .await;
        let config = GailConfig {
            providers: vec![
                ProviderProfile {
                    workloads: Some(vec!["trading".to_string()]),
                    ..agentic_llamacpp_profile("LlamaCppN1SDP", "qwen3.5:27b", &n1sdp.uri())
                },
                agentic_llamacpp_profile("LlamaCppQC01", "qwen3.5:27b", &qc01.uri()),
            ],
            ..GailConfig::default()
        };
        let service = test_service_with_config(config).await;

        let response = post_openai_chat(
            service,
            &[],
            json!({
                "model": "qwen3.5:27b",
                "provider": "LlamaCppN1SDP",
                "workflow": "project_solver",
                "messages": [{"role": "user", "content": "Plan the code solution."}]
            }),
        )
        .await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains("LlamaCppN1SDP"), "{body}");
        assert!(body.contains("solver"), "{body}");
        assert!(forwarded_chat_bodies(&n1sdp).await.is_empty());
        assert!(forwarded_chat_bodies(&qc01).await.is_empty());
    }

    async fn read_response_json(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload = serde_json::from_slice(&bytes).expect("json");
        (status, payload)
    }

    async fn read_text(response: Response) -> String {
        let status = response.status();
        assert!(status.is_success(), "unexpected status: {status}");
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    #[tokio::test]
    async fn health_requires_auth_when_configured() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn health_allows_valid_bearer_token() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn readiness_requires_auth_when_configured() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn readiness_returns_service_unavailable_without_configured_providers() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let (status, payload) = read_response_json(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(payload["ready"], false);
        assert_eq!(payload["providers_checked"], 0);
        assert_eq!(payload["reason"], "no_configured_providers");
    }

    #[tokio::test]
    async fn training_status_requires_authorisation_and_clamps_recent_run_limit() {
        let unauthenticated = build_router(test_service_with_config(GailConfig::default()).await);
        let response = unauthenticated
            .oneshot(
                Request::builder()
                    .uri("/v1/status/training?limit=1000")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("unauthenticated response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let authorised = build_router(test_service_with_config(GailConfig::default()).await);
        let response = authorised
            .oneshot(
                Request::builder()
                    .uri("/v1/status/training?limit=1000")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("authorised response");
        let (status, payload) = read_response_json(response).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(payload["recent_runs_limit"], 25);
        assert!(payload["active"].is_null());
        assert!(payload["recent_runs"].as_array().is_some_and(Vec::is_empty));
    }

    #[tokio::test]
    async fn api_issues_status_exposes_registry() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/status/api-issues")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        assert!(payload.get("api_issues").is_some());
    }

    #[tokio::test]
    async fn corrupt_trading_state_starts_paused_until_an_operator_resumes() {
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/orders"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&upstream)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let state_path = directory.path().join("trading_state.json");
        std::fs::write(&state_path, br#"{"paused": true, "evaluation_count": 9"#).unwrap();
        let mut config = GailConfig::default();
        config.trading.enabled = true;
        config.trading.admin_client_ids = vec!["test".into()];
        config.trading.octobot_base_url = upstream.uri();
        config.trading.refiner_base_url = upstream.uri();
        config.trading.data_path = state_path.display().to_string();
        config.trading.market_datalake_enabled = false;
        config.trading.backtest_data_collection_enabled = false;
        let app = build_router(test_service_with_config(config).await);

        let status = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/trading/status")
                        .header("authorization", "Bearer secret")
                        .body(axum::body::Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status["paused"], true, "a corrupt state file fails safe");
        let failure = &status["state_restore_failure"];
        assert_eq!(failure["kind"], "parse");
        let moved = failure["quarantined_path"].as_str().unwrap().to_string();
        assert!(moved.starts_with(&format!("{}.corrupt-", state_path.display())));
        assert_eq!(
            std::fs::read(&moved).unwrap(),
            br#"{"paused": true, "evaluation_count": 9"#,
            "the damaged file is preserved"
        );
        // The matching critical API issue is covered by
        // `api_issues::tests::state_restore_failure_is_critical_until_resolved_for_the_same_file`;
        // the global registry is reset by every parallel test service, so it is
        // not asserted here.

        let resumed = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/trading/resume")
                        .header("authorization", "Bearer secret")
                        .body(axum::body::Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(resumed["ok"], true);
        assert_eq!(
            resumed["acknowledged_state_restore_failure"]["quarantined_path"],
            moved.as_str()
        );
        let status = read_json(
            app.oneshot(
                Request::builder()
                    .uri("/v1/trading/status")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
        )
        .await;
        assert_eq!(status["paused"], false);
        assert!(status["state_restore_failure"].is_null());
        upstream.verify().await;
    }

    #[tokio::test]
    async fn trading_config_endpoint_never_serializes_upstream_credentials() {
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&upstream)
            .await;
        let mut config = GailConfig::default();
        config.trading.enabled = true;
        config.trading.octobot_base_url = upstream.uri();
        config.trading.refiner_base_url = upstream.uri();
        config.trading.octobot_password = Some("octobot-secret-value".to_string());
        config.trading.refiner_api_token = Some("refiner-secret-value".to_string());
        config.trading.data_path = std::env::temp_dir()
            .join(format!(
                "gail-trading-config-test-{}.json",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .to_string();

        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/trading/config")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let encoded = serde_json::to_string(&payload).expect("json");

        assert!(!encoded.contains("octobot-secret-value"));
        assert!(!encoded.contains("refiner-secret-value"));
        assert!(payload["config"].get("octobot_password").is_none());
        assert!(payload["config"].get("refiner_api_token").is_none());
        assert_eq!(payload["config"]["octobot_base_url"], upstream.uri());
    }

    #[tokio::test]
    async fn trading_config_override_validates_and_persists_overlay_exclusions() {
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&upstream)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let state_path = directory.path().join("state.json");
        let mut config = GailConfig::default();
        config.trading.enabled = true;
        config.trading.admin_client_ids = vec!["test".into()];
        config.trading.octobot_base_url = upstream.uri();
        config.trading.refiner_base_url = upstream.uri();
        config.trading.data_path = state_path.display().to_string();
        // Loopback only: no venue API, and every file under the temp dir.
        config.trading.venue_ticker_endpoints = std::collections::HashMap::new();
        config.trading.venue_asset_metadata_endpoints = std::collections::HashMap::new();
        config.trading.market_datalake_enabled = false;
        config.trading.market_datalake_file_path =
            directory.path().join("lake.jsonl").display().to_string();
        config.trading.backtesting_enabled = false;
        config.trading.backtest_data_collection_enabled = false;
        config.trading.backtest_data_catalog_path =
            directory.path().join("catalog.json").display().to_string();
        let service = test_service_with_config(config).await;
        let bridge = service.trading_bridge().unwrap().clone();
        let app = build_router(service);
        let post = |body: Value, token: Option<&str>| {
            let mut request = Request::builder()
                .method("POST")
                .uri("/v1/trading/config")
                .header("content-type", "application/json");
            if let Some(token) = token {
                request = request.header("authorization", format!("Bearer {token}"));
            }
            request
                .body(axum::body::Body::from(body.to_string()))
                .unwrap()
        };

        // Admin auth comes first, then validation; a refusal changes nothing.
        let unauthenticated = app
            .clone()
            .oneshot(post(
                json!({"regime_overlay_excluded_assets": ["ZEC"]}),
                None,
            ))
            .await
            .unwrap();
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
        for invalid in [json!(["ZEC/USDT"]), json!([""]), json!(["Z", "BTC-1"])] {
            let (status, payload) = read_response_json(
                app.clone()
                    .oneshot(post(
                        json!({"regime_overlay_excluded_assets": invalid}),
                        Some("secret"),
                    ))
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{invalid}");
            assert_eq!(payload["ok"], false);
            assert!(
                payload["error"]
                    .as_str()
                    .unwrap()
                    .starts_with("regime_overlay_excluded_assets:")
            );
        }
        assert!(bridge.state.0.lock().await.config_overrides.is_none());

        let applied = read_json(
            app.clone()
                .oneshot(post(
                    json!({"regime_overlay_excluded_assets": ["zec", "ZEC", "sol"]}),
                    Some("secret"),
                ))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(applied["ok"], true);
        {
            let state = bridge.state.0.lock().await;
            assert_eq!(
                state
                    .config_overrides
                    .as_ref()
                    .unwrap()
                    .regime_overlay_excluded_assets,
                Some(vec!["ZEC".to_string(), "SOL".to_string()])
            );
            assert!(state.activity_log.iter().any(|entry| {
                entry.category == "regime_overlay"
                    && entry.message == "Regime overlay excluded assets set via API: [ZEC, SOL]"
            }));
        }
        let persisted: Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
        assert_eq!(
            persisted["config_overrides"]["regime_overlay_excluded_assets"],
            json!(["ZEC", "SOL"])
        );
        let read = |uri: &'static str| {
            Request::builder()
                .uri(uri)
                .header("authorization", "Bearer secret")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let config = read_json(
            app.clone()
                .oneshot(read("/v1/trading/config"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(
            config["overrides"]["regime_overlay_excluded_assets"],
            json!(["ZEC", "SOL"])
        );
        assert_eq!(
            config["config"]["quantitative"]["regime_overlay"]["excluded_assets"],
            json!([])
        );
        let status = read_json(app.oneshot(read("/v1/trading/status")).await.unwrap()).await;
        assert_eq!(
            status["regime_overlay"]["excluded_assets"],
            json!(["ZEC", "SOL"])
        );
        assert_eq!(
            status["regime_overlay"]["excluded_assets_source"],
            "runtime_override"
        );
    }

    #[tokio::test]
    async fn manual_native_backtest_uses_the_scheduler_even_while_paused_without_live_evaluation() {
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&upstream)
            .await;
        // Keep the actual evaluation task blocked in startup I/O. Replay must
        // complete before this request can finish, as well as while paused.
        Mock::given(method("GET"))
            .and(path("/api/ping"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json("Running")
                    .set_delay(std::time::Duration::from_secs(30)),
            )
            .with_priority(1)
            .expect(1)
            .mount(&upstream)
            .await;
        let directory = tempfile::tempdir().unwrap();

        let initial = crate::trading::state::SharedTradingState::new(100, 100);
        {
            let mut state = initial.0.lock().await;
            state.paused = true;
            state.evaluation_count = 7;
        }
        let state_path = directory.path().join("state.json");
        initial.persist_checked(&state_path).await.unwrap();
        let mut config = GailConfig::default();
        config.trading.enabled = true;
        config.trading.admin_client_ids = vec!["test".into()];
        config.trading.octobot_base_url = upstream.uri();
        config.trading.refiner_base_url = upstream.uri();
        config.trading.data_path = state_path.display().to_string();
        config.trading.market_datalake_file_path =
            directory.path().join("lake.jsonl").display().to_string();
        config.trading.market_datalake_enabled = true;
        config.trading.market_datalake_bootstrap_enabled = false;
        config.trading.backtest_data_collection_enabled = false;
        config.trading.quantitative.enabled = true;
        config.trading.quantitative.native_backtest_enabled = true;
        let service = test_service_with_config(config).await;
        let bridge = service.trading_bridge().unwrap().clone();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if upstream
                    .received_requests()
                    .await
                    .unwrap()
                    .iter()
                    .any(|request| request.url.path() == "/api/ping")
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("evaluation must enter deliberately blocked startup I/O");
        let app = build_router(service);

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/trading/backtest")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"files":["unrelated-octobot-policy.data"]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "native replay cannot silently switch to OctoBot policy"
        );
        assert!(!bridge.backtest_is_queued());
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/trading/backtest")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(r#"{"files":[],"start_timestamp":null,"end_timestamp":null,"enable_logs":false}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let response = read_json(response).await;
        assert_eq!(response["backtest_backend"], "gail_native");
        assert_eq!(response["queued"], true);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if bridge
                    .state
                    .0
                    .lock()
                    .await
                    .last_native_quant_backtest
                    .is_some()
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("native worker must process manual replay while evaluation I/O is blocked and trading is paused");
        {
            let state = bridge.state.0.lock().await;
            assert!(state.paused);
            assert_eq!(state.evaluation_count, 7);
            assert!(
                state
                    .last_backtest
                    .as_ref()
                    .unwrap()
                    .notes
                    .starts_with("Gail-native")
            );
        }
        let requests = upstream.received_requests().await.unwrap();
        assert!(
            requests
                .iter()
                .all(|request| request.url.path() != "/api/exchanges"),
            "manual replay must not enter market evaluation"
        );
        upstream.verify().await;
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/trading/backtest")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let result = read_json(response).await;
        assert_eq!(result["backtest_backend"], "gail_native");
        assert_eq!(result["backtest_queued"], false);
    }

    #[tokio::test]
    async fn trading_dashboard_keeps_service_tokens_server_side_and_denies_cross_origin_controls() {
        let customers = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/session"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"authenticated":true,"user":"owner@example.test","identity_type":"person","service_access":{"gail_trading":{"can_observe":true,"can_control":true}}}"#,
                "application/json",
            ))
            .mount(&customers)
            .await;
        let mut config = GailConfig::default();
        config.trading_dashboard.enabled = true;
        config.trading_dashboard.customers_session_url = format!("{}/api/session", customers.uri());
        config.server.public_base_url = Some("https://gail.neuralmimicry.ai".to_string());
        let app = build_router(test_service_with_config(config).await);

        let unauthenticated = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/dashboard/trading/api/access")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("unauthenticated access response");
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
        let unauthenticated_body = to_bytes(unauthenticated.into_body(), usize::MAX)
            .await
            .unwrap();
        let unauthenticated_json: Value =
            serde_json::from_slice(&unauthenticated_body).expect("login response");
        assert_eq!(unauthenticated_json["error"], "login_required");
        assert!(
            unauthenticated_json["login_url"]
                .as_str()
                .unwrap()
                .starts_with("https://api.neuralmimicry.ai/auth/external-login?rd=")
        );

        let access = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/dashboard/trading/api/access")
                    .header("cookie", "nm_customers_session_v2=session-value")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("access response");
        assert_eq!(access.status(), StatusCode::OK);
        let access_body = to_bytes(access.into_body(), usize::MAX).await.unwrap();
        let access_text = String::from_utf8(access_body.to_vec()).unwrap();
        assert!(access_text.contains("owner@example.test"));
        assert!(!access_text.contains("secret"));

        let status = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/dashboard/trading/api/status")
                    .header("cookie", "nm_customers_session_v2=session-value")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("status response");
        assert_eq!(status.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(status.headers()["cache-control"], "no-store");
        let status_body = to_bytes(status.into_body(), usize::MAX).await.unwrap();
        assert!(
            !String::from_utf8(status_body.to_vec())
                .unwrap()
                .contains("secret")
        );

        let pause = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/dashboard/trading/api/pause")
                    .header("cookie", "nm_customers_session_v2=session-value")
                    .header("origin", "https://attacker.example")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("cross-origin response");
        assert_eq!(pause.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn trading_dashboard_shell_is_accessible_and_disabled_by_default() {
        let disabled = build_router(test_service_with_config(GailConfig::default()).await);
        let response = disabled
            .oneshot(
                Request::builder()
                    .uri("/dashboard/trading")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("disabled dashboard response");
        assert_eq!(response.status(), StatusCode::NOT_FOUND);

        let mut config = GailConfig::default();
        config.trading_dashboard.enabled = true;
        let enabled = build_router(test_service_with_config(config).await);
        let response = enabled
            .oneshot(
                Request::builder()
                    .uri("/dashboard/trading")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("dashboard shell response");
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers()["content-security-policy"]
                .to_str()
                .unwrap()
                .contains("script-src 'self'")
        );
        let page = read_text(response).await;
        assert!(page.contains("Gail trading overview"));
        assert!(page.contains("octobot.neuralmimicry.ai"));
    }

    #[tokio::test]
    async fn trading_dashboard_observe_only_session_cannot_submit_controls() {
        let customers = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"authenticated":true,"user":"viewer@example.test","service_access":{"gail_trading":{"can_observe":true,"can_control":false}}}"#,
                "application/json",
            ))
            .mount(&customers)
            .await;
        let mut config = GailConfig::default();
        config.trading_dashboard.enabled = true;
        config.trading_dashboard.customers_session_url = customers.uri();
        config.server.public_base_url = Some("https://gail.neuralmimicry.ai".to_string());
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/dashboard/trading/api/pause")
                    .header("cookie", "nm_customers_session_v2=session-value")
                    .header("origin", "https://gail.neuralmimicry.ai")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("observe-only response");
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            String::from_utf8(body.to_vec())
                .unwrap()
                .contains("control_access_required")
        );
    }

    #[tokio::test]
    async fn prometheus_metrics_expose_api_issue_gauges() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let body = read_text(response).await;
        assert!(body.contains("gail_api_issues_active"));
    }

    #[tokio::test]
    async fn openai_models_lists_gateway_provider_and_specialist_models() {
        let mut config = GailConfig::default();
        config.providers.push(ProviderProfile {
            name: "OpenAIPrimary".to_string(),
            provider_type: "openai".to_string(),
            model: Some("gpt-5.3-codex".to_string()),
            preferred: true,
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            base_url: Some("https://integrate.api.nvidia.com/v1".to_string()),
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "LocalOllama".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            base_url: Some("http://ollama.local".to_string()),
            ..ProviderProfile::default()
        });
        config.specialists.push(SpecialistProfile::default());
        let app = build_router(test_service_with_config(config).await);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let ids = payload["data"]
            .as_array()
            .expect("model data")
            .iter()
            .filter_map(|item| item.get("id").and_then(Value::as_str))
            .collect::<Vec<_>>();

        assert!(ids.contains(&"gail-auto"));
        assert!(ids.contains(&"openai/gpt-5.3-codex"));
        assert!(ids.contains(&"gpt-5.3-codex"));
        assert!(ids.contains(&"nvidia/moonshotai/kimi-k2-instruct-0905"));
        assert!(ids.contains(&"moonshotai/kimi-k2-instruct-0905"));
        assert!(ids.contains(&"ollama/llama3.2"));
        assert!(ids.iter().any(|id| id.starts_with("aarnn/")));
    }

    #[tokio::test]
    async fn openai_chat_completions_route_explicit_ollama_models() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "mocked answer",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {"role": "user", "content": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(payload["choices"][0]["message"]["content"], "mocked answer");
        assert_eq!(payload["gail"]["provider"], "ollama");
        assert_eq!(payload["gail"]["resolved_model"], "llama3.2");
    }

    #[tokio::test]
    async fn openai_chat_completions_explicit_openai_model_uses_fastest_configured_endpoint_pool() {
        let qc00 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc00)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(320))
                    .set_body_json(json!({
                        "id": "chatcmpl-qc00",
                        "object": "chat.completion",
                        "model": "qwen3-32b-centriq2400",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "qc00"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                    })),
            )
            .mount(&qc00)
            .await;

        let qc02 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc02)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-qc02",
                "object": "chat.completion",
                "model": "qwen3-32b-centriq2400",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "qc02"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&qc02)
            .await;

        let mut config = GailConfig::default();
        config.providers = vec![
            ProviderProfile {
                name: "LlamaCppQC00".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc00.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQC02".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc02.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
        ];
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "openai/qwen3-32b-centriq2400",
                            "messages": [
                                {"role": "user", "content": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(payload["model"], "openai/qwen3-32b-centriq2400");
        assert_eq!(
            payload["choices"][0]["message"]["content"], "qc02",
            "unexpected response payload: {payload}"
        );
        assert_eq!(payload["gail"]["provider"], "openai");
        assert_eq!(payload["gail"]["resolved_model"], "qwen3-32b-centriq2400");
    }

    #[tokio::test]
    async fn explicit_trained_model_route_does_not_fall_back_to_qwen_profiles() {
        let trained = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "gail-inhouse:latest"}]
            })))
            .mount(&trained)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-trained",
                "object": "chat.completion",
                "model": "gail-inhouse:latest",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "trained response"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
            })))
            .mount(&trained)
            .await;

        let decoy_qwen = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3.5:9b"}]
            })))
            .mount(&decoy_qwen)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-qwen",
                "object": "chat.completion",
                "model": "qwen3.5:9b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "wrong model"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
            })))
            .mount(&decoy_qwen)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.selection_mode = crate::models::SelectionMode::Fastest;
        config.providers = vec![
            ProviderProfile {
                name: "GailTrained".to_string(),
                provider_type: "openai".to_string(),
                model: Some("gail-inhouse:latest".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(trained.uri()),
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQwen".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3.5:9b".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(decoy_qwen.uri()),
                ..ProviderProfile::default()
            },
        ];
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "openai/gail-inhouse:latest",
                            "messages": [{"role": "user", "content": "hello"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(
            payload["choices"][0]["message"]["content"],
            "trained response"
        );
        assert_eq!(payload["gail"]["resolved_model"], "gail-inhouse:latest");
        assert!(
            payload["gail"]["trace"]["candidates"]
                .as_array()
                .is_some_and(|candidates| candidates
                    .iter()
                    .all(|candidate| { candidate["configured_model"] == "gail-inhouse:latest" }))
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_explicit_ollama_model_uses_fastest_configured_endpoint_pool() {
        let qc00 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc00)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(320))
                    .set_body_json(json!({
                        "id": "chatcmpl-qc00",
                        "object": "chat.completion",
                        "model": "qwen3-32b-centriq2400",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "qc00"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                    })),
            )
            .mount(&qc00)
            .await;

        let qc02 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc02)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-qc02",
                "object": "chat.completion",
                "model": "qwen3-32b-centriq2400",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "qc02"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&qc02)
            .await;

        let mut config = GailConfig::default();
        config.providers = vec![
            ProviderProfile {
                name: "LlamaCppQC00".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc00.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQC02".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc02.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
        ];
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/qwen3.6:35b",
                            "messages": [
                                {"role": "user", "content": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(payload["model"], "ollama/qwen3.6:35b");
        assert_eq!(
            payload["choices"][0]["message"]["content"], "qc02",
            "unexpected response payload: {payload}"
        );
        assert_eq!(payload["gail"]["provider"], "openai");
        assert_eq!(payload["gail"]["resolved_model"], "qwen3-32b-centriq2400");
    }

    #[tokio::test]
    async fn openai_chat_completions_explicit_unconfigured_ollama_model_skips_configured_ollama_profiles()
     {
        let qc00 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc00)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(320))
                    .set_body_json(json!({
                        "id": "chatcmpl-qc00",
                        "object": "chat.completion",
                        "model": "qwen3-32b-centriq2400",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "qc00"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                    })),
            )
            .mount(&qc00)
            .await;

        let qc02 = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&qc02)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-qc02",
                "object": "chat.completion",
                "model": "qwen3-32b-centriq2400",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "qc02"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&qc02)
            .await;

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "qwen3.5:4b"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "qwen3.5:4b",
                "response": "ollama",
                "done": true,
                "prompt_eval_count": 2,
                "eval_count": 1
            })))
            .mount(&ollama)
            .await;

        let mut config = GailConfig::default();
        config.providers = vec![
            ProviderProfile {
                name: "OllamaLocal".to_string(),
                provider_type: "ollama".to_string(),
                model: Some("qwen3.5:4b".to_string()),
                base_url: Some(ollama.uri()),
                preferred: true,
                weight: 0.9,
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQC00".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc00.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQC02".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3-32b-centriq2400".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(qc02.uri()),
                preferred: true,
                ..ProviderProfile::default()
            },
        ];
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/qwen3.6:35b",
                            "messages": [
                                {"role": "user", "content": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(payload["model"], "ollama/qwen3.6:35b");
        let choice_content = payload["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default();
        assert!(
            matches!(choice_content, "qc00" | "qc02"),
            "unexpected response payload: {payload}"
        );
        assert_eq!(payload["gail"]["provider"], "openai");
        assert_eq!(payload["gail"]["resolved_model"], "qwen3-32b-centriq2400");
        let candidate_providers = payload["gail"]["trace"]["candidates"]
            .as_array()
            .expect("candidates")
            .iter()
            .filter_map(|item| item.get("provider").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(
            !candidate_providers
                .iter()
                .any(|provider| *provider == "ollama"),
            "unexpected trace providers: {candidate_providers:?}"
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_explicit_ollama_saturation_returns_degraded_success_payload() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "response_format": { "type": "json_object" },
                            "messages": [
                                {"role": "user", "content": "Return only valid JSON for this evaluation."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        let degraded: Value = serde_json::from_str(content).expect("degraded json payload");

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(degraded["status"], "degraded");
        assert_eq!(degraded["action"], "hold");
        assert_eq!(degraded["should_trade"], false);
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_execution_plan_strips_fenced_json() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "qwen2.5-coder:1.5b"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "```json\n{\"steps\":[],\"loop\":false,\"loop_condition\":null,\"max_iterations\":null}\n```",
                "prompt_eval_count": 11,
                "eval_count": 7
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/qwen2.5-coder:1.5b",
                            "base_url": server.uri(),
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "ExecutionPlan",
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "loop": {"type": "boolean"},
                                            "loop_condition": {
                                                "anyOf": [{"type": "string"}, {"type": "null"}]
                                            },
                                            "max_iterations": {
                                                "anyOf": [{"type": "integer"}, {"type": "null"}]
                                            },
                                            "steps": {
                                                "type": "array",
                                                "items": {"type": "object"}
                                            }
                                        },
                                        "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "messages": [
                                {"role": "user", "content": "Generate the next execution plan."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        assert!(
            !content.trim_start().starts_with("```"),
            "ExecutionPlan content must be raw JSON, not a Markdown fenced block"
        );
        let parsed: Value = serde_json::from_str(content).expect("execution plan json");
        assert_eq!(parsed["steps"].as_array().expect("steps").len(), 0);
        assert_eq!(parsed["loop"], false);
        assert!(parsed["loop_condition"].is_null());
        assert!(parsed["max_iterations"].is_null());
    }

    #[tokio::test]
    async fn openai_chat_completions_json_schema_strips_fenced_json() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "qwen2.5-coder:1.5b"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "```json\n{\"decision\":\"hold\",\"confidence\":0.0}\n```",
                "prompt_eval_count": 11,
                "eval_count": 7
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/qwen2.5-coder:1.5b",
                            "base_url": server.uri(),
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "TradingDecision",
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "decision": {"type": "string"},
                                            "confidence": {"type": "number"}
                                        },
                                        "required": ["decision", "confidence"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "messages": [
                                {"role": "user", "content": "Return a JSON decision."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        assert!(
            !content.trim_start().starts_with("```"),
            "JSON schema content must be raw JSON, not a Markdown fenced block"
        );
        let parsed: Value = serde_json::from_str(content).expect("schema json");
        assert_eq!(parsed["decision"], "hold");
        assert_eq!(parsed["confidence"], 0.0);
    }

    #[tokio::test]
    async fn openai_chat_completions_saturation_with_tools_returns_finish_tool_call() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {"role": "user", "content": "choose the next team tool"}
                            ],
                            "tools": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "run_agent",
                                        "description": "Run a specific agent",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {
                                                "agent_name": {"type": "string"}
                                            },
                                            "required": ["agent_name"]
                                        }
                                    }
                                },
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "finish",
                                        "description": "Finish execution",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {},
                                            "additionalProperties": false
                                        }
                                    }
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let choice = &payload["choices"][0];

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert!(choice["message"]["content"].is_null());
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "finish"
        );
        let args: Value = serde_json::from_str(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .expect("arguments string"),
        )
        .expect("arguments json");
        assert_eq!(args, json!({}));
    }

    #[tokio::test]
    async fn openai_chat_completions_saturation_signal_synthesis_prompt_returns_signal_synthesis_shape()
     {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {"role": "system", "content": "Return only valid JSON for SignalSynthesisOutput with synthesized_signals, market_outlook, and summary."},
                                {"role": "user", "content": "Provide SignalSynthesisOutput JSON now."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        let degraded: Value = serde_json::from_str(content).expect("degraded json payload");
        let degraded_object = degraded.as_object().expect("degraded object");

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert!(degraded_object.contains_key("synthesized_signals"));
        assert_eq!(degraded["market_outlook"], "neutral");
        assert!(
            degraded["summary"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
        assert_eq!(
            degraded["synthesized_signals"]
                .as_array()
                .expect("synthesized_signals array")
                .len(),
            1
        );
        assert!(
            !degraded_object.contains_key("action"),
            "signal synthesis fallback should avoid unrelated hold/action keys"
        );
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_saturation_signal_schema_wins_over_manager_hints() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return only valid JSON for SignalSynthesisOutput with synthesized_signals, market_outlook, and summary. Do not return ManagerToolCall (tool_name, arguments)."
                                },
                                {
                                    "role": "user",
                                    "content": "Provide signal synthesis JSON now."
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        let degraded: Value = serde_json::from_str(content).expect("degraded json payload");
        let degraded_object = degraded.as_object().expect("degraded object");

        assert!(degraded_object.contains_key("synthesized_signals"));
        assert!(!degraded_object.contains_key("tool_name"));
    }

    #[tokio::test]
    async fn openai_chat_completions_explicit_ollama_saturation_respects_json_schema_fallback() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "ExecutionPlan",
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "loop": {"type": "boolean", "default": false},
                                            "loop_condition": {
                                                "anyOf": [{"type": "string"}, {"type": "null"}]
                                            },
                                            "max_iterations": {
                                                "anyOf": [{"type": "integer"}, {"type": "null"}]
                                            },
                                            "steps": {
                                                "type": "array",
                                                "items": {"type": "object"}
                                            }
                                        },
                                        "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "messages": [
                                {"role": "user", "content": "Return only valid execution plan JSON."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        let degraded: Value = serde_json::from_str(content).expect("degraded json payload");
        let degraded_object = degraded.as_object().expect("degraded object");

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(degraded_object.len(), 4);
        assert_eq!(degraded["loop"], false);
        assert_eq!(degraded["loop_condition"], "");
        assert_eq!(degraded["max_iterations"], 0);
        assert!(degraded_object.contains_key("steps"));
        assert_eq!(
            degraded["steps"].as_array().expect("steps array").len(),
            0,
            "schema fallback should avoid non-schema keys like status/decision"
        );
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_saturation_synthesizes_execution_plan_from_context() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let team_name = format!("SaturationFallbackTeam{}", uuid::Uuid::new_v4().simple());
        let manager_prompt = format!(
            "Analyze the following team structure and create an execution plan:\n\
             Team: {team_name}\n\
             Agents: [{{\"name\":\"SentimentAnalysisAIAgentProducer\",\"channel\":\"SentimentAnalysisAIAgentChannel\"}},{{\"name\":\"SummarizationAIAgentProducer\",\"channel\":\"SummarizationAIAgentChannel\"}}]\n\
             Relations: [{{\"source\":\"SentimentAnalysisAIAgentChannel\",\"target\":\"SummarizationAIAgentChannel\"}}]\n\
             Initial Data: {{}}\n\
             Instructions: None"
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "ExecutionPlan",
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "steps": {"type": "array", "items": {"type": "object"}},
                                            "loop": {"type": "boolean"},
                                            "loop_condition": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                            "max_iterations": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
                                        },
                                        "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "messages": [
                                {"role": "user", "content": manager_prompt}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("completion content");
        let degraded: Value = serde_json::from_str(content).expect("degraded json payload");
        let steps = degraded["steps"].as_array().expect("steps array");

        assert_eq!(steps.len(), 2);
        assert_eq!(
            steps[0]["agent_name"],
            Value::String("SentimentAnalysisAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["agent_name"],
            Value::String("SummarizationAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["wait_for"],
            json!(["SentimentAnalysisAIAgentProducer"])
        );
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_saturation_reuses_cached_execution_plan() {
        let success_server = MockServer::start().await;
        let success_base_url = format!("{}/chat-cache-success", success_server.uri());
        Mock::given(method("GET"))
            .and(path("/chat-cache-success/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&success_server)
            .await;
        let cached_execution_plan = json!({
            "steps": [
                {
                    "agent_name": "TechnicalAnalysisAIAgentProducer",
                    "instructions": null,
                    "wait_for": null,
                    "skip": false,
                    "step_type": "agent",
                    "debate_config": null
                }
            ],
            "loop": false,
            "loop_condition": null,
            "max_iterations": null
        });
        Mock::given(method("POST"))
            .and(path("/chat-cache-success/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": cached_execution_plan.to_string(),
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&success_server)
            .await;

        let saturated_server = MockServer::start().await;
        let saturated_base_url = format!("{}/chat-cache-saturated", saturated_server.uri());
        Mock::given(method("GET"))
            .and(path("/chat-cache-saturated/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&saturated_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat-cache-saturated/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&saturated_server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[
                success_server.uri(),
                saturated_server.uri(),
            ]))
            .await,
        );
        let team_name = format!("ExecutionPlanCacheTeam{}", uuid::Uuid::new_v4().simple());
        let manager_prompt = format!(
            "Analyze the following team structure and create an execution plan:\n\
             Team: {team_name}\n\
             Agents: [{{\"name\":\"TechnicalAnalysisAIAgentProducer\",\"channel\":\"TechnicalAnalysisAIAgentChannel\"}},{{\"name\":\"SummarizationAIAgentProducer\",\"channel\":\"SummarizationAIAgentChannel\"}}]\n\
             Relations: [{{\"source\":\"TechnicalAnalysisAIAgentChannel\",\"target\":\"SummarizationAIAgentChannel\"}}]\n\
             Initial Data: {{}}\n\
             Instructions: None"
        );
        let request_payload = |base_url: String| {
            json!({
                "model": "ollama/llama3.2",
                "base_url": base_url,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ExecutionPlan",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "steps": {
                                    "type": "array",
                                    "items": {"type": "object"}
                                },
                                "loop": {"type": "boolean"},
                                "loop_condition": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                "max_iterations": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
                            },
                            "required": ["steps", "loop", "loop_condition", "max_iterations"],
                            "additionalProperties": false
                        }
                    }
                },
                "messages": [
                    {"role": "user", "content": manager_prompt}
                ]
            })
        };

        let first_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        request_payload(success_base_url.clone()).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("first response");
        let first_payload = read_json(first_response).await;
        let first_plan: Value = serde_json::from_str(
            first_payload["choices"][0]["message"]["content"]
                .as_str()
                .expect("first content"),
        )
        .expect("first plan json");
        assert_eq!(
            first_plan["steps"].as_array().expect("steps").len(),
            1,
            "first response should cache a working execution plan"
        );

        let second_response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        request_payload(saturated_base_url.clone()).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("second response");
        let second_payload = read_json(second_response).await;
        let second_plan: Value = serde_json::from_str(
            second_payload["choices"][0]["message"]["content"]
                .as_str()
                .expect("second content"),
        )
        .expect("second plan json");

        assert_eq!(
            second_plan, first_plan,
            "degraded schema fallback should reuse the last non-empty execution plan"
        );
        assert_eq!(second_payload["gail"]["provider"], "gail");
        assert_eq!(second_payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_synthesizes_tool_calls_for_octobot_tools() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "{\"agent_name\":\"SignalAIAgentProducer\"}",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {"role": "user", "content": "choose the next team tool"}
                            ],
                            "tools": [{
                                "type": "function",
                                "function": {
                                    "name": "run_agent",
                                    "description": "Run a specific agent",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "agent_name": {"type": "string"}
                                        },
                                        "required": ["agent_name"]
                                    }
                                }
                            }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert!(choice["message"]["content"].is_null());
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "run_agent"
        );
        let args: Value = serde_json::from_str(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .expect("arguments string"),
        )
        .expect("arguments json");
        assert_eq!(args["agent_name"], "SignalAIAgentProducer");
    }

    #[tokio::test]
    async fn openai_chat_completions_synthesizes_bracket_tool_call_for_octobot_tools() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "I will start with signals. [TOOL_CALL] {tool => \"run_agent\", args => { --agent_name \"SignalAIAgentProducer\" }} [/TOOL_CALL]",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {"role": "user", "content": "choose the next team tool"}
                            ],
                            "tools": [{
                                "type": "function",
                                "function": {
                                    "name": "run_agent",
                                    "description": "Run a specific agent",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "agent_name": {"type": "string"}
                                        },
                                        "required": ["agent_name"]
                                    }
                                }
                            }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "run_agent"
        );
        let args: Value = serde_json::from_str(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .expect("arguments string"),
        )
        .expect("arguments json");
        assert_eq!(args["agent_name"], "SignalAIAgentProducer");
    }

    #[tokio::test]
    async fn openai_chat_completions_wraps_bare_manager_tool_arguments() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "{\"agent_name\":\"SignalAIAgentProducer\"}",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return a ManagerToolCall JSON object with tool_name and arguments."
                                },
                                {
                                    "role": "user",
                                    "content": "choose the next run_agent call for agent_name"
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let manager_call: Value = serde_json::from_str(content).expect("manager call json");
        assert_eq!(manager_call["tool_name"], "run_agent");
        assert_eq!(
            manager_call["arguments"]["agent_name"],
            "SignalAIAgentProducer"
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_normalizes_name_parameters_manager_tool_call() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "{\"name\":\"run_agent\",\"parameters\":{\"agent_name\":\"SignalAIAgentProducer\"}}",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return a ManagerToolCall JSON object with tool_name and arguments."
                                },
                                {
                                    "role": "user",
                                    "content": "choose the next run_agent call for agent_name"
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let manager_call: Value = serde_json::from_str(content).expect("manager call json");
        assert_eq!(manager_call["tool_name"], "run_agent");
        assert_eq!(
            manager_call["arguments"]["agent_name"],
            "SignalAIAgentProducer"
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_normalizes_minimax_xml_manager_tool_call() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "<minimax:tool_call><invoke name=\"run_agent\"><parameter name=\"agent_name\">SignalAIAgentProducer</parameter></invoke></minimax:tool_call>",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return a ManagerToolCall JSON object with tool_name and arguments."
                                },
                                {
                                    "role": "user",
                                    "content": "choose the next run_agent call for agent_name"
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let manager_call: Value = serde_json::from_str(content).expect("manager call json");
        assert_eq!(manager_call["tool_name"], "run_agent");
        assert_eq!(
            manager_call["arguments"]["agent_name"],
            "SignalAIAgentProducer"
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_normalizes_bracket_manager_tool_call() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "Looking at the context, I need to coordinate the trading agents. [TOOL_CALL] {tool => \"run_agent\", args => { --agent_name \"SignalAIAgentProducer\" }} [/TOOL_CALL]",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return a ManagerToolCall JSON object with tool_name and arguments."
                                },
                                {
                                    "role": "user",
                                    "content": "choose the next run_agent call for agent_name"
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let manager_call: Value = serde_json::from_str(content).expect("manager call json");
        assert_eq!(manager_call["tool_name"], "run_agent");
        assert_eq!(
            manager_call["arguments"]["agent_name"],
            "SignalAIAgentProducer"
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_route_explicit_nvidia_models() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-nvidia",
                "model": "moonshotai/kimi-k2-instruct-0905",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "nvidia answer"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18
                }
            })))
            .mount(&server)
            .await;

        let mut config = GailConfig::default();
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", server.uri())),
            ..ProviderProfile::default()
        });
        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "nvidia/moonshotai/kimi-k2-instruct-0905",
                            "messages": [{"role": "user", "content": "hello"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        assert_eq!(payload["model"], "nvidia/moonshotai/kimi-k2-instruct-0905");
        assert_eq!(payload["choices"][0]["message"]["content"], "nvidia answer");
        assert_eq!(payload["gail"]["provider"], "nvidia");
        assert_eq!(
            payload["gail"]["resolved_model"],
            "moonshotai/kimi-k2-instruct-0905"
        );
    }

    #[tokio::test]
    async fn openai_errors_preserve_nested_upstream_rate_limit_status() {
        let error = GailError::upstream(
            "gail",
            None,
            r#"nvidia upstream error: {"status":429,"title":"Too Many Requests"}"#,
        );
        let (status, payload) = read_response_json(openai_error_response(error)).await;

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(payload["error"]["type"], "rate_limit_error");
        assert_eq!(payload["error"]["code"], "gail");
        assert_eq!(
            payload["error"]["message"],
            r#"nvidia upstream error: {"status":429,"title":"Too Many Requests"}"#
        );
    }

    #[tokio::test]
    async fn openai_errors_prefer_nested_rate_limit_over_gateway_status() {
        let error = GailError::upstream(
            "gail",
            Some(StatusCode::BAD_GATEWAY),
            r#"nvidia upstream error: {"status":429,"title":"Too Many Requests"}"#,
        );
        let (status, payload) = read_response_json(openai_error_response(error)).await;

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(payload["error"]["type"], "rate_limit_error");
        assert_eq!(payload["error"]["code"], "gail");
    }

    #[tokio::test]
    async fn openai_adaptive_backoff_error_sends_retry_after_header() {
        let error = GailError::upstream(
            "gail",
            Some(StatusCode::SERVICE_UNAVAILABLE),
            "all suitable providers are currently in adaptive backoff; retry after the recorded mitigation window",
        )
        .with_retry_after_seconds(23);
        let response = openai_error_response(error);
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
            Some("23")
        );
        let (status, payload) = read_response_json(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(payload["error"]["code"], "gail");

        let plain = openai_error_response(GailError::upstream("gail", None, "bad gateway"));
        assert!(
            plain
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
    }

    #[test]
    fn json_schema_response_format_hint_rejects_schema_echo() {
        let hint = response_format_system_hint(Some(&OpenAIResponseFormat {
            format_type: Some("json_schema".to_string()),
            json_schema: Some(json!({
                "name": "ExecutionPlan",
                "schema": {
                    "type": "object",
                    "properties": {"steps": {"type": "array"}},
                    "required": ["steps"],
                    "additionalProperties": false
                }
            })),
        }))
        .expect("hint");

        assert!(hint.contains("schema is not the answer"));
        assert!(hint.contains("do not echo"));
    }

    #[tokio::test]
    async fn openai_chat_completions_falls_back_after_nvidia_rate_limit() {
        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "0")
                    .set_body_json(json!({"status": 429, "title": "Too Many Requests"})),
            )
            .mount(&nvidia)
            .await;

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "ollama fallback answer",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&ollama)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 1;
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string(), "assistant".to_string()],
            specialties: vec!["reasoning".to_string()],
            weight: 10.0,
            preferred: true,
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "OllamaLocal".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            base_url: Some(ollama.uri()),
            roles: vec!["assistant".to_string()],
            specialties: vec!["local".to_string()],
            weight: 0.1,
            ..ProviderProfile::default()
        });

        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "gail-auto",
                            "max_candidates": 1,
                            "messages": [{"role": "user", "content": "hello"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        let payload = read_json(response).await;
        assert_eq!(payload["model"], "gail-auto");
        assert_eq!(
            payload["choices"][0]["message"]["content"],
            "ollama fallback answer"
        );
        assert_eq!(payload["gail"]["provider"], "ollama");
        let candidates = payload["gail"]["trace"]["candidates"]
            .as_array()
            .expect("trace candidates");
        assert!(candidates.iter().any(|candidate| {
            candidate["provider"] == "nvidia"
                && candidate["status"] == "error"
                && candidate["error"]
                    .as_str()
                    .is_some_and(|error| error.contains("Too Many Requests"))
        }));
        assert!(
            candidates.iter().any(|candidate| {
                candidate["provider"] == "ollama" && candidate["status"] == "ok"
            })
        );
    }

    #[tokio::test]
    async fn openai_chat_completions_returns_degraded_json_when_all_orchestrated_candidates_fail() {
        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_json(json!({
                "error": {"message": "upstream transport failed"}
            })))
            .mount(&nvidia)
            .await;

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Reply OK."))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "OK",
                "prompt_eval_count": 1,
                "eval_count": 1
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Evaluate the next USDT microtrade"))
            .respond_with(ResponseTemplate::new(502).set_body_json(json!({
                "error": "local generation unavailable"
            })))
            .mount(&ollama)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 1;
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string()],
            specialties: vec!["json".to_string(), "trading".to_string()],
            weight: 1.0,
            preferred: true,
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "OllamaLocal".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            base_url: Some(ollama.uri()),
            roles: vec!["general".to_string()],
            specialties: vec![
                "local".to_string(),
                "json".to_string(),
                "trading".to_string(),
            ],
            weight: 0.1,
            preferred: false,
            ..ProviderProfile::default()
        });

        let app = build_router(test_service_with_config(config).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "gail-auto",
                            "workflow": "trading",
                            "request_category": "octobot trading evaluator",
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return only valid JSON for the trading decision."
                                },
                                {
                                    "role": "user",
                                    "content": "Evaluate the next USDT microtrade."
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let decision: Value = serde_json::from_str(content).expect("degraded json");
        assert_eq!(decision["status"], "degraded");
        assert_eq!(decision["action"], "hold");
        assert_eq!(decision["should_trade"], false);
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
        assert_eq!(payload["gail"]["trace"]["final_source"], "degraded_policy");
    }

    #[tokio::test]
    async fn openai_chat_completions_degraded_json_respects_automation_timeout() {
        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(AUTOMATION_TIMEOUT_TEST_UPSTREAM_DELAY)
                    .set_body_json(json!({
                        "id": "chatcmpl-slow",
                        "model": "moonshotai/kimi-k2-instruct-0905",
                        "choices": [{
                            "message": {"role": "assistant", "content": "{\"action\":\"buy\"}"},
                            "finish_reason": "stop"
                        }]
                    })),
            )
            .mount(&nvidia)
            .await;

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Reply OK."))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "OK",
                "prompt_eval_count": 1,
                "eval_count": 1
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Evaluate the next USDT microtrade"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(AUTOMATION_TIMEOUT_TEST_UPSTREAM_DELAY)
                    .set_body_json(json!({
                        "response": "{\"action\":\"buy\"}",
                        "prompt_eval_count": 2,
                        "eval_count": 3
                    })),
            )
            .mount(&ollama)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 2;
        config.orchestration.candidate_timeout_cap_seconds = Some(30);
        config
            .orchestration
            .automation_candidate_timeout_cap_seconds = Some(1);
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string()],
            specialties: vec!["json".to_string(), "trading".to_string()],
            weight: 1.0,
            preferred: true,
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "OllamaLocal".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            base_url: Some(ollama.uri()),
            roles: vec!["general".to_string()],
            specialties: vec![
                "local".to_string(),
                "json".to_string(),
                "trading".to_string(),
            ],
            weight: 0.5,
            preferred: false,
            ..ProviderProfile::default()
        });

        let app = build_router(test_service_with_config(config).await);
        let started = std::time::Instant::now();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "gail-auto",
                            "workflow": "trading",
                            "request_category": "octobot trading evaluator",
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return only valid JSON for the trading decision."
                                },
                                {
                                    "role": "user",
                                    "content": "Evaluate the next USDT microtrade."
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        assert!(
            started.elapsed() < AUTOMATION_TIMEOUT_TEST_MAX_ELAPSED,
            "automation fallback took {:?}",
            started.elapsed()
        );

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let decision: Value = serde_json::from_str(content).expect("degraded json");
        assert_eq!(decision["status"], "degraded");
        assert_eq!(decision["action"], "hold");
        assert_eq!(payload["gail"]["trace"]["final_source"], "degraded_policy");
    }

    #[tokio::test]
    async fn openai_chat_completions_json_tag_respects_automation_timeout() {
        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(AUTOMATION_TIMEOUT_TEST_UPSTREAM_DELAY)
                    .set_body_json(json!({
                        "id": "chatcmpl-slow",
                        "model": "moonshotai/kimi-k2-instruct-0905",
                        "choices": [{
                            "message": {"role": "assistant", "content": "{\"action\":\"buy\"}"},
                            "finish_reason": "stop"
                        }]
                    })),
            )
            .mount(&nvidia)
            .await;

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Reply OK."))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "OK",
                "prompt_eval_count": 1,
                "eval_count": 1
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_string_contains("Choose the next portfolio action."))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(AUTOMATION_TIMEOUT_TEST_UPSTREAM_DELAY)
                    .set_body_json(json!({
                        "response": "{\"action\":\"buy\"}",
                        "prompt_eval_count": 2,
                        "eval_count": 3
                    })),
            )
            .mount(&ollama)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 2;
        config.orchestration.candidate_timeout_cap_seconds = Some(30);
        config
            .orchestration
            .automation_candidate_timeout_cap_seconds = Some(1);
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string()],
            specialties: vec!["json".to_string()],
            weight: 1.0,
            preferred: true,
            ..ProviderProfile::default()
        });
        config.providers.push(ProviderProfile {
            name: "OllamaLocal".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            base_url: Some(ollama.uri()),
            roles: vec!["general".to_string()],
            specialties: vec!["local".to_string(), "json".to_string()],
            weight: 0.5,
            preferred: false,
            ..ProviderProfile::default()
        });

        let app = build_router(test_service_with_config(config).await);
        let started = std::time::Instant::now();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "gail-auto",
                            "request_category": "json",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Choose the next portfolio action."
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        assert!(
            started.elapsed() < AUTOMATION_TIMEOUT_TEST_MAX_ELAPSED,
            "json-tag fallback took {:?}",
            started.elapsed()
        );

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let decision: Value = serde_json::from_str(content).expect("degraded json");
        assert_eq!(decision["status"], "degraded");
        assert_eq!(decision["action"], "hold");
        assert_eq!(payload["gail"]["trace"]["final_source"], "degraded_policy");
    }

    #[tokio::test]
    async fn openai_chat_completions_execution_plan_uses_standard_timeout_cap() {
        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(2))
                    .set_body_json(json!({
                        "id": "chatcmpl-plan",
                        "model": "moonshotai/kimi-k2-instruct-0905",
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "{\"steps\":[{\"step\":\"summarize_market\",\"inputs\":{\"mode\":\"distribution\"}}]}"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": 13,
                            "completion_tokens": 9,
                            "total_tokens": 22
                        }
                    })),
            )
            .mount(&nvidia)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 1;
        config.orchestration.candidate_timeout_cap_seconds = Some(8);
        config
            .orchestration
            .automation_candidate_timeout_cap_seconds = Some(1);
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string()],
            specialties: vec!["json".to_string(), "planning".to_string()],
            weight: 1.0,
            preferred: true,
            ..ProviderProfile::default()
        });

        let app = build_router(test_service_with_config(config).await);
        let started = std::time::Instant::now();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "gail-auto",
                            "workflow": "trading",
                            "request_category": "octobot trading evaluator",
                            "messages": [
                                {
                                    "role": "system",
                                    "content": r#"{"name":"ExecutionPlan","schema":{"type":"object","properties":{"steps":{"type":"array"}},"required":["steps"],"additionalProperties":false}}"#
                                },
                                {
                                    "role": "user",
                                    "content": "Generate the next execution plan."
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        assert!(
            started.elapsed() >= std::time::Duration::from_secs(2),
            "execution-plan request should not be clipped by automation timeout: {:?}",
            started.elapsed()
        );

        let payload = read_json(response).await;
        let content = payload["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        let parsed: Value = serde_json::from_str(content).expect("execution plan json");
        assert_eq!(parsed["steps"][0]["step"], "summarize_market");
        assert_ne!(payload["gail"]["trace"]["final_source"], "degraded_policy");
    }

    #[tokio::test]
    async fn openai_responses_route_input_text_items() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "mocked answer",
                "prompt_eval_count": 4,
                "eval_count": 3
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "input": [
                                {"type": "input_text", "text": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(payload["output_text"], "mocked answer");
        assert_eq!(payload["output"][0]["type"], "text");
        assert_eq!(payload["output"][0]["text"], "mocked answer");
    }

    #[tokio::test]
    async fn openai_responses_explicit_ollama_saturation_respects_json_schema_fallback() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "text": {
                                "format": {
                                    "type": "json_schema",
                                    "json_schema": {
                                        "name": "ExecutionPlan",
                                        "schema": {
                                            "type": "object",
                                            "properties": {
                                                "loop": {"type": "boolean", "default": false},
                                                "loop_condition": {
                                                    "anyOf": [{"type": "string"}, {"type": "null"}]
                                                },
                                                "max_iterations": {
                                                    "anyOf": [{"type": "integer"}, {"type": "null"}]
                                                },
                                                "steps": {
                                                    "type": "array",
                                                    "items": {"type": "object"}
                                                }
                                            },
                                            "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                            "additionalProperties": false
                                        }
                                    }
                                }
                            },
                            "input": [
                                {"type": "input_text", "text": "Generate the next execution plan."}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let degraded_text = payload["output_text"]
            .as_str()
            .expect("response output text");
        let degraded: Value =
            serde_json::from_str(degraded_text).expect("degraded json output_text payload");
        let degraded_object = degraded.as_object().expect("degraded object");

        assert_eq!(payload["model"], "ollama/llama3.2");
        assert_eq!(degraded_object.len(), 4);
        assert_eq!(degraded["loop"], false);
        assert_eq!(degraded["loop_condition"], "");
        assert_eq!(degraded["max_iterations"], 0);
        assert!(degraded_object.contains_key("steps"));
        assert_eq!(
            degraded["steps"].as_array().expect("steps array").len(),
            0,
            "schema fallback should avoid non-schema keys like status/decision"
        );
        assert_eq!(payload["output"][0]["type"], "text");
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_responses_saturation_synthesizes_execution_plan_from_context() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let team_name = format!("ResponsesFallbackTeam{}", uuid::Uuid::new_v4().simple());
        let manager_prompt = format!(
            "Analyze the following team structure and create an execution plan:\n\
             Team: {team_name}\n\
             Agents: [{{\"name\":\"TechnicalAnalysisAIAgentProducer\",\"channel\":\"TechnicalAnalysisAIAgentChannel\"}},{{\"name\":\"SummarizationAIAgentProducer\",\"channel\":\"SummarizationAIAgentChannel\"}}]\n\
             Relations: [{{\"source\":\"TechnicalAnalysisAIAgentChannel\",\"target\":\"SummarizationAIAgentChannel\"}}]\n\
             Initial Data: {{}}\n\
             Instructions: None"
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "text": {
                                "format": {
                                    "type": "json_schema",
                                    "json_schema": {
                                        "name": "ExecutionPlan",
                                        "schema": {
                                            "type": "object",
                                            "properties": {
                                                "steps": {"type": "array", "items": {"type": "object"}},
                                                "loop": {"type": "boolean"},
                                                "loop_condition": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                                "max_iterations": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
                                            },
                                            "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                            "additionalProperties": false
                                        }
                                    }
                                }
                            },
                            "input": [
                                {"type": "input_text", "text": manager_prompt}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");
        let payload = read_json(response).await;
        let degraded: Value =
            serde_json::from_str(payload["output_text"].as_str().expect("output text"))
                .expect("degraded json payload");
        let steps = degraded["steps"].as_array().expect("steps array");

        assert_eq!(steps.len(), 2);
        assert_eq!(
            steps[0]["agent_name"],
            Value::String("TechnicalAnalysisAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["agent_name"],
            Value::String("SummarizationAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["wait_for"],
            json!(["TechnicalAnalysisAIAgentProducer"])
        );
        assert_eq!(payload["gail"]["provider"], "gail");
        assert_eq!(payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_responses_saturation_reuses_cached_execution_plan() {
        let success_server = MockServer::start().await;
        let success_base_url = format!("{}/responses-cache-success", success_server.uri());
        Mock::given(method("GET"))
            .and(path("/responses-cache-success/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&success_server)
            .await;
        let cached_execution_plan = json!({
            "steps": [
                {
                    "agent_name": "TechnicalAnalysisAIAgentProducer",
                    "instructions": null,
                    "wait_for": null,
                    "skip": false,
                    "step_type": "agent",
                    "debate_config": null
                }
            ],
            "loop": false,
            "loop_condition": null,
            "max_iterations": null
        });
        Mock::given(method("POST"))
            .and(path("/responses-cache-success/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": cached_execution_plan.to_string(),
                "prompt_eval_count": 4,
                "eval_count": 3
            })))
            .mount(&success_server)
            .await;

        let saturated_server = MockServer::start().await;
        let saturated_base_url = format!("{}/responses-cache-saturated", saturated_server.uri());
        Mock::given(method("GET"))
            .and(path("/responses-cache-saturated/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&saturated_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses-cache-saturated/api/generate"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": "local Ollama request queue is saturated; backing off before retrying in 14s"
            })))
            .mount(&saturated_server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[
                success_server.uri(),
                saturated_server.uri(),
            ]))
            .await,
        );
        let team_name = format!("ExecutionPlanCacheTeam{}", uuid::Uuid::new_v4().simple());
        let manager_prompt = format!(
            "Analyze the following team structure and create an execution plan:\n\
             Team: {team_name}\n\
             Agents: [{{\"name\":\"TechnicalAnalysisAIAgentProducer\",\"channel\":\"TechnicalAnalysisAIAgentChannel\"}},{{\"name\":\"SummarizationAIAgentProducer\",\"channel\":\"SummarizationAIAgentChannel\"}}]\n\
             Relations: [{{\"source\":\"TechnicalAnalysisAIAgentChannel\",\"target\":\"SummarizationAIAgentChannel\"}}]\n\
             Initial Data: {{}}\n\
             Instructions: None"
        );
        let request_payload = |base_url: String| {
            json!({
                "model": "ollama/llama3.2",
                "base_url": base_url,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "ExecutionPlan",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "steps": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "loop": {"type": "boolean"},
                                    "loop_condition": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                    "max_iterations": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
                                },
                                "required": ["steps", "loop", "loop_condition", "max_iterations"],
                                "additionalProperties": false
                            }
                        }
                    }
                },
                "input": [
                    {"type": "input_text", "text": manager_prompt}
                ]
            })
        };

        let first_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        request_payload(success_base_url.clone()).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("first response");
        let first_payload = read_json(first_response).await;
        let first_plan: Value = serde_json::from_str(
            first_payload["output_text"]
                .as_str()
                .expect("first output text"),
        )
        .expect("first plan json");
        assert_eq!(
            first_plan["steps"].as_array().expect("steps").len(),
            1,
            "first response should cache a working execution plan"
        );

        let second_response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        request_payload(saturated_base_url.clone()).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("second response");
        let second_payload = read_json(second_response).await;
        let second_plan: Value = serde_json::from_str(
            second_payload["output_text"]
                .as_str()
                .expect("second output text"),
        )
        .expect("second plan json");

        assert_eq!(
            second_plan, first_plan,
            "degraded schema fallback should reuse the last non-empty execution plan"
        );
        assert_eq!(second_payload["gail"]["provider"], "gail");
        assert_eq!(second_payload["gail"]["resolved_model"], "degraded_safety");
    }

    #[tokio::test]
    async fn openai_chat_completions_stream_route_returns_sse_chunks() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "mocked answer",
                "prompt_eval_count": 8,
                "eval_count": 5
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "stream": true,
                            "messages": [
                                {"role": "user", "content": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response
                .headers()
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("text/event-stream"))
        );
        let body = read_text(response).await;
        assert!(body.contains("\"object\":\"chat.completion.chunk\""));
        assert!(body.contains("mocked answer"));
        assert!(body.contains("[DONE]"));
    }

    #[tokio::test]
    async fn openai_responses_stream_route_returns_sse_events() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "llama3.2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "response": "mocked answer",
                "prompt_eval_count": 4,
                "eval_count": 3
            })))
            .mount(&server)
            .await;

        let app = build_router(
            test_service_with_config(config_allowing_request_endpoints(&[server.uri()])).await,
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "model": "ollama/llama3.2",
                            "base_url": server.uri(),
                            "stream": true,
                            "input": [
                                {"type": "input_text", "text": "hello"}
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("response");

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response
                .headers()
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("text/event-stream"))
        );
        let body = read_text(response).await;
        assert!(body.contains("event: response.created"));
        assert!(body.contains("event: response.output_text.delta"));
        assert!(body.contains("event: response.completed"));
        assert!(body.contains("mocked answer"));
        assert!(body.contains("[DONE]"));
    }

    #[tokio::test]
    async fn alexa_route_is_not_found_when_disabled() {
        let app = build_router(test_service_with_config(GailConfig::default()).await);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(crate::alexa::ROUTE)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from("{}"))
                    .unwrap(),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn alexa_route_answers_signed_request_through_governed_gail_auto() {
        use crate::alexa::tests as fixtures;
        use crate::governance::{GovernanceConfig, Mode};

        let nvidia = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "moonshotai/kimi-k2-instruct-0905"}]
            })))
            .mount(&nvidia)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_string_contains("Amazon Echo speaker"))
            .and(body_string_contains("tallest mountain"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-alexa",
                "model": "moonshotai/kimi-k2-instruct-0905",
                "choices": [{
                    "message": {"role": "assistant", "content": "**Ben Nevis**, at 1345 metres."},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
            })))
            .mount(&nvidia)
            .await;

        let aria = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/evaluate"))
            .respond_with(|request: &wiremock::Request| {
                let value: Value = serde_json::from_slice(&request.body).unwrap();
                ResponseTemplate::new(200).set_body_json(json!({
                    "protocol_version": 1,
                    "request_id": value["request_id"],
                    "id": uuid::Uuid::new_v4(),
                    "phase": value["phase"],
                    "action": "allow"
                }))
            })
            .mount(&aria)
            .await;

        let mut config = GailConfig::default();
        config.orchestration.max_parallel_candidates = 1;
        config.providers.push(ProviderProfile {
            name: "NVIDIAKimi".to_string(),
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            api_key: Some("nvapi-test".to_string()),
            base_url: Some(format!("{}/v1", nvidia.uri())),
            roles: vec!["general".to_string()],
            weight: 1.0,
            preferred: true,
            ..ProviderProfile::default()
        });
        config.governance = GovernanceConfig {
            mode: Mode::Enforce,
            aria_url: aria.uri(),
            evaluation_token: "aria-evaluation-test-token-00000000000".into(),
            assessment_token: "aria-assessment-test-token-00000000000".into(),
            ..GovernanceConfig::default()
        };
        config.alexa.enabled = true;
        config.alexa.skill_ids = vec![fixtures::SKILL_ID.to_string()];
        config.alexa.progressive_response = false;
        let service = test_service_with_config(config).await;
        let runtime = crate::alexa::AlexaRuntime::with_verifier(
            service.config().alexa.clone(),
            fixtures::test_verifier(),
            alexa_asker(service.clone()),
        );
        let app = build_router_with_alexa(service, Arc::new(runtime));

        let body = fixtures::envelope(
            fixtures::ask_request("what is the tallest mountain in scotland"),
            &fixtures::iso_now_offset(0),
            fixtures::SKILL_ID,
        )
        .to_string();
        let headers = fixtures::signed_headers(
            body.as_bytes(),
            fixtures::CHAIN_URL,
            fixtures::TEST_LEAF_KEY,
        );
        let mut request = Request::builder()
            .method("POST")
            .uri(crate::alexa::ROUTE)
            .header("content-type", "application/json");
        for (name, value) in &headers {
            request = request.header(name, value);
        }
        // No Gail bearer token: Alexa authenticates with its signature.
        let response = app
            .clone()
            .oneshot(request.body(axum::body::Body::from(body.clone())).unwrap())
            .await
            .expect("response");
        let payload = read_json(response).await;
        assert_eq!(
            crate::alexa::tests::ssml_of(&payload),
            "<speak>Ben Nevis, at 1345 metres.</speak>"
        );
        assert_eq!(payload["response"]["shouldEndSession"], false);

        // Aria saw both phases, attributed to the alexa client.
        let evaluations = aria.received_requests().await.unwrap_or_default();
        let sources = evaluations
            .iter()
            .map(|r| serde_json::from_slice::<Value>(&r.body).unwrap())
            .map(|v| {
                (
                    v["phase"].as_str().unwrap_or("").to_string(),
                    v["source"].clone(),
                )
            })
            .collect::<Vec<_>>();
        assert!(
            sources.contains(&("request".to_string(), json!("alexa"))),
            "{sources:?}"
        );
        assert!(
            sources.contains(&("response".to_string(), json!("alexa"))),
            "{sources:?}"
        );

        // Unsigned requests are rejected before any completion is attempted.
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(crate::alexa::ROUTE)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(body))
                    .unwrap(),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn model_intake_requires_admin_scope_and_never_returns_provider_secrets() {
        const KEY: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        let directory = tempdir().expect("temporary directory");
        let mut config = GailConfig::default();
        config.security.allow_unauthenticated_health = false;
        config.security.api_tokens = vec![
            ApiTokenConfig {
                client_id: "llm-client".to_string(),
                token: "llm-only-token".to_string(),
                scopes: vec!["llm".to_string()],
            },
            ApiTokenConfig {
                client_id: "model-admin".to_string(),
                token: "admin-only-token".to_string(),
                scopes: vec!["model-admin".to_string()],
            },
            ApiTokenConfig {
                client_id: "slurm-model-downloader".to_string(),
                token: "download-only-token".to_string(),
                scopes: vec!["model-download".to_string()],
            },
        ];
        config.storage.metrics_path = directory.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path = directory
            .path()
            .join("adaptive-schema.json")
            .display()
            .to_string();
        config.storage.api_issues_path = directory
            .path()
            .join("api-issues.json")
            .display()
            .to_string();
        config.storage.llm_ledger_path = directory
            .path()
            .join("llm-ledger.jsonl")
            .display()
            .to_string();
        config.storage.model_credentials_path = directory
            .path()
            .join("model-credentials/credentials.enc")
            .display()
            .to_string();
        config.storage.postgres_dsn = None;

        let service = GailService::new_with_model_credential_key(config, Some(KEY.to_string()))
            .await
            .expect("service");
        let app = build_router(service);

        let dashboard = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/admin/model-intake")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("dashboard response");
        assert_eq!(dashboard.status(), StatusCode::OK);
        assert_eq!(
            dashboard.headers().get(CACHE_CONTROL).unwrap(),
            "no-store, max-age=0"
        );
        assert!(dashboard.headers().contains_key("content-security-policy"));

        let llm_token = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/admin/model-provider-credentials")
                    .header("authorization", "Bearer llm-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("scope response");
        assert_eq!(llm_token.status(), StatusCode::UNAUTHORIZED);

        let save = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/model-provider-credentials")
                    .header("authorization", "Bearer admin-only-token")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        json!({
                            "provider": "huggingface",
                            "username": "model-user",
                            "password": "private-password",
                            "token": "hf_secret_token"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("save response");
        assert_eq!(save.status(), StatusCode::OK);
        let save_body = to_bytes(save.into_body(), usize::MAX)
            .await
            .expect("save body");
        let save_text = String::from_utf8(save_body.to_vec()).expect("utf-8");
        assert!(!save_text.contains("hf_secret_token"));

        let credentials_file =
            std::fs::read_to_string(directory.path().join("model-credentials/credentials.enc"))
                .expect("encrypted store");
        assert!(!credentials_file.contains("model-user"));
        assert!(!credentials_file.contains("private-password"));
        assert!(!credentials_file.contains("hf_secret_token"));

        let list = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/admin/model-provider-credentials")
                    .header("authorization", "Bearer admin-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("list response");
        assert_eq!(list.status(), StatusCode::OK);
        assert_eq!(
            list.headers().get(CACHE_CONTROL).unwrap(),
            "no-store, max-age=0"
        );
        let list_body = to_bytes(list.into_body(), usize::MAX)
            .await
            .expect("list body");
        let list_text = String::from_utf8(list_body.to_vec()).expect("utf-8");
        assert!(list_text.contains("\"token_configured\":true"));
        assert!(!list_text.contains("hf_secret_token"));

        let admin_cannot_download = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/internal/model-download-credential")
                    .header("authorization", "Bearer admin-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("admin download scope response");
        assert_eq!(admin_cannot_download.status(), StatusCode::UNAUTHORIZED);

        let downloader_cannot_list = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/admin/model-provider-credentials")
                    .header("authorization", "Bearer download-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("downloader admin scope response");
        assert_eq!(downloader_cannot_list.status(), StatusCode::UNAUTHORIZED);

        let download_credential = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/internal/model-download-credential")
                    .header("authorization", "Bearer download-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("download credential response");
        assert_eq!(download_credential.status(), StatusCode::OK);
        assert_eq!(
            download_credential.headers().get(CACHE_CONTROL).unwrap(),
            "no-store, max-age=0"
        );
        let download_body = to_bytes(download_credential.into_body(), usize::MAX)
            .await
            .expect("download credential body");
        let download_text = String::from_utf8(download_body.to_vec()).expect("utf-8");
        assert!(download_text.contains("\"credential_present\":true"));
        assert!(download_text.contains("\"access_token\":\"hf_secret_token\""));
        assert!(!download_text.contains("private-password"));
        assert!(!download_text.contains("model-user"));

        let revoked = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/admin/model-provider-credentials?provider=huggingface")
                    .header("authorization", "Bearer admin-only-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("delete response");
        assert_eq!(revoked.status(), StatusCode::OK);
    }

    async fn llama_mock(served: &str, reply: &str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": served}]})),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": format!("chatcmpl-{reply}"),
                "object": "chat.completion",
                "model": served,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&server)
            .await;
        server
    }

    /// End to end through the router: once one endpoint has rotated to
    /// Qwen4 (its configured name is still the old one), `qwen-latest`
    /// follows it; explicit names keep their routes; the rotation API is
    /// authenticated and reports the observation.
    #[tokio::test]
    async fn qwen_latest_alias_follows_the_rotated_endpoint() {
        let rotated = llama_mock("qwen4:35b-a3b", "from qwen4").await;
        let old = llama_mock("qwen3.5:9b", "from qwen3.5").await;
        let hub = MockServer::start().await; // no catalog needed here
        let state = tempdir().expect("tempdir");
        let mut rotation = crate::model_rotation::ModelRotationConfig {
            enabled: true,
            hf_api_base: hub.uri(),
            plan_path: state.path().join("plan.json").display().to_string(),
            status_dir: state.path().join("status").display().to_string(),
            catalog_cache_path: state.path().join("catalog.json").display().to_string(),
            lease_path: state.path().join("leases.json").display().to_string(),
            ..Default::default()
        };
        for host in ["qc00", "qc02"] {
            rotation
                .endpoints
                .push(crate::model_rotation::RotationEndpointConfig {
                    host: host.to_string(),
                    family: "qwen".to_string(),
                    tier: "cpu".to_string(),
                    advisor: Some(crate::model_rotation::AdvisorRole::NotAdvisor),
                    ..Default::default()
                });
        }
        let providers = vec![
            ProviderProfile {
                name: "LlamaCppQC00".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3.5:9b".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(rotated.uri()),
                host_group: Some("native-qc00".to_string()),
                source: Some("ansible_llamacpp".to_string()),
                weight: 0.05,
                ..ProviderProfile::default()
            },
            ProviderProfile {
                name: "LlamaCppQC02".to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3.5:9b".to_string()),
                api_key: Some("llamacpp-local".to_string()),
                base_url: Some(old.uri()),
                host_group: Some("native-qc02".to_string()),
                source: Some("ansible_llamacpp".to_string()),
                weight: 0.05,
                ..ProviderProfile::default()
            },
        ];
        let mut config = GailConfig {
            providers,
            model_rotation: rotation,
            ..GailConfig::default()
        };
        // Per-host executor tokens list the scope themselves; a shared
        // token with the scope is not bound to a host.
        for (client_id, token) in [
            ("model-rotator-qc02", "qc02-token"),
            ("model-rotator-qc00", "qc00-token"),
            ("rotation-shared", "shared-token"),
        ] {
            config.security.api_tokens.push(ApiTokenConfig {
                client_id: client_id.to_string(),
                token: token.to_string(),
                scopes: vec!["model_rotation".to_string()],
            });
        }
        let service = test_service_with_config(config).await;
        service.model_rotation().expect("runtime").tick().await;
        let app = build_router(service);

        let chat = |model: &str| {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(
                    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
                        .to_string(),
                ))
                .unwrap()
        };
        for _ in 0..3 {
            let payload = read_json(app.clone().oneshot(chat("qwen-latest")).await.unwrap()).await;
            assert_eq!(payload["choices"][0]["message"]["content"], "from qwen4");
            assert_eq!(payload["model"], "qwen-latest");
        }
        let gate = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/model-rotation/gate?host=qc00")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let gate = read_json(gate).await;
        assert_eq!(gate["allow"], true, "{gate}");
        assert_eq!(gate["healthy_peers"], json!(["qc02"]));
        let unauthenticated = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/model-rotation")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
        let status = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/model-rotation")
                    .header("authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = read_json(status).await;
        assert_eq!(status["served"]["qc00"]["models"], json!(["qwen4:35b-a3b"]));
        assert_eq!(status["plan"]["mode"], "plan_only");
        assert!(
            status["catalog_error"].is_string(),
            "hub mock has no catalog"
        );
        // Executors report their facts with their own host's token; the
        // wildcard (`*`) token, a shared token and another host's token are
        // refused, as are unknown hosts.
        let report_as = |token: &str, host: &str| {
            Request::builder()
                .method("POST")
                .uri("/v1/model-rotation/status")
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(axum::body::Body::from(
                    json!({
                        "schema": crate::model_rotation::STATUS_SCHEMA,
                        "host": host,
                        "state": "keep",
                        "facts": {"measured_at_unix": 1, "mem_total_gib": 125.7},
                    })
                    .to_string(),
                ))
                .unwrap()
        };
        let wildcard = app
            .clone()
            .oneshot(report_as("secret", "qc02"))
            .await
            .unwrap();
        assert_eq!(wildcard.status(), StatusCode::UNAUTHORIZED);
        let shared = app
            .clone()
            .oneshot(report_as("shared-token", "qc02"))
            .await
            .unwrap();
        assert_eq!(shared.status(), StatusCode::BAD_REQUEST);
        let other_host = app
            .clone()
            .oneshot(report_as("qc00-token", "qc02"))
            .await
            .unwrap();
        assert_eq!(other_host.status(), StatusCode::BAD_REQUEST);
        assert!(!state.path().join("status/qc02.json").exists());
        let stored = app
            .clone()
            .oneshot(report_as("qc02-token", "QC02"))
            .await
            .unwrap();
        assert_eq!(stored.status(), StatusCode::OK);
        let stored = read_json(stored).await;
        assert_eq!(stored["host"], "qc02");
        assert!(state.path().join("status/qc02.json").exists());
        let refused = app
            .clone()
            .oneshot(report_as("qc02-token", "qc09"))
            .await
            .unwrap();
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        // The lease: qc02 takes it, qc00 (same tier) waits, qc02 gives it
        // back, then qc00 gets it.
        let lease = |token: &str, host: &str| {
            Request::builder()
                .method("POST")
                .uri("/v1/model-rotation/lease")
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(axum::body::Body::from(
                    json!({"host": host, "purpose": "canary"}).to_string(),
                ))
                .unwrap()
        };
        let granted = read_json(
            app.clone()
                .oneshot(lease("qc02-token", "qc02"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(granted["granted"], true, "{granted}");
        let waiting = read_json(
            app.clone()
                .oneshot(lease("qc00-token", "qc00"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(waiting["granted"], false, "{waiting}");
        assert_eq!(waiting["holders"], json!(["qc02"]));
        let wildcard = app.clone().oneshot(lease("secret", "qc00")).await.unwrap();
        assert_eq!(wildcard.status(), StatusCode::UNAUTHORIZED);
        let released = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/model-rotation/lease?host=qc02")
                    .header("authorization", "Bearer qc02-token")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(read_json(released).await["released"], true);
        let granted = read_json(
            app.clone()
                .oneshot(lease("qc00-token", "qc00"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(granted["granted"], true, "{granted}");
    }

    // ----- Advisor maintenance windows -----

    async fn maintenance_app() -> (Router, GailService, tempfile::TempDir) {
        let directory = tempdir().expect("temporary directory");
        let mut config = GailConfig::default();
        config.storage.metrics_path = directory.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path =
            directory.path().join("adaptive.json").display().to_string();
        config.storage.api_issues_path = directory.path().join("issues.json").display().to_string();
        config.storage.llm_ledger_path =
            directory.path().join("ledger.jsonl").display().to_string();
        config.storage.postgres_dsn = None;
        let advisor = |name: &str, host: &str| ProviderProfile {
            name: name.to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen4:35b-a3b".to_string()),
            api_key: Some("llamacpp-local".to_string()),
            base_url: Some(format!("http://{host}:9/v1")),
            source: Some("ansible_llamacpp".to_string()),
            ..ProviderProfile::default()
        };
        config.providers = vec![
            advisor("LlamaCppSM01", "127.0.0.2"),
            advisor("LlamaCppSM00", "127.0.0.3"),
        ];
        config.advisor_maintenance.allowed_endpoints = vec!["LlamaCppSM01".to_string()];
        config.security.api_tokens = vec![
            ApiTokenConfig {
                client_id: "gail-advisor-maintenance".to_string(),
                token: "maintenance-token".to_string(),
                scopes: vec![crate::advisor_maintenance::SCOPE.to_string()],
            },
            ApiTokenConfig {
                client_id: "everything".to_string(),
                token: "wildcard-token".to_string(),
                scopes: vec!["*".to_string()],
            },
            ApiTokenConfig {
                client_id: "dashboard".to_string(),
                token: "status-token".to_string(),
                scopes: vec!["status".to_string()],
            },
        ];
        let registry = crate::advisor_maintenance::AdvisorMaintenance::memory(&config, "serve");
        let service = GailService::new_with_advisor_maintenance(config, registry)
            .await
            .expect("service");
        (build_router(service.clone()), service, directory)
    }

    async fn maintenance_call(
        app: &Router,
        endpoint: &str,
        token: Option<&str>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .uri(format!("/v1/internal/advisors/{endpoint}/maintenance"))
            .method(if body.is_some() { "POST" } else { "GET" })
            .header("content-type", "application/json");
        if let Some(token) = token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let request = builder
            .body(axum::body::Body::from(
                body.map(|body| body.to_string()).unwrap_or_default(),
            ))
            .unwrap();
        let response = app.clone().oneshot(request).await.expect("response");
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
    async fn maintenance_needs_the_explicit_scope_and_an_allow_listed_endpoint() {
        let (app, service, _directory) = maintenance_app().await;
        let begin = json!({"action": "begin", "window_id": "w1", "expected_seconds": 600});
        let (status, _) = maintenance_call(&app, "LlamaCppSM01", None, Some(begin.clone())).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        // A wildcard token is not a maintenance token.
        let (status, _) = maintenance_call(
            &app,
            "LlamaCppSM01",
            Some("wildcard-token"),
            Some(begin.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = maintenance_call(
            &app,
            "LlamaCppSM01",
            Some("status-token"),
            Some(begin.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        // Least privilege: only allow-listed endpoints.
        let (status, body) = maintenance_call(
            &app,
            "LlamaCppSM00",
            Some("maintenance-token"),
            Some(begin.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "endpoint_not_allowed");
        let (status, _) =
            maintenance_call(&app, "LlamaCppSM00", Some("maintenance-token"), None).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(
            !service
                .advisor_maintenance()
                .excludes_profile(&service.config().providers[1]),
            "a refused request changes nothing"
        );
        // A status token may read an allow-listed endpoint's status.
        let (status, body) =
            maintenance_call(&app, "LlamaCppSM01", Some("status-token"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["state"], "serving");
        let (status, body) = maintenance_call(
            &app,
            "LlamaCppSM01",
            Some("maintenance-token"),
            Some(json!({"action": "pause"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "unknown_action");
    }

    #[tokio::test]
    async fn begin_answers_admission_and_status_tracks_the_window_to_its_end() {
        let (app, service, _directory) = maintenance_app().await;
        let (status, body) = maintenance_call(
            &app,
            "llamacppsm01",
            Some("maintenance-token"),
            Some(json!({
                "action": "begin",
                "window_id": "w1",
                "reason": "training run",
                "expected_seconds": 600,
                "ack_timeout_seconds": 120,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["admit"], true, "{body}");
        assert!(body["reason"].is_string(), "{body}");
        for check in ["quorum", "latency", "load"] {
            assert!(
                body["checks"][check]["pass"].is_boolean(),
                "{check}: {body}"
            );
        }
        assert_eq!(body["endpoint"], "LlamaCppSM01");
        assert_eq!(body["window_id"], "w1");
        assert!(
            matches!(body["state"].as_str(), Some("draining" | "absent")),
            "{body}"
        );
        assert!(body["queued"].is_number(), "{body}");
        let sm00 = &body["per_advisor"]["LlamaCppSM00"];
        for key in ["in_flight", "queued", "latency_ms"] {
            assert!(sm00.get(key).is_some(), "{key}: {body}");
        }
        for key in ["p50", "p90", "p99", "n", "window_s"] {
            assert!(sm00["latency_ms"].get(key).is_some(), "{key}: {body}");
        }
        assert!(
            service
                .advisor_maintenance()
                .excludes_profile(&service.config().providers[0])
        );

        let (status, body) =
            maintenance_call(&app, "LlamaCppSM01", Some("maintenance-token"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["window_id"], "w1");
        let (status, body) = maintenance_call(
            &app,
            "LlamaCppSM01",
            Some("maintenance-token"),
            Some(json!({"action": "begin", "window_id": "w2", "expected_seconds": 60})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(body["error"]["code"], "window_conflict");

        let trading = crate::advisor_maintenance::status_all(&service).await;
        assert_eq!(trading["endpoints"]["LlamaCppSM01"]["window_id"], "w1");

        let (status, body) = maintenance_call(
            &app,
            "LlamaCppSM01",
            Some("maintenance-token"),
            Some(json!({"action": "end", "window_id": "w1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body["end_requested_ts"].is_number(), "{body}");
    }
}
