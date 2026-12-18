//! `POST /v1/messages`: Anthropic's Messages API through Gail.
//!
//! The request body is forwarded to Anthropic unchanged, with Gail's own
//! Anthropic credential, so callers keep every Messages API feature (prompt
//! cache breakpoints, thinking replay, tool search, server tools, betas)
//! that the OpenAI-shaped routes cannot carry. Callers authenticate with
//! their Gail bearer token (`Authorization: Bearer`; in the Anthropic SDKs,
//! the auth token setting or `ANTHROPIC_AUTH_TOKEN`) and may pass
//! `anthropic-version` and `anthropic-beta`, which are forwarded.
//!
//! Like every other Gail completion, the exchange is mirrored to AARNN
//! (input before the call, output after it) and recorded in the LLM ledger,
//! from which the mirror worker replays anything not delivered inline.
//! Images and documents reach the ledger and the mirror only as `[image]`
//! and `[document]` markers. The reply is returned to the caller as soon as
//! Anthropic answers; the output mirror and the ledger record follow in the
//! background.
//!
//! Streaming (`"stream": true`) is not supported on this route yet.

use std::time::{Duration, Instant};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use rand::Rng;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{
    errors::Result,
    llm_ledger::LlmLedgerRecord,
    models::{AarnnMirrorDirection, ChatMessage, MessageContent},
    orchestration::GailService,
    providers::{
        anthropic::{ANTHROPIC_VERSION, server_credential, usage_of},
        env_float, env_int,
    },
};

/// The route, for the router and the governance guard.
pub const ROUTE: &str = "/v1/messages";
/// The largest request body accepted (Anthropic's own limit).
pub const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;

const WORKFLOW: &str = "anthropic_messages";
const ROLE: &str = "assistant";

/// An error in the Messages API's own shape, so Anthropic SDKs can read it.
fn api_error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "type": "error",
        "error": {"type": kind, "message": message.into()},
    });
    (status, axum::Json(body)).into_response()
}

pub async fn messages(
    State(service): State<GailService>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let auth = service.authorize(&headers, "llm")?;
    let client_id = auth.client_id.unwrap_or_else(|| "unknown".to_string());
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value @ Value::Object(_)) => value,
        _ => {
            return Ok(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "the request body must be a JSON object",
            ));
        }
    };
    let Some(model) = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model: field required",
        ));
    };
    if !request.get("messages").is_some_and(Value::is_array) {
        return Ok(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages: field required",
        ));
    }
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return Ok(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "streaming is not supported through Gail's /v1/messages yet; send \"stream\": false",
        ));
    }
    let Some((base_url, api_key)) = server_credential(&service.config().providers) else {
        return Ok(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "Anthropic is not configured on this Gail (set ANTHROPIC_API_KEY)",
        ));
    };

    let request_id = Uuid::new_v4().to_string();
    let exchange = Exchange::from_request(&request, &model, &client_id, &request_id);
    let mirror_input = service
        .spawn_aarnn_mirror(service.build_aarnn_exchange(
            &request_id,
            &request_id,
            WORKFLOW,
            ROLE,
            AarnnMirrorDirection::Input,
            Some("anthropic"),
            Some(model.as_str()),
            None,
            exchange.system.as_deref(),
            None,
            exchange.prompt_text.as_str(),
            &exchange.messages,
        ))
        .await;

    let version = headers
        .get("anthropic-version")
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(ANTHROPIC_VERSION);
    let beta = headers
        .get("anthropic-beta")
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.trim().is_empty());
    let started = Instant::now();
    let upstream = forward(&service, &base_url, &api_key, version, beta, body).await;
    let latency_ms = started.elapsed().as_millis() as u64;

    let (status, content_type, anthropic_request_id, reply) = match upstream {
        Ok(parts) => parts,
        Err(message) => {
            let background = service.clone();
            tokio::spawn(async move {
                let _ = background.await_aarnn_mirror_task(mirror_input).await;
                exchange
                    .record(&background, "error", None, Some(message), latency_ms, None)
                    .await;
            });
            return Ok(api_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Gail could not reach Anthropic",
            ));
        }
    };

    let parsed: Option<Value> = serde_json::from_slice(&reply).ok();
    let background = service.clone();
    let parsed_for_record = parsed.clone();
    tokio::spawn(async move {
        let mirror_input = background.await_aarnn_mirror_task(mirror_input).await;
        if status.is_success() {
            let data = parsed_for_record.unwrap_or(Value::Null);
            let reply_text = reply_record_text(&data);
            let reply_model = data
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(exchange.model.as_str())
                .to_string();
            let mirror_output = if reply_text.trim().is_empty() {
                None
            } else {
                background
                    .run_aarnn_output_mirror(
                        &exchange.request_id,
                        &exchange.request_id,
                        WORKFLOW,
                        ROLE,
                        Some("anthropic"),
                        Some(reply_model.as_str()),
                        None,
                        exchange.system.as_deref(),
                        Some(exchange.prompt_text.as_str()),
                        reply_text.as_str(),
                        &exchange.messages,
                    )
                    .await
            };
            let delivery = crate::aarnn_bridge::inline_delivery_metadata(
                mirror_input.as_ref(),
                mirror_output.as_ref(),
            );
            exchange
                .record(
                    &background,
                    "ok",
                    Some((reply_text, reply_model, data)),
                    None,
                    latency_ms,
                    Some(delivery),
                )
                .await;
        } else {
            let message = parsed_for_record
                .as_ref()
                .map(crate::providers::error_message)
                .unwrap_or_else(|| format!("Anthropic returned {status}"));
            exchange
                .record(
                    &background,
                    "error",
                    None,
                    Some(format!("{}: {message}", status.as_u16())),
                    latency_ms,
                    None,
                )
                .await;
        }
    });

    let mut response = Response::new(Body::from(reply));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        content_type.unwrap_or_else(|| HeaderValue::from_static("application/json")),
    );
    if let Some(id) = anthropic_request_id {
        headers.insert("request-id", id);
    }
    if let Ok(id) = HeaderValue::from_str(&request_id) {
        headers.insert("x-gail-request-id", id);
    }
    Ok(response)
}

type Upstream = (StatusCode, Option<HeaderValue>, Option<HeaderValue>, Bytes);

/// POST the caller's body to Anthropic, retrying rate limits, overload and
/// server errors with backoff. `Err` only when no answer arrived at all.
async fn forward(
    service: &GailService,
    base_url: &str,
    api_key: &str,
    version: &str,
    beta: Option<&str>,
    body: Bytes,
) -> std::result::Result<Upstream, String> {
    let url = format!("{base_url}/v1/messages");
    let timeout = Duration::from_secs(env_int("ANTHROPIC_TIMEOUT_SECONDS", 600).max(1));
    let max_retries = env_int("LLM_MAX_RETRIES", 2) as usize;
    let base = env_float("LLM_BACKOFF_BASE", 0.5);
    let max_backoff = env_float("LLM_BACKOFF_MAX", 8.0);
    let mut attempt = 0usize;
    loop {
        let mut request = service
            .http_client()
            .post(&url)
            .timeout(timeout)
            .header("content-type", "application/json")
            .header("x-api-key", api_key)
            .header("anthropic-version", version)
            .body(body.clone());
        if let Some(beta) = beta {
            request = request.header("anthropic-beta", beta);
        }
        let retry_delay = |retry_after: Option<f64>, attempt: usize| {
            retry_after.unwrap_or_else(|| {
                let jitter = rand::rng().random_range(0.0..0.2);
                (base * 2_f64.powi(attempt as i32)).min(max_backoff) + jitter
            })
        };
        match request.send().await {
            Ok(response) => {
                let status = response.status();
                let retryable = matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504 | 529);
                if retryable && attempt < max_retries {
                    let retry_after = response
                        .headers()
                        .get("retry-after")
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.parse::<f64>().ok())
                        .map(|seconds| seconds.min(max_backoff));
                    tokio::time::sleep(Duration::from_secs_f64(retry_delay(retry_after, attempt)))
                        .await;
                    attempt += 1;
                    continue;
                }
                let content_type = response.headers().get("content-type").cloned();
                let request_id = response.headers().get("request-id").cloned();
                let bytes = response.bytes().await.map_err(|error| error.to_string())?;
                return Ok((
                    StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                    content_type.and_then(|value| HeaderValue::from_bytes(value.as_bytes()).ok()),
                    request_id.and_then(|value| HeaderValue::from_bytes(value.as_bytes()).ok()),
                    bytes,
                ));
            }
            Err(error) if attempt < max_retries => {
                tracing::debug!(attempt, error = %error, "retrying Anthropic request");
                tokio::time::sleep(Duration::from_secs_f64(retry_delay(None, attempt))).await;
                attempt += 1;
            }
            Err(error) => return Err(error.to_string()),
        }
    }
}

/// What the mirror and the ledger keep of one request: plain text only.
struct Exchange {
    request_id: String,
    client_id: String,
    model: String,
    system: Option<String>,
    prompt_text: String,
    messages: Vec<ChatMessage>,
    max_tokens: Option<u64>,
}

impl Exchange {
    fn from_request(request: &Value, model: &str, client_id: &str, request_id: &str) -> Self {
        let system = request
            .get("system")
            .map(content_text)
            .filter(|text| !text.trim().is_empty());
        let messages: Vec<ChatMessage> = request
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter_map(|message| {
                let role = message.get("role").and_then(Value::as_str)?.to_string();
                let text = message.get("content").map(content_text).unwrap_or_default();
                Some(ChatMessage {
                    role,
                    content: MessageContent::Text(text),
                    ..Default::default()
                })
            })
            .collect();
        let prompt_text = crate::providers::flatten_prompt_text(&messages, system.as_deref());
        Self {
            request_id: request_id.to_string(),
            client_id: client_id.to_string(),
            model: model.to_string(),
            system,
            prompt_text,
            messages,
            max_tokens: request.get("max_tokens").and_then(Value::as_u64),
        }
    }

    async fn record(
        &self,
        service: &GailService,
        status: &str,
        reply: Option<(String, String, Value)>,
        error_text: Option<String>,
        latency_ms: u64,
        delivery: Option<Value>,
    ) {
        let (response_text, model_resolved, data) = match reply {
            Some((text, model, data)) => (Some(text), Some(model), Some(data)),
            None => (None, None, None),
        };
        let usage = data
            .as_ref()
            .and_then(usage_of)
            .and_then(|usage| serde_json::to_value(usage).ok());
        let mut metadata = json!({
            "source": WORKFLOW,
            "client_id": self.client_id,
            "request_max_tokens": self.max_tokens,
            "stop_reason": data.as_ref().and_then(|data| data.get("stop_reason")).cloned(),
        });
        if let Some(delivery) = delivery {
            metadata[crate::aarnn_bridge::INLINE_DELIVERY_METADATA_KEY] = delivery;
        }
        service
            .record_llm_interaction(LlmLedgerRecord {
                request_id: self.request_id.clone(),
                conversation_id: self.request_id.clone(),
                workflow: WORKFLOW.to_string(),
                role: ROLE.to_string(),
                provider_requested: Some("anthropic".to_string()),
                model_requested: Some(self.model.clone()),
                provider_resolved: model_resolved.as_ref().map(|_| "anthropic".to_string()),
                model_resolved,
                request_category: None,
                system_prompt: self.system.clone(),
                prompt_text: self.prompt_text.clone(),
                response_text,
                message_roles: self.messages.iter().map(|m| m.role.clone()).collect(),
                status: status.to_string(),
                error_text,
                latency_ms: Some(latency_ms),
                usage,
                raw: None,
                metadata: Some(metadata),
                ..Default::default()
            })
            .await;
    }
}

/// Plain text of a `system` value or a message's `content`: text blocks as
/// they are, tool calls and results summarised, images and documents as
/// markers, thinking left out.
pub fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(block_text)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn block_text(block: &Value) -> Option<String> {
    match block.get("type").and_then(Value::as_str)? {
        "text" => block
            .get("text")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        "tool_use" | "server_tool_use" => Some(format!(
            "[tool call {}] {}",
            block.get("name").and_then(Value::as_str).unwrap_or("tool"),
            block.get("input").cloned().unwrap_or(Value::Null)
        )),
        "tool_result" => {
            let inner = block.get("content").map(content_text).unwrap_or_default();
            Some(format!("[tool result] {inner}"))
        }
        "image" => Some("[image]".to_string()),
        "document" => Some("[document]".to_string()),
        _ => None,
    }
}

/// The reply as the ledger and the output mirror see it.
fn reply_record_text(data: &Value) -> String {
    data.get("content").map(content_text).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_text_keeps_text_and_marks_media() {
        let content = json!([
            {"type": "text", "text": "Read this bill"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}},
            {"type": "thinking", "thinking": "secret", "signature": "x"},
            {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": 1}},
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "42"}]},
        ]);
        let text = content_text(&content);
        assert!(text.contains("Read this bill"));
        assert!(text.contains("[image]"));
        assert!(!text.contains("AAAA"));
        assert!(!text.contains("secret"));
        assert!(text.contains("[tool call lookup] {\"q\":1}"));
        assert!(text.contains("[tool result] 42"));
    }

    #[test]
    fn exchange_flattens_system_and_messages() {
        let request = json!({
            "model": "claude-opus-5-5",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "House rules", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "Hello"}],
        });
        let exchange = Exchange::from_request(&request, "claude-opus-5-5", "day2day", "r1");
        assert_eq!(exchange.system.as_deref(), Some("House rules"));
        assert_eq!(exchange.messages.len(), 1);
        assert!(exchange.prompt_text.contains("House rules"));
        assert!(exchange.prompt_text.contains("Hello"));
        assert_eq!(exchange.max_tokens, Some(100));
    }
}
