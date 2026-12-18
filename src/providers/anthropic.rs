//! Anthropic Messages API adapter.
//!
//! Gail's requests are OpenAI-shaped ([`ProviderCompletionRequest`]); this
//! adapter translates them to `POST /v1/messages` and the reply back:
//! system and developer messages become the top-level `system` prompt,
//! assistant `tool_calls` become `tool_use` blocks, `role: "tool"` messages
//! become `tool_result` blocks, data-URL images and PDFs become base64
//! `image`/`document` blocks, OpenAI function tools become Anthropic tools,
//! a `json_schema` response format becomes `output_config.format` and
//! `reasoning_effort` becomes `output_config.effort`.
//!
//! The API rules that differ by model are kept in the `model_*` helpers
//! below: recent models reject sampling parameters, forced `tool_choice`
//! and disabling thinking, so those are only sent where they are accepted.
//! Thinking blocks are never returned to OpenAI-shaped callers, so their
//! histories carry none, which the API accepts.
//!
//! Callers that need the full Messages API (prompt-cache breakpoints,
//! thinking replay, server tools, betas) use Gail's native
//! `POST /v1/messages` route instead (`crate::anthropic_messages`).

use std::{
    env,
    time::{Duration, Instant},
};

use http::{HeaderMap, HeaderValue, header::CONTENT_TYPE};
use reqwest::Client;
use serde_json::{Map, Value, json};

use crate::{
    config::ProviderProfile,
    errors::{GailError, Result},
    models::{ChatMessage, ContentPart, MessageContent, ProviderCompletionRequest, TokenUsage},
};

use super::{
    ProviderHealth, ProviderInvocationResponse, TranscriptionInput, data_url_parts, env_bool,
    env_int, error_message, get_with_retries, post_json_with_retries, response_with_usage,
};

/// Endpoint the `anthropic` adapter uses when a profile names none.
pub const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
/// `anthropic-version` sent when the caller names none.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Beta that enables server-side refusal fallbacks (`fallbacks: "default"`).
pub const SERVER_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
/// Environment variable holding Gail's Anthropic API key.
pub const ANTHROPIC_API_KEY_ENV: &str = "ANTHROPIC_API_KEY";

const DEFAULT_MODEL: &str = "claude-opus-5-5";
const DEFAULT_MAX_TOKENS: u64 = 16_000;

#[derive(Clone)]
pub struct AnthropicProvider {
    client: Client,
    model: String,
    api_key: String,
    base_url: String,
}

impl AnthropicProvider {
    pub fn new(client: Client, profile: &ProviderProfile) -> Result<Self> {
        let api_key = resolve_api_key(profile, |name| env::var(name).ok())?;
        let model = profile
            .model
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .map(model_name)
            .unwrap_or_else(default_model);
        let base_url = normalize_base_url(
            profile
                .base_url
                .as_deref()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or(ANTHROPIC_DEFAULT_BASE_URL),
        );
        Ok(Self {
            client,
            model,
            api_key,
            base_url,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub async fn complete(
        &self,
        request: &ProviderCompletionRequest,
    ) -> Result<ProviderInvocationResponse> {
        let api_key = request
            .api_key
            .clone()
            .unwrap_or_else(|| self.api_key.clone());
        if api_key.trim().is_empty() {
            return Err(GailError::bad_request(format!(
                "{ANTHROPIC_API_KEY_ENV} not configured"
            )));
        }
        let model = request
            .model
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .map(model_name)
            .unwrap_or_else(|| self.model.clone());
        let fallbacks = server_fallbacks_enabled(&model);
        let betas: Vec<&str> = if fallbacks {
            vec![SERVER_FALLBACK_BETA]
        } else {
            Vec::new()
        };
        let headers = messages_headers(&api_key, None, &betas)?;
        let mut payload = build_payload(request, &model);
        if fallbacks {
            payload["fallbacks"] = json!("default");
        }
        let timeout = Duration::from_secs(
            request
                .timeout_seconds
                .unwrap_or(env_int("LLM_TIMEOUT_SECONDS", 180))
                .max(1),
        );
        let max_retries = env_int("LLM_MAX_RETRIES", 2) as usize;
        let url = format!("{}/v1/messages", self.base_url);
        let started = Instant::now();
        let response = post_json_with_retries(
            "anthropic",
            &self.client,
            &url,
            &headers,
            &payload,
            timeout,
            max_retries,
        )
        .await?;
        let latency_ms = started.elapsed().as_millis() as u64;
        let status = response.status();
        let body = response.text().await?;
        let data: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
        if !status.is_success() {
            return Err(GailError::upstream(
                "anthropic",
                Some(status),
                error_message(&data),
            ));
        }
        Ok(parse_response(data, latency_ms, &model))
    }

    pub async fn transcribe(
        &self,
        _input: &TranscriptionInput,
    ) -> Result<ProviderInvocationResponse> {
        Err(GailError::bad_request(
            "the anthropic provider does not transcribe audio",
        ))
    }

    pub async fn health(&self, timeout_seconds: Option<u64>) -> Result<ProviderHealth> {
        let headers = messages_headers(&self.api_key, None, &[])?;
        let started = Instant::now();
        let response = get_with_retries(
            "anthropic",
            &self.client,
            &format!("{}/v1/models?limit=1", self.base_url),
            &headers,
            Duration::from_secs(
                timeout_seconds
                    .unwrap_or(env_int("LLM_TIMEOUT_SECONDS", 60))
                    .max(1),
            ),
            env_int("LLM_MAX_RETRIES", 1) as usize,
        )
        .await?;
        let status = response.status();
        Ok(ProviderHealth {
            ok: status.is_success(),
            status_code: Some(status.as_u16()),
            latency_ms: Some(started.elapsed().as_millis() as u64),
            message: Some(if status.is_success() {
                "ok".to_string()
            } else {
                status.to_string()
            }),
            mode: Some("http".to_string()),
        })
    }
}

/// The profile's key, else `ANTHROPIC_API_KEY`. A caller-named endpoint gets
/// only the caller's key, never Gail's (GAIL-G01).
fn resolve_api_key(
    profile: &ProviderProfile,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<String> {
    if let Some(api_key) = profile.api_key.clone().filter(|key| !key.trim().is_empty()) {
        return Ok(api_key);
    }
    if profile.caller_endpoint {
        return Ok(String::new());
    }
    env_lookup(ANTHROPIC_API_KEY_ENV)
        .filter(|key| !key.trim().is_empty())
        .ok_or_else(|| GailError::bad_request(format!("{ANTHROPIC_API_KEY_ENV} not configured")))
}

/// Gail's own Anthropic credential and endpoint, for the native
/// `/v1/messages` route: the first configured `anthropic` provider with a
/// key, else `ANTHROPIC_API_KEY` against the public endpoint.
pub fn server_credential(providers: &[ProviderProfile]) -> Option<(String, String)> {
    let configured = providers.iter().find(|profile| {
        super::normalize_provider_type(&profile.provider_type) == "anthropic"
            && profile
                .api_key
                .as_deref()
                .is_some_and(|key| !key.trim().is_empty() && !key.contains("${"))
    });
    if let Some(profile) = configured {
        let base = profile
            .base_url
            .as_deref()
            .filter(|value| !value.trim().is_empty() && !value.contains("${"))
            .unwrap_or(ANTHROPIC_DEFAULT_BASE_URL);
        return Some((normalize_base_url(base), profile.api_key.clone()?));
    }
    env::var(ANTHROPIC_API_KEY_ENV)
        .ok()
        .filter(|key| !key.trim().is_empty())
        .map(|key| (ANTHROPIC_DEFAULT_BASE_URL.to_string(), key))
}

/// Request headers for the Messages API. `version` defaults to
/// [`ANTHROPIC_VERSION`]; `betas` become one `anthropic-beta` header.
pub fn messages_headers(api_key: &str, version: Option<&str>, betas: &[&str]) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        "anthropic-version",
        HeaderValue::from_str(version.unwrap_or(ANTHROPIC_VERSION))
            .map_err(|error| GailError::bad_request(error.to_string()))?,
    );
    if !api_key.trim().is_empty() {
        headers.insert(
            "x-api-key",
            HeaderValue::from_str(api_key.trim())
                .map_err(|error| GailError::bad_request(error.to_string()))?,
        );
    }
    let betas = betas
        .iter()
        .map(|beta| beta.trim())
        .filter(|beta| !beta.is_empty())
        .collect::<Vec<_>>();
    if !betas.is_empty() {
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_str(&betas.join(","))
                .map_err(|error| GailError::bad_request(error.to_string()))?,
        );
    }
    Ok(headers)
}

fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    // Accept a base written with the API version, as OpenAI-style bases are.
    trimmed.strip_suffix("/v1").unwrap_or(trimmed).to_string()
}

fn default_model() -> String {
    env::var("ANTHROPIC_DEFAULT_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| model_name(&value))
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

/// The bare model id: `anthropic/claude-opus-5-5` -> `claude-opus-5-5`.
pub fn model_name(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("anthropic/")
        .or_else(|| trimmed.strip_prefix("anthropic:"))
        .unwrap_or(trimmed)
        .to_string()
}

fn lowered(model: &str) -> String {
    model_name(model).to_ascii_lowercase()
}

/// Models that reject a forced `tool_choice` (`any` or a named tool).
fn model_rejects_forced_tool_choice(model: &str) -> bool {
    let model = lowered(model);
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
    ]
    .iter()
    .any(|prefix| model.starts_with(prefix))
}

/// Models that still accept `temperature` (later ones reject sampling
/// parameters with a 400).
fn model_accepts_sampling(model: &str) -> bool {
    let model = lowered(model);
    model.starts_with("claude-3")
        || model.contains("-4-5")
        || model.contains("-4-6")
        || model.starts_with("claude-sonnet-4-2")
        || model.starts_with("claude-opus-4-1")
        || model.starts_with("claude-opus-4-2")
}

/// Models that take `output_config.effort`.
fn model_accepts_effort(model: &str) -> bool {
    let model = lowered(model);
    !(model.starts_with("claude-3")
        || model.starts_with("claude-haiku-4")
        || model.starts_with("claude-sonnet-4-5")
        || model.starts_with("claude-sonnet-4-2")
        || model.starts_with("claude-opus-4-1")
        || model.starts_with("claude-opus-4-2"))
}

/// Models whose highest effort below `max` is `high` (no `xhigh`).
fn model_lacks_xhigh(model: &str) -> bool {
    let model = lowered(model);
    model.contains("-4-6") || model.starts_with("claude-opus-4-5")
}

/// Models that run without thinking unless `thinking` is sent.
fn model_needs_explicit_thinking(model: &str) -> bool {
    let model = lowered(model);
    model.starts_with("claude-opus-4-6")
        || model.starts_with("claude-opus-4-7")
        || model.starts_with("claude-opus-4-8")
        || model.starts_with("claude-sonnet-4-6")
}

/// Models that accept `thinking: {type: "disabled"}`.
fn model_accepts_disabled_thinking(model: &str) -> bool {
    let model = lowered(model);
    model_needs_explicit_thinking(&model) || model == "claude-sonnet-5" || model == "claude-opus-5"
}

/// Models served with server-side refusal fallbacks by default.
fn server_fallbacks_enabled(model: &str) -> bool {
    if !env_bool("ANTHROPIC_SERVER_FALLBACKS", true) {
        return false;
    }
    let model = lowered(model);
    model == "claude-opus-5"
        || model.starts_with("claude-opus-5-5")
        || model.starts_with("claude-sonnet-5-5")
        || model.starts_with("claude-fable-5-1")
        || model.starts_with("claude-fable-5-2")
}

fn effort_for(model: &str, requested: &str) -> Option<&'static str> {
    if !model_accepts_effort(model) {
        return None;
    }
    let effort = match requested.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        _ => return None,
    };
    Some(if effort == "xhigh" && model_lacks_xhigh(model) {
        "high"
    } else {
        effort
    })
}

/// The Messages API request for `request` on `model`.
pub fn build_payload(request: &ProviderCompletionRequest, model: &str) -> Value {
    let (mut system_parts, messages) = convert_messages(&request.messages);
    if let Some(system) = request
        .system
        .as_deref()
        .filter(|text| !text.trim().is_empty())
    {
        system_parts.insert(0, system.to_string());
    }
    let max_tokens = request
        .max_tokens
        .map(u64::from)
        .unwrap_or_else(|| env_int("ANTHROPIC_MAX_TOKENS", DEFAULT_MAX_TOKENS))
        .max(1);
    let mut payload = json!({
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    });
    if !system_parts.is_empty() {
        payload["system"] = json!(system_parts.join("\n\n"));
    }
    if env_bool("ANTHROPIC_PROMPT_CACHE", true) {
        payload["cache_control"] = json!({"type": "ephemeral"});
    }
    if let Some(temperature) = request.temperature
        && model_accepts_sampling(model)
    {
        payload["temperature"] = json!(temperature.clamp(0.0, 1.0));
    }
    let extensions = &request.extensions;
    if let Some(tools) = extensions.tools() {
        let tools = convert_tools(tools);
        if !tools.is_empty() {
            payload["tools"] = json!(tools);
            if let Some(choice) = convert_tool_choice(
                extensions.tool_choice.as_ref(),
                extensions.parallel_tool_calls,
                model,
            ) {
                payload["tool_choice"] = choice;
            }
        }
    }
    let mut output_config = Map::new();
    if let Some(effort) = request
        .reasoning_effort
        .as_deref()
        .and_then(|effort| effort_for(model, effort))
    {
        output_config.insert("effort".to_string(), json!(effort));
    }
    if let Some(schema) = extensions.response_format.as_ref().and_then(json_schema_of) {
        output_config.insert(
            "format".to_string(),
            json!({"type": "json_schema", "schema": schema}),
        );
    }
    if !output_config.is_empty() {
        payload["output_config"] = Value::Object(output_config);
    }
    match extensions.enable_thinking {
        Some(true) if model_needs_explicit_thinking(model) => {
            payload["thinking"] = json!({"type": "adaptive"});
        }
        Some(false) if model_accepts_disabled_thinking(model) => {
            payload["thinking"] = json!({"type": "disabled"});
        }
        _ => {}
    }
    payload
}

/// The schema of an OpenAI `json_schema` response format.
fn json_schema_of(format: &Value) -> Option<Value> {
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return None;
    }
    format
        .get("json_schema")
        .and_then(|spec| spec.get("schema"))
        .or_else(|| format.get("schema"))
        .filter(|schema| schema.is_object())
        .cloned()
}

fn convert_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            let name = function.get("name").and_then(Value::as_str)?;
            let mut out = json!({
                "name": name,
                "input_schema": function
                    .get("parameters")
                    .filter(|schema| schema.is_object())
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
            if let Some(description) = function.get("description").and_then(Value::as_str) {
                out["description"] = json!(description);
            }
            Some(out)
        })
        .collect()
}

fn convert_tool_choice(
    choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    model: &str,
) -> Option<Value> {
    let forced_ok = !model_rejects_forced_tool_choice(model);
    let mut out = match choice {
        None => json!({"type": "auto"}),
        Some(Value::String(mode)) => match mode.as_str() {
            "none" => return Some(json!({"type": "none"})),
            "required" | "any" if forced_ok => json!({"type": "any"}),
            _ => json!({"type": "auto"}),
        },
        Some(object) => match object
            .get("function")
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
        {
            Some(name) if forced_ok => json!({"type": "tool", "name": name}),
            _ => json!({"type": "auto"}),
        },
    };
    if parallel_tool_calls == Some(false) {
        out["disable_parallel_tool_use"] = json!(true);
    } else if choice.is_none() {
        return None;
    }
    Some(out)
}

/// OpenAI-shaped history -> (extra system text, Anthropic messages).
/// Consecutive messages with the same role are merged, as the API needs
/// user and assistant turns to alternate.
pub fn convert_messages(messages: &[ChatMessage]) -> (Vec<String>, Vec<Value>) {
    let mut system = Vec::new();
    let mut turns: Vec<(String, Vec<Value>)> = Vec::new();
    for message in messages {
        let role = message.role.trim().to_ascii_lowercase();
        let (role, blocks) = match role.as_str() {
            "system" | "developer" => {
                let text = message.flattened_text();
                if !text.trim().is_empty() {
                    system.push(text);
                }
                continue;
            }
            "tool" | "function" => ("user", vec![tool_result_block(message)]),
            "assistant" => ("assistant", assistant_blocks(message)),
            _ => ("user", content_blocks(&message.content)),
        };
        if blocks.is_empty() {
            continue;
        }
        match turns.last_mut() {
            Some((last_role, last_blocks)) if last_role == role => last_blocks.extend(blocks),
            _ => turns.push((role.to_string(), blocks)),
        }
    }
    if turns.first().is_some_and(|(role, _)| role == "assistant") {
        turns.insert(
            0,
            (
                "user".to_string(),
                vec![json!({"type": "text", "text": "(conversation continues)"})],
            ),
        );
    }
    let messages = turns
        .into_iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect();
    (system, messages)
}

fn tool_result_block(message: &ChatMessage) -> Value {
    let text = message.flattened_text();
    json!({
        "type": "tool_result",
        "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
        "content": if text.is_empty() { "(no output)".to_string() } else { text },
    })
}

fn assistant_blocks(message: &ChatMessage) -> Vec<Value> {
    let mut blocks = Vec::new();
    let text = message.flattened_text();
    if !text.trim().is_empty() {
        blocks.push(json!({"type": "text", "text": text}));
    }
    for (index, call) in message.tool_calls().unwrap_or_default().iter().enumerate() {
        let function = call.get("function").unwrap_or(call);
        let Some(name) = function.get("name").and_then(Value::as_str) else {
            continue;
        };
        let input = match function.get("arguments") {
            Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({})),
            Some(value) if value.is_object() => value.clone(),
            _ => json!({}),
        };
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("call_{index}"));
        blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
    }
    blocks
}

fn content_blocks(content: &MessageContent) -> Vec<Value> {
    match content {
        MessageContent::Text(text) if text.trim().is_empty() => Vec::new(),
        MessageContent::Text(text) => vec![json!({"type": "text", "text": text})],
        MessageContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } if text.trim().is_empty() => None,
                ContentPart::Text { text } => Some(json!({"type": "text", "text": text})),
                ContentPart::ImageUrl { image_url } => media_block(&image_url.url),
            })
            .collect(),
    }
}

fn media_block(url: &str) -> Option<Value> {
    if let Some((mime, data)) = data_url_parts(url) {
        let kind = if mime.starts_with("image/") {
            "image"
        } else if mime == "application/pdf" {
            "document"
        } else {
            return Some(json!({"type": "text", "text": format!("[attachment: {mime}]")}));
        };
        return Some(json!({
            "type": kind,
            "source": {"type": "base64", "media_type": mime, "data": data},
        }));
    }
    if url.starts_with("https://") || url.starts_with("http://") {
        return Some(json!({"type": "image", "source": {"type": "url", "url": url}}));
    }
    None
}

/// A Messages API reply as Gail's provider response: text, OpenAI-shaped
/// tool calls, any returned thinking text, finish reason and usage.
pub fn parse_response(
    data: Value,
    latency_ms: u64,
    model_requested: &str,
) -> ProviderInvocationResponse {
    let model = data
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(model_requested)
        .to_string();
    let mut text = String::new();
    let mut reasoning = Vec::new();
    let mut tool_calls = Vec::new();
    for block in data
        .get("content")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(block.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("thinking") => {
                if let Some(thought) = block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .filter(|thought| !thought.trim().is_empty())
                {
                    reasoning.push(thought.to_string());
                }
            }
            Some("tool_use") => {
                let arguments = block
                    .get("input")
                    .cloned()
                    .unwrap_or_else(|| json!({}))
                    .to_string();
                tool_calls.push(json!({
                    "id": block.get("id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {
                        "name": block.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": arguments,
                    },
                }));
            }
            _ => {}
        }
    }
    let finish_reason = data
        .get("stop_reason")
        .and_then(Value::as_str)
        .map(|reason| {
            match reason {
                "end_turn" | "stop_sequence" | "pause_turn" => "stop",
                "tool_use" => "tool_calls",
                "max_tokens" | "model_context_window_exceeded" => "length",
                "refusal" => "content_filter",
                other => other,
            }
            .to_string()
        });
    let usage = usage_of(&data);
    let mut response = response_with_usage(text, data, latency_ms, "anthropic", &model, usage);
    if !tool_calls.is_empty() {
        response.tool_calls = Some(tool_calls);
    }
    if !reasoning.is_empty() {
        response.reasoning_content = Some(reasoning.join("\n\n"));
    }
    response.finish_reason = finish_reason;
    response
}

/// Token usage of a Messages API reply. Cache reads and writes count as
/// prompt tokens; `cached` is the cache reads.
pub fn usage_of(data: &Value) -> Option<TokenUsage> {
    let usage = data.get("usage")?;
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    let cache_read = count("cache_read_input_tokens");
    let prompt = count("input_tokens") + cache_read + count("cache_creation_input_tokens");
    let completion = count("output_tokens");
    let clamp = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
    Some(TokenUsage {
        prompt: Some(clamp(prompt)),
        completion: Some(clamp(completion)),
        total: Some(clamp(prompt + completion)),
        cached: Some(clamp(cache_read)),
        cost: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ChatExtensions, ImageUrlValue};

    fn request(messages: Vec<ChatMessage>) -> ProviderCompletionRequest {
        ProviderCompletionRequest {
            provider: "anthropic".to_string(),
            model: Some("anthropic/claude-opus-5-5".to_string()),
            api_key: None,
            access_token: None,
            base_url: None,
            messages,
            system: Some("Be brief.".to_string()),
            max_tokens: Some(512),
            temperature: Some(0.3),
            timeout_seconds: None,
            reasoning_effort: Some("medium".to_string()),
            request_category: None,
            workflow: None,
            role: None,
            min_model_size_b: None,
            strict_no_downgrade: None,
            source: None,
            request_profile: None,
            extensions: ChatExtensions::default(),
        }
    }

    fn message(role: &str, text: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: MessageContent::Text(text.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn model_prefix_is_stripped() {
        assert_eq!(model_name("anthropic/claude-opus-5-5"), "claude-opus-5-5");
        assert_eq!(model_name(" claude-sonnet-5-5 "), "claude-sonnet-5-5");
    }

    #[test]
    fn payload_moves_system_and_drops_rejected_sampling() {
        let mut req = request(vec![
            message("system", "House rules."),
            message("user", "Hello"),
        ]);
        req.extensions.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "object"}},
        }));
        let payload = build_payload(&req, "claude-opus-5-5");
        assert_eq!(payload["system"], "Be brief.\n\nHouse rules.");
        assert_eq!(payload["max_tokens"], 512);
        assert!(payload.get("temperature").is_none());
        assert!(payload.get("thinking").is_none());
        assert_eq!(payload["output_config"]["effort"], "medium");
        assert_eq!(payload["output_config"]["format"]["type"], "json_schema");
        assert_eq!(payload["cache_control"]["type"], "ephemeral");
        assert_eq!(payload["messages"][0]["role"], "user");
        assert_eq!(payload["messages"][0]["content"][0]["text"], "Hello");
    }

    #[test]
    fn older_models_keep_temperature_and_skip_xhigh() {
        let mut req = request(vec![message("user", "Hi")]);
        req.reasoning_effort = Some("xhigh".to_string());
        let payload = build_payload(&req, "claude-sonnet-4-6");
        let temperature = payload["temperature"].as_f64().unwrap();
        assert!((temperature - 0.3).abs() < 1e-6);
        assert_eq!(payload["output_config"]["effort"], "high");
        let haiku = build_payload(&req, "claude-haiku-4-5");
        assert!(haiku.get("output_config").is_none());
    }

    #[test]
    fn tool_history_round_trips_to_blocks() {
        let mut assistant = message("assistant", "");
        assistant.tool_calls = Some(vec![json!({
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"q\":\"tea\"}"},
        })]);
        let mut tool = message("tool", "42");
        tool.tool_call_id = Some("call_1".to_string());
        let mut req = request(vec![message("user", "Find tea"), assistant, tool]);
        req.extensions.tools = Some(json!([{
            "type": "function",
            "function": {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}},
        }]));
        req.extensions.tool_choice = Some(json!("required"));
        let payload = build_payload(&req, "claude-opus-5-5");
        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["content"][0]["type"], "tool_use");
        assert_eq!(messages[1]["content"][0]["input"]["q"], "tea");
        assert_eq!(messages[2]["content"][0]["type"], "tool_result");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "call_1");
        assert_eq!(payload["tools"][0]["name"], "lookup");
        assert_eq!(payload["tools"][0]["input_schema"]["type"], "object");
        // Opus 5.5 rejects a forced tool choice, so it is relaxed to auto.
        assert_eq!(payload["tool_choice"]["type"], "auto");
        let older = build_payload(&req, "claude-opus-4-8");
        assert_eq!(older["tool_choice"]["type"], "any");
    }

    #[test]
    fn images_and_pdfs_become_base64_blocks() {
        let user = ChatMessage {
            role: "user".to_string(),
            content: MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "Read this".to_string(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrlValue {
                        url: "data:image/jpeg;base64,AAAA".to_string(),
                    },
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrlValue {
                        url: "data:application/pdf;base64,BBBB".to_string(),
                    },
                },
            ]),
            ..Default::default()
        };
        let (_, messages) = convert_messages(&[user]);
        let content = messages[0]["content"].as_array().unwrap();
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["source"]["media_type"], "image/jpeg");
        assert_eq!(content[2]["type"], "document");
        assert_eq!(content[2]["source"]["data"], "BBBB");
    }

    #[test]
    fn consecutive_roles_merge_and_leading_assistant_is_preceded() {
        let (_, messages) = convert_messages(&[
            message("assistant", "Earlier reply"),
            message("user", "One"),
            message("user", "Two"),
        ]);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[2]["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn reply_parses_text_tools_and_usage() {
        let data = json!({
            "model": "claude-opus-5-5",
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "tea"}},
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 20,
            },
        });
        let reply = parse_response(data, 12, "claude-opus-5-5");
        assert_eq!(reply.text, "Checking.");
        assert_eq!(reply.provider, "anthropic");
        assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
        assert!(reply.reasoning_content.is_none());
        let calls = reply.tool_calls().unwrap();
        assert_eq!(calls[0]["function"]["name"], "lookup");
        assert_eq!(calls[0]["function"]["arguments"], "{\"q\":\"tea\"}");
        let usage = reply.usage.unwrap();
        assert_eq!(usage.prompt, Some(130));
        assert_eq!(usage.cached, Some(100));
        assert_eq!(usage.total, Some(135));
    }

    #[test]
    fn caller_endpoint_never_gets_the_server_key() {
        let profile = ProviderProfile {
            caller_endpoint: true,
            ..Default::default()
        };
        let key = resolve_api_key(&profile, |_| Some("server-key".to_string())).unwrap();
        assert!(key.is_empty());
        let configured = ProviderProfile::default();
        let key = resolve_api_key(&configured, |_| Some("server-key".to_string())).unwrap();
        assert_eq!(key, "server-key");
    }

    #[test]
    fn headers_carry_version_key_and_betas() {
        let headers = messages_headers("k", None, &[SERVER_FALLBACK_BETA]).unwrap();
        assert_eq!(headers["anthropic-version"], ANTHROPIC_VERSION);
        assert_eq!(headers["x-api-key"], "k");
        assert_eq!(headers["anthropic-beta"], SERVER_FALLBACK_BETA);
    }
}
