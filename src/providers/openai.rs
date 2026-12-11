use std::{
    env,
    net::IpAddr,
    time::{Duration, Instant},
};

use http::{HeaderMap, StatusCode};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::time::sleep;

use crate::{
    adaptive_schema, agentic,
    config::ProviderProfile,
    errors::{GailError, Result},
    models::{ChatMessage, MessageContent, ProviderCompletionRequest, TokenUsage},
};

use super::{
    ProviderHealth, ProviderInvocationResponse, TranscriptionInput, auth_headers, env_bool,
    env_int, error_message, get_with_retries, is_model_not_found, looks_like_json_request,
    post_json_with_retries, prompt_cache_key, response_with_usage, total_input_chars,
};

const DEFAULT_GENERATION_BUDGET_TOKENS: u32 = 16_384;

/// Endpoint the `openai` adapter uses when a profile names none.
pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// Endpoint the `nvidia` adapter uses when a profile names none.
pub const NVIDIA_DEFAULT_BASE_URL: &str = "https://integrate.api.nvidia.com/v1";

#[derive(Clone)]
pub struct OpenAIProvider {
    client: Client,
    provider_name: String,
    model: String,
    default_model: String,
    api_key: String,
    base_url: String,
    supports_responses: bool,
    supports_transcriptions: bool,
    supports_prompt_cache: bool,
}

impl OpenAIProvider {
    pub fn new(client: Client, profile: &ProviderProfile) -> Result<Self> {
        Self::new_with_settings(
            client,
            profile,
            "openai",
            "OPENAI_API_KEY",
            "OPENAI_DEFAULT_MODEL",
            OPENAI_DEFAULT_BASE_URL,
            "gpt-5.3-codex",
            true,
            true,
            true,
        )
    }

    pub fn new_nvidia(client: Client, profile: &ProviderProfile) -> Result<Self> {
        Self::new_with_settings(
            client,
            profile,
            "nvidia",
            "NVIDIA_API_KEY",
            "NVIDIA_DEFAULT_MODEL",
            NVIDIA_DEFAULT_BASE_URL,
            "moonshotai/kimi-k2-instruct-0905",
            false,
            false,
            false,
        )
    }

    fn new_with_settings(
        client: Client,
        profile: &ProviderProfile,
        provider_name: &str,
        api_key_env: &str,
        default_model_env: &str,
        default_base_url: &str,
        default_model_fallback: &str,
        supports_responses: bool,
        supports_transcriptions: bool,
        supports_prompt_cache: bool,
    ) -> Result<Self> {
        let api_key = resolve_api_key(profile, api_key_env, |name| env::var(name).ok())?;
        let default_model =
            env::var(default_model_env).unwrap_or_else(|_| default_model_fallback.to_string());
        let model = profile
            .model
            .clone()
            .unwrap_or_else(|| default_model.clone());
        let base_url = normalize_base_url(
            profile
                .base_url
                .as_deref()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or(default_base_url),
        );
        Ok(Self {
            client,
            provider_name: provider_name.to_string(),
            model,
            default_model,
            api_key,
            base_url,
            supports_responses,
            supports_transcriptions,
            supports_prompt_cache,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub async fn complete(
        &self,
        request: &ProviderCompletionRequest,
    ) -> Result<ProviderInvocationResponse> {
        self.complete_once(request).await
    }

    async fn complete_once(
        &self,
        request: &ProviderCompletionRequest,
    ) -> Result<ProviderInvocationResponse> {
        let api_key = request
            .api_key
            .clone()
            .unwrap_or_else(|| self.api_key.clone());
        let mut model = request.model.clone().unwrap_or_else(|| self.model.clone());
        let base_url = self.resolve_base_url(request.base_url.as_deref());
        let local_llamacpp_request = is_local_llamacpp_endpoint(&base_url);
        let headers = auth_headers(&api_key);
        let effective_effort = request.reasoning_effort.clone().filter(|effort| {
            openai_model_supports_reasoning_effort(&model) && !effort.trim().is_empty()
        });
        // Local llama.cpp/OpenAI-compatible servers implement chat completions
        // consistently, but may expose only a partial Responses API. Keep
        // reviewer/automation requests on the chat path so the local JSON
        // response contract and disabled-thinking controls are enforced.
        let use_responses = self.supports_responses
            && !local_llamacpp_request
            && (env_bool("OPENAI_USE_RESPONSES", false) || effective_effort.is_some());
        // Gail does not translate native tools, `json_schema` or tool history
        // into Responses items. Requests that take the Responses path (some
        // models are served only there) keep the text emulation they had
        // before native passthrough existed.
        let responses_request;
        let request = if use_responses
            && (request.extensions.tools().is_some()
                || request.extensions.response_format.is_some()
                || request.messages.iter().any(ChatMessage::is_tool_exchange))
        {
            let mut emulated = request.clone();
            agentic::apply_provider_capabilities(
                &agentic::ProviderCapabilities::default(),
                &mut emulated,
            );
            responses_request = emulated;
            &responses_request
        } else {
            request
        };
        // Native tools, `json_schema` and tool history use the chat
        // completions shape.
        let needs_chat_shape = request.extensions.tools().is_some()
            || request.extensions.response_format.is_some()
            || request.messages.iter().any(ChatMessage::is_tool_exchange);
        let temperature = request.temperature.unwrap_or(0.2);
        let base_timeout = request.timeout_seconds.unwrap_or(env_int(
            "OPENAI_TIMEOUT_SECONDS",
            env_int("LLM_TIMEOUT_SECONDS", 180),
        ));
        let timeout = Duration::from_secs(base_timeout.max(1));
        let max_retries = env_int("OPENAI_MAX_RETRIES", env_int("LLM_MAX_RETRIES", 2)) as usize;

        if use_responses {
            let total_chars = total_input_chars(&request.messages, request.system.as_deref());
            let mut max_tokens = request.max_tokens;
            let mut effort = effective_effort.clone();
            let mut prompt_cache_enabled = true;
            let mut replay_response_id: Option<String> = None;
            let mut replay_prompt: Option<String> = None;
            for attempt in 0..3 {
                let url = endpoint(&base_url, "responses");
                let payload = build_responses_payload(
                    &model,
                    request,
                    max_tokens,
                    temperature,
                    effort.clone(),
                    prompt_cache_enabled && self.supports_prompt_cache,
                    replay_response_id.clone(),
                    replay_prompt.clone(),
                );
                let started = Instant::now();
                let response = post_json_with_retries(
                    self.provider_name.as_str(),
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
                let data: Value =
                    serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
                if !status.is_success() {
                    let message = error_message(&data);
                    if effort.is_some() && unsupported_reasoning(status, &message) {
                        effort = None;
                        continue;
                    }
                    if prompt_cache_enabled && prompt_cache_rejected(status, &message) {
                        prompt_cache_enabled = false;
                        continue;
                    }
                    if attempt == 0
                        && is_model_not_found(status, &message)
                        && model != self.default_model
                    {
                        model = self.default_model.clone();
                        continue;
                    }
                    return Err(GailError::upstream(
                        self.provider_name.as_str(),
                        Some(status),
                        message,
                    ));
                }
                let mut data = data;
                if status == StatusCode::ACCEPTED {
                    let request_id = extract_async_request_id(&data).ok_or_else(|| {
                        GailError::upstream(
                            self.provider_name.as_str(),
                            Some(status),
                            "accepted response missing async request id",
                        )
                    })?;
                    data = poll_async_status(
                        self.provider_name.as_str(),
                        &self.client,
                        &headers,
                        &base_url,
                        request_id.as_str(),
                        timeout,
                    )
                    .await?;
                } else if background_enabled(
                    total_chars,
                    max_tokens,
                    effort.as_deref(),
                    base_timeout,
                ) && matches!(
                    data.get("status").and_then(Value::as_str),
                    Some("queued") | Some("in_progress")
                ) {
                    let response_id = data.get("id").and_then(Value::as_str).ok_or_else(|| {
                        GailError::upstream(
                            self.provider_name.as_str(),
                            None,
                            "background response id missing",
                        )
                    })?;
                    data = poll_background_response(
                        self.provider_name.as_str(),
                        &self.client,
                        &headers,
                        &base_url,
                        response_id,
                        timeout,
                    )
                    .await?;
                }
                if let Some(async_model) = data.get("model").and_then(Value::as_str) {
                    model = async_model.to_string();
                }
                if let Some(reason) = data
                    .get("incomplete_details")
                    .and_then(|value| value.get("reason"))
                    .and_then(Value::as_str)
                    && reason == "max_output_tokens"
                    && attempt < 2
                    && responses_max_output_replay_enabled(&base_url)
                {
                    max_tokens = Some(
                        max_tokens
                            .unwrap_or(DEFAULT_GENERATION_BUDGET_TOKENS)
                            .saturating_mul(2)
                            .max(DEFAULT_GENERATION_BUDGET_TOKENS),
                    );
                    replay_response_id = data
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    replay_prompt = Some(
                            env::var("OPENAI_RESPONSES_REPLAY_PROMPT").unwrap_or_else(|_| {
                                "Replay your previous answer in full, preserving the exact format. Do not omit steps or add commentary.".to_string()
                            }),
                        );
                    continue;
                }
                let text = extract_openai_response_text(&data);
                let usage = extract_openai_usage(&data);
                if text.trim().is_empty() {
                    return Err(GailError::upstream(
                        self.provider_name.as_str(),
                        None,
                        "empty OpenAI response text",
                    ));
                }
                return Ok(response_with_usage(
                    text,
                    data,
                    latency_ms,
                    self.provider_name.as_str(),
                    &model,
                    usage,
                ));
            }
            return Err(GailError::upstream(
                self.provider_name.as_str(),
                None,
                "OpenAI responses retries exhausted",
            ));
        }

        let url = endpoint(&base_url, "chat/completions");
        let local_trading_request = is_local_trading_request(request, &base_url);
        // A provider that rejects native tools or `json_schema` gets the
        // request once more in the text-emulated form.
        let mut active = std::borrow::Cow::Borrowed(request);
        let mut emulated = false;
        let mut model_fallback_attempted = false;
        for attempt in 0..3 {
            let request = active.as_ref();
            let extensions = &request.extensions;
            let native_tools = !local_trading_request && extensions.tools().is_some();
            let native_json_schema = !local_trading_request && extensions.response_format.is_some();
            // Thinking stays off on local endpoints unless the caller asked
            // for it explicitly (and never for trading).
            let thinking = !local_trading_request && extensions.enable_thinking == Some(true);
            let local_json_request = local_llamacpp_request
                && !native_tools
                && !native_json_schema
                && looks_like_json_request(&request.messages, request.system.as_deref());
            let mut messages = Vec::new();
            if let Some(system) = request.system.as_ref() {
                let content = if local_llamacpp_request && !thinking {
                    format!("{system}\n/no_think")
                } else {
                    system.clone()
                };
                messages.push(json!({"role": "system", "content": content}));
            }
            for message in &request.messages {
                messages.push(openai_chat_message(message));
            }
            let mut payload = json!({
                "model": model,
                "messages": messages,
                "temperature": temperature,
            });
            // Reasoning models reached on the chat path (because the request
            // needs its shape) take the effort here; they reject temperature.
            if needs_chat_shape
                && let Some(effort) = effective_effort.as_deref()
                && !local_llamacpp_request
            {
                payload["reasoning_effort"] = json!(effort);
                if let Some(object) = payload.as_object_mut() {
                    object.remove("temperature");
                }
            }
            if let Some(max_tokens) = request.max_tokens {
                payload["max_tokens"] = json!(max_tokens);
            }
            if native_tools {
                payload["tools"] = json!(extensions.tools());
                if let Some(tool_choice) = extensions.tool_choice.as_ref() {
                    payload["tool_choice"] = tool_choice.clone();
                }
                if let Some(parallel) = extensions.parallel_tool_calls {
                    payload["parallel_tool_calls"] = json!(parallel);
                }
            }
            if local_trading_request {
                // llama.cpp accepts this OpenAI-compatible extension and
                // avoids spending the output budget on a reasoning channel.
                payload["chat_template_kwargs"] = json!({"enable_thinking": false});
                payload["response_format"] = json!({"type": "json_object"});
            } else {
                if local_llamacpp_request {
                    // Qwen models served by llama.cpp otherwise spend a small
                    // max_tokens budget entirely in reasoning_content, leaving
                    // message.content empty. Treat every native endpoint as a
                    // non-thinking transport unless the caller explicitly
                    // asked for reasoning, so normal Gail requests remain
                    // usable and do not trigger unnecessary fallback waves.
                    payload["chat_template_kwargs"] = agentic::llamacpp_chat_template_kwargs(
                        extensions.chat_template_kwargs.as_ref(),
                        thinking,
                    );
                }
                if let Some(format) = extensions
                    .response_format
                    .as_ref()
                    .filter(|_| native_json_schema)
                {
                    // Forward the schema as-is: llama.cpp turns it into a
                    // grammar, OpenAI into structured outputs.
                    payload["response_format"] = format.clone();
                } else if local_json_request {
                    payload["response_format"] = json!({"type": "json_object"});
                }
            }
            if self.supports_prompt_cache
                && let Some(cache_key) = extensions
                    .prompt_cache_key
                    .clone()
                    .or_else(|| prompt_cache_key(request.system.as_deref(), Some(&model), "chat"))
            {
                payload["prompt_cache_key"] = json!(cache_key);
            }
            let started = Instant::now();
            let response = post_json_with_retries(
                self.provider_name.as_str(),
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
            let mut data: Value =
                serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
            if status == StatusCode::ACCEPTED {
                let request_id = extract_async_request_id(&data).ok_or_else(|| {
                    GailError::upstream(
                        self.provider_name.as_str(),
                        Some(status),
                        "accepted response missing async request id",
                    )
                })?;
                data = poll_async_status(
                    self.provider_name.as_str(),
                    &self.client,
                    &headers,
                    &base_url,
                    request_id.as_str(),
                    timeout,
                )
                .await?;
                if let Some(async_model) = data.get("model").and_then(Value::as_str) {
                    model = async_model.to_string();
                }
            } else if !status.is_success() {
                let message = error_message(&data);
                if status == StatusCode::NOT_FOUND
                    && attempt == 0
                    && completion_endpoint_fallback_enabled(&base_url)
                {
                    // Some llama.cpp builds expose the OpenAI model list and
                    // legacy text-completion endpoint but omit chat routes.
                    // Keep those native runners usable by translating the
                    // structured conversation into a bounded prompt.
                    let mut legacy = request.clone();
                    agentic::apply_provider_capabilities(
                        &agentic::ProviderCapabilities::default(),
                        &mut legacy,
                    );
                    return self
                        .complete_legacy_text(
                            &base_url,
                            &headers,
                            &legacy,
                            &model,
                            temperature as f64,
                            request.max_tokens,
                            timeout,
                            max_retries,
                        )
                        .await;
                }
                if !emulated
                    && (native_tools
                        || native_json_schema
                        || request.messages.iter().any(ChatMessage::is_tool_exchange))
                    && agentic::native_feature_rejected(status, &message)
                {
                    tracing::warn!(
                        provider = %self.provider_name,
                        model = %model,
                        status = status.as_u16(),
                        error = %message,
                        "provider rejected native tools/json_schema; retrying with text emulation"
                    );
                    let mut fallback = request.clone();
                    agentic::apply_provider_capabilities(
                        &agentic::ProviderCapabilities::default(),
                        &mut fallback,
                    );
                    active = std::borrow::Cow::Owned(fallback);
                    emulated = true;
                    continue;
                }
                if !model_fallback_attempted
                    && is_model_not_found(status, &message)
                    && model != self.default_model
                {
                    model_fallback_attempted = true;
                    model = self.default_model.clone();
                    continue;
                }
                return Err(GailError::upstream(
                    self.provider_name.as_str(),
                    Some(status),
                    message,
                ));
            }
            let usage = extract_openai_usage(&data);
            let reply = parse_chat_completion_reply(&data, thinking);
            let mut response = response_with_usage(
                reply.text,
                data,
                latency_ms,
                self.provider_name.as_str(),
                &model,
                usage,
            );
            response.tool_calls = reply.tool_calls;
            response.reasoning_content = reply.reasoning_content;
            response.finish_reason = reply.finish_reason;
            return Ok(response);
        }
        Err(GailError::upstream(
            self.provider_name.as_str(),
            None,
            "OpenAI chat retries exhausted",
        ))
    }

    async fn complete_legacy_text(
        &self,
        base_url: &str,
        headers: &HeaderMap,
        request: &ProviderCompletionRequest,
        model: &str,
        temperature: f64,
        max_tokens: Option<u32>,
        timeout: Duration,
        max_retries: usize,
    ) -> Result<ProviderInvocationResponse> {
        let url = endpoint(base_url, "completions");
        let mut prompt = String::new();
        let local_llamacpp_request = is_local_llamacpp_endpoint(base_url);
        if let Some(system) = request.system.as_deref() {
            prompt.push_str("System:\n");
            prompt.push_str(system);
            if local_llamacpp_request {
                prompt.push_str("\n/no_think");
            }
            prompt.push_str("\n\n");
        }
        for message in &request.messages {
            prompt.push_str(message.role.as_str());
            prompt.push_str(":\n");
            prompt.push_str(message.flattened_text().as_str());
            prompt.push_str("\n\n");
        }
        let mut payload = json!({
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
        });
        if let Some(max_tokens) = max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }
        let started = Instant::now();
        let response = post_json_with_retries(
            self.provider_name.as_str(),
            &self.client,
            &url,
            headers,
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
                self.provider_name.as_str(),
                Some(status),
                error_message(&data),
            ));
        }
        let text = data
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if text.trim().is_empty() {
            return Err(GailError::upstream(
                self.provider_name.as_str(),
                None,
                "empty legacy completion response text",
            ));
        }
        Ok(response_with_usage(
            text,
            data.clone(),
            latency_ms,
            self.provider_name.as_str(),
            model,
            extract_openai_usage(&data),
        ))
    }

    pub async fn transcribe(
        &self,
        input: &TranscriptionInput,
    ) -> Result<ProviderInvocationResponse> {
        if !self.supports_transcriptions {
            return Err(GailError::bad_request(format!(
                "{} does not support audio transcription via Gail",
                self.provider_name
            )));
        }
        let form = reqwest::multipart::Form::new()
            .text("model", "whisper-1")
            .part(
                "file",
                reqwest::multipart::Part::bytes(input.bytes.clone())
                    .file_name(input.filename.clone())
                    .mime_str(
                        input
                            .mime_type
                            .as_deref()
                            .unwrap_or("application/octet-stream"),
                    )
                    .map_err(|error| GailError::Multipart(error.to_string()))?,
            );
        let started = Instant::now();
        let url = endpoint(&self.base_url, "audio/transcriptions");
        let mut upload = self.client.post(&url);
        if !self.api_key.trim().is_empty() {
            upload = upload.header("Authorization", format!("Bearer {}", self.api_key));
        }
        let response = match upload
            .multipart(form)
            .timeout(Duration::from_secs(
                input.timeout_seconds.unwrap_or(60).max(1),
            ))
            .send()
            .await
        {
            Ok(response) => response,
            Err(error) => {
                adaptive_schema::observe_failure(
                    self.provider_name.as_str(),
                    "POST",
                    &url,
                    "audio transcription",
                    None,
                    &error.to_string(),
                )
                .await;
                return Err(error.into());
            }
        };
        let latency_ms = started.elapsed().as_millis() as u64;
        let status = response.status();
        let body = response.text().await?;
        let data: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
        if !status.is_success() {
            adaptive_schema::observe_failure(
                self.provider_name.as_str(),
                "POST",
                &url,
                "audio transcription",
                Some(status.as_u16()),
                &error_message(&data),
            )
            .await;
            return Err(GailError::upstream(
                self.provider_name.as_str(),
                Some(status),
                error_message(&data),
            ));
        }
        adaptive_schema::observe_success(
            self.provider_name.as_str(),
            "POST",
            &url,
            "audio transcription",
            &data,
        )
        .await;
        let text = data
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok(response_with_usage(
            text,
            data,
            latency_ms,
            self.provider_name.as_str(),
            "whisper-1",
            None,
        ))
    }

    pub async fn health(&self, timeout_seconds: Option<u64>) -> Result<ProviderHealth> {
        let headers = auth_headers(&self.api_key);
        let timeout = Duration::from_secs(timeout_seconds.unwrap_or(60).max(1));
        let started = Instant::now();
        let models_url = endpoint(&self.base_url, "models");
        let local_llamacpp_endpoint = is_local_llamacpp_endpoint(&self.base_url);
        // Wiremock and other test proxies use loopback URLs, but NVIDIA's
        // adapter is still a cloud provider in that case. Only OpenAI-style
        // local profiles need the completion probe for application readiness.
        let requires_completion_probe = local_llamacpp_endpoint && self.provider_name != "nvidia";
        let response = get_with_retries(
            self.provider_name.as_str(),
            &self.client,
            &models_url,
            &headers,
            timeout,
            env_int("OPENAI_MAX_RETRIES", 1) as usize,
        )
        .await?;
        let latency_ms = started.elapsed().as_millis() as u64;
        // A llama.cpp /v1/models response only proves that the HTTP process is
        // alive.  It does not prove that the configured model can complete a
        // request (and Qwen can return HTTP 200 with only reasoning_content
        // when the output budget is exhausted).  Keep cloud OpenAI health
        // cheap, but make native local endpoints application-ready.
        if response.status().is_success() && !requires_completion_probe {
            return Ok(ProviderHealth {
                ok: true,
                status_code: Some(response.status().as_u16()),
                latency_ms: Some(latency_ms),
                message: Some("ok".to_string()),
                mode: Some("http".to_string()),
            });
        }
        // Cloud-compatible providers such as NVIDIA expose the same models
        // endpoint as OpenAI; probing chat during health checks adds latency
        // and can consume provider quota. Native llama.cpp is different: its
        // model list only proves that the process is alive, so it still gets
        // the application-readiness completion probe below.
        if requires_completion_probe {
            let chat_url = endpoint(&self.base_url, "chat/completions");
            let mut payload = json!({
                "model": self.model,
                // Qwen can spend a short budget emitting reasoning_content
                // even when the request is otherwise successful.  A health
                // probe must exercise the same usable-content contract as a
                // real request.  Use a separate system instruction and a
                // concrete marker: this is more reliable across llama.cpp
                // chat-template versions than putting /no_think next to the
                // user text, which can produce reasoning-only output.
                "messages": [
                    {"role": "system", "content": "You are a readiness probe. Return the exact token READY and nothing else."},
                    {"role": "user", "content": "READY"}
                ],
                // Leave enough room for a compatible model to finish its
                // internal reasoning before returning the marker.
                "max_tokens": 256,
                "temperature": 0.0,
                // Keep readiness probes bounded to a single JSON response.
                // llama.cpp may otherwise use its default streaming path,
                // which can leave a healthy endpoint waiting past Gail's
                // short health timeout on a cold or busy GPU.
                "stream": false,
            });
            if requires_completion_probe {
                payload["chat_template_kwargs"] = json!({"enable_thinking": false});
            }
            let started = Instant::now();
            let response = post_json_with_retries(
                self.provider_name.as_str(),
                &self.client,
                &chat_url,
                &headers,
                &payload,
                timeout,
                env_int("OPENAI_MAX_RETRIES", 1) as usize,
            )
            .await?;
            let latency_ms = started.elapsed().as_millis() as u64;
            let status = response.status();
            let body = response.text().await?;
            let mut data: Value =
                serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
            if status == StatusCode::ACCEPTED
                && let Some(request_id) = extract_async_request_id(&data)
            {
                data = poll_async_status(
                    self.provider_name.as_str(),
                    &self.client,
                    &headers,
                    &self.base_url,
                    request_id.as_str(),
                    timeout,
                )
                .await?;
                let final_status = data
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| "ok".to_string());
                return Ok(ProviderHealth {
                    ok: true,
                    status_code: Some(StatusCode::OK.as_u16()),
                    latency_ms: Some(latency_ms),
                    message: Some(final_status),
                    mode: Some("http".to_string()),
                });
            }
            let response_text = extract_openai_response_text(&data);
            // A local llama.cpp `/v1/models` response only proves that the
            // process is listening.  The completion probe is the
            // application-readiness gate, so accept it only when the model
            // returned the marker requested above.  In particular, a short
            // reasoning-only, refusal, or placeholder response must not make
            // an endpoint eligible for routing after a reboot.
            let response_ok = status.is_success()
                && if local_llamacpp_endpoint {
                    response_text.trim().eq_ignore_ascii_case("READY")
                } else {
                    true
                };
            return Ok(ProviderHealth {
                ok: response_ok,
                status_code: Some(status.as_u16()),
                latency_ms: Some(latency_ms),
                message: Some(if response_ok {
                    "ok".to_string()
                } else if status.is_success() && local_llamacpp_endpoint {
                    "local llama.cpp readiness probe did not return READY".to_string()
                } else {
                    error_message(&data)
                }),
                mode: Some("http".to_string()),
            });
        }
        Ok(ProviderHealth {
            ok: response.status().is_success(),
            status_code: Some(response.status().as_u16()),
            latency_ms: Some(latency_ms),
            message: Some(if response.status().is_success() {
                "ok".to_string()
            } else {
                response.status().to_string()
            }),
            mode: Some("http".to_string()),
        })
    }

    fn resolve_base_url(&self, request_base_url: Option<&str>) -> String {
        normalize_base_url(request_base_url.unwrap_or(self.base_url.as_str()))
    }
}

/// Choose the bearer credential for an adapter built from `profile`.
///
/// A profile key always wins. Otherwise the provider's environment key
/// (`OPENAI_API_KEY`, `NVIDIA_API_KEY`) is the fallback, but only for an
/// endpoint the operator configured. When `profile.caller_endpoint` is set,
/// the endpoint came from an API caller (GAIL-G01). The adapter then has no
/// server credential, and requests carry only what the caller supplied, or
/// no `Authorization` header at all.
fn resolve_api_key(
    profile: &ProviderProfile,
    api_key_env: &str,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<String> {
    if let Some(api_key) = profile.api_key.clone() {
        return Ok(api_key);
    }
    if profile.caller_endpoint {
        return Ok(String::new());
    }
    env_lookup(api_key_env)
        .ok_or_else(|| GailError::bad_request(format!("{api_key_env} not configured")))
}

fn openai_model_supports_reasoning_effort(model: &str) -> bool {
    let normalized = model
        .trim()
        .trim_start_matches("openai/")
        .trim_start_matches("openai:")
        .to_ascii_lowercase();
    normalized.starts_with("o1")
        || normalized.starts_with("o3")
        || normalized.starts_with("o4")
        || normalized.starts_with("codex")
}

fn is_local_trading_request(request: &ProviderCompletionRequest, base_url: &str) -> bool {
    if !request
        .request_category
        .as_deref()
        .is_some_and(|category| category.eq_ignore_ascii_case("trading_advisory"))
    {
        return false;
    }
    let Ok(url) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    if matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "llama.cpp"
    ) || host.ends_with(".local")
        || host.ends_with(".svc")
    {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|address| match address {
        IpAddr::V4(address) => {
            address.is_private() || address.is_loopback() || address.is_link_local()
        }
        IpAddr::V6(address) => address.is_loopback() || address.is_unique_local(),
    })
}

fn is_local_llamacpp_endpoint(base_url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    if matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "llama.cpp"
    ) || host.ends_with(".local")
        || host.ends_with(".svc")
        || host.ends_with(".svc.cluster.local")
    {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|address| match address {
        IpAddr::V4(address) => {
            address.is_private() || address.is_loopback() || address.is_link_local()
        }
        IpAddr::V6(address) => address.is_loopback() || address.is_unique_local(),
    })
}

fn background_enabled(
    total_chars: usize,
    max_tokens: Option<u32>,
    effort: Option<&str>,
    timeout_seconds: u64,
) -> bool {
    if env_bool("OPENAI_RESPONSES_BACKGROUND", false) || env_bool("OPENAI_BACKGROUND", false) {
        return true;
    }
    if !env_bool("OPENAI_BACKGROUND_AUTO", true) {
        return false;
    }
    let min_chars = env_int("OPENAI_BACKGROUND_AUTO_MIN_INPUT_CHARS", 20_000) as usize;
    let min_output = env_int("OPENAI_BACKGROUND_AUTO_MIN_OUTPUT_TOKENS", 1_200) as u32;
    let min_timeout = env_int("OPENAI_BACKGROUND_AUTO_MIN_TIMEOUT_SECONDS", 120);
    total_chars >= min_chars
        || max_tokens.unwrap_or_default() >= min_output
        || (timeout_seconds <= min_timeout
            && matches!(effort, Some("medium") | Some("high") | Some("xhigh")))
}

fn build_responses_payload(
    model: &str,
    request: &ProviderCompletionRequest,
    max_tokens: Option<u32>,
    temperature: f32,
    effort: Option<String>,
    prompt_cache_enabled: bool,
    previous_response_id: Option<String>,
    replay_prompt: Option<String>,
) -> Value {
    let input = if let (Some(_previous_response_id), Some(replay_prompt)) =
        (previous_response_id.clone(), replay_prompt)
    {
        let mut replay_items = Vec::new();
        if let Some(system) = request.system.as_ref() {
            replay_items.push(json!({"role": "system", "content": system}));
        }
        replay_items.push(json!({"role": "user", "content": replay_prompt}));
        json!(replay_items)
    } else {
        json!(responses_input(request))
    };
    let mut payload = json!({
        "model": model,
        "input": input,
    });
    if let Some(previous_response_id) = previous_response_id {
        payload["previous_response_id"] = json!(previous_response_id);
        payload["store"] = json!(true);
    }
    if let Some(effort) = effort.as_ref() {
        payload["reasoning"] = json!({"effort": effort});
    } else {
        payload["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = max_tokens {
        payload["max_output_tokens"] = json!(max_tokens);
    }
    if prompt_cache_enabled
        && let Some(cache_key) =
            prompt_cache_key(request.system.as_deref(), Some(model), "responses")
    {
        payload["prompt_cache_key"] = json!(cache_key);
    }
    if background_enabled(
        total_input_chars(&request.messages, request.system.as_deref()),
        max_tokens,
        effort.as_deref(),
        request.timeout_seconds.unwrap_or(180),
    ) {
        payload["background"] = json!(true);
        payload["store"] = json!(true);
    }
    payload
}

fn responses_input(request: &ProviderCompletionRequest) -> Vec<Value> {
    let mut input = Vec::new();
    if let Some(system) = request.system.as_ref() {
        input.push(json!({"role": "system", "content": system}));
    }
    for message in &request.messages {
        input.push(json!({
            "role": message.role,
            "content": message.flattened_text(),
        }));
    }
    input
}

fn message_content_to_openai_chat(content: &MessageContent) -> Value {
    match content {
        MessageContent::Text(text) => json!(text),
        MessageContent::Parts(parts) => {
            let content = parts
                .iter()
                .map(|part| match part {
                    crate::models::ContentPart::Text { text } => {
                        json!({"type": "text", "text": text})
                    }
                    crate::models::ContentPart::ImageUrl { image_url } => json!({
                        "type": "image_url",
                        "image_url": {"url": image_url.url},
                    }),
                })
                .collect::<Vec<_>>();
            json!(content)
        }
    }
}

/// One chat-completions message. Messages without tool fields serialize
/// exactly as before (`role` and `content`); tool calls, tool call ids and
/// names are forwarded verbatim, with `content: null` on a tool-call-only
/// assistant turn.
fn openai_chat_message(message: &ChatMessage) -> Value {
    let mut item = json!({
        "role": message.role,
        "content": message_content_to_openai_chat(&message.content),
    });
    if let Some(calls) = message.tool_calls() {
        item["tool_calls"] = json!(calls);
        if message.flattened_text().trim().is_empty() {
            item["content"] = Value::Null;
        }
    }
    if let Some(tool_call_id) = message.tool_call_id.as_ref() {
        item["tool_call_id"] = json!(tool_call_id);
    }
    if let Some(name) = message.name.as_ref() {
        item["name"] = json!(name);
    }
    item
}

/// The parts of a chat-completions reply Gail returns.
#[derive(Debug, Default, PartialEq)]
struct ChatCompletionReply {
    text: String,
    tool_calls: Option<Vec<Value>>,
    reasoning_content: Option<String>,
    finish_reason: Option<String>,
}

fn parse_chat_completion_reply(data: &Value, thinking_requested: bool) -> ChatCompletionReply {
    let choice = data
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first());
    let message = choice.and_then(|choice| choice.get("message"));
    let content = message
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    // Without a thinking request the content is returned as sent; outside
    // trading, orchestration moves a leading think block afterwards.
    let (text, inline_reasoning) = if thinking_requested {
        agentic::split_reasoning(content, true)
    } else {
        (content.to_string(), None)
    };
    let reasoning_content = message
        .and_then(|message| message.get("reasoning_content"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|reasoning| !reasoning.is_empty())
        .map(ToOwned::to_owned)
        .or(inline_reasoning);
    let tool_calls = message
        .and_then(|message| message.get("tool_calls"))
        .and_then(Value::as_array)
        .filter(|calls| !calls.is_empty())
        .cloned();
    let finish_reason = choice
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    ChatCompletionReply {
        text,
        tool_calls,
        reasoning_content,
        finish_reason,
    }
}

fn unsupported_reasoning(status: StatusCode, message: &str) -> bool {
    matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY
    ) && message.to_ascii_lowercase().contains("reasoning.effort")
}

fn prompt_cache_rejected(status: StatusCode, message: &str) -> bool {
    matches!(
        status,
        StatusCode::BAD_REQUEST
            | StatusCode::FORBIDDEN
            | StatusCode::NOT_FOUND
            | StatusCode::UNPROCESSABLE_ENTITY
    ) && {
        let lowered = message.to_ascii_lowercase();
        lowered.contains("prompt_cache")
            || lowered.contains("prompt cache")
            || lowered.contains("cache_key")
    }
}

async fn poll_background_response(
    provider: &str,
    client: &Client,
    headers: &HeaderMap,
    base_url: &str,
    response_id: &str,
    timeout: Duration,
) -> Result<Value> {
    let poll_interval = Duration::from_secs_f64(
        env::var("OPENAI_BACKGROUND_POLL_INTERVAL_SECONDS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(20.0),
    );
    let started = Instant::now();
    loop {
        if started.elapsed() > timeout.saturating_mul(2) {
            return Err(GailError::upstream(
                provider,
                Some(StatusCode::GATEWAY_TIMEOUT),
                "background response polling timed out",
            ));
        }
        let response = get_with_retries(
            provider,
            client,
            &endpoint(base_url, format!("responses/{response_id}")),
            headers,
            timeout,
            env_int("OPENAI_MAX_RETRIES", 2) as usize,
        )
        .await?;
        let status = response.status();
        let body = response.text().await?;
        let data: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
        if !status.is_success() {
            return Err(GailError::upstream(
                provider,
                Some(status),
                error_message(&data),
            ));
        }
        match data.get("status").and_then(Value::as_str) {
            Some("queued") | Some("in_progress") => sleep(poll_interval).await,
            _ => return Ok(data),
        }
    }
}

async fn poll_async_status(
    provider: &str,
    client: &Client,
    headers: &HeaderMap,
    base_url: &str,
    request_id: &str,
    timeout: Duration,
) -> Result<Value> {
    let poll_interval = Duration::from_secs_f64(
        env::var("OPENAI_BACKGROUND_POLL_INTERVAL_SECONDS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(10.0),
    );
    let started = Instant::now();
    loop {
        if started.elapsed() > timeout.saturating_mul(2) {
            return Err(GailError::upstream(
                provider,
                Some(StatusCode::GATEWAY_TIMEOUT),
                "async status polling timed out",
            ));
        }
        let response = get_with_retries(
            provider,
            client,
            &endpoint(base_url, format!("status/{request_id}")),
            headers,
            timeout,
            env_int("OPENAI_MAX_RETRIES", 2) as usize,
        )
        .await?;
        let status = response.status();
        let body = response.text().await?;
        let data: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({"message": body}));
        if status == StatusCode::ACCEPTED {
            sleep(poll_interval).await;
            continue;
        }
        if !status.is_success() {
            return Err(GailError::upstream(
                provider,
                Some(status),
                error_message(&data),
            ));
        }
        return Ok(data);
    }
}

fn extract_async_request_id(data: &Value) -> Option<String> {
    for key in ["requestId", "request_id", "id"] {
        if let Some(value) = data.get(key).and_then(Value::as_str) {
            let cleaned = value.trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    None
}

fn normalize_base_url(raw: &str) -> String {
    raw.trim().trim_end_matches('/').to_string()
}

/// Local OpenAI-compatible servers must never silently double a caller's
/// output budget.  The replay behavior is useful for OpenAI background
/// responses, but on llama.cpp it turns a bounded request into an unbounded
/// generation and can leave a single GPU slot occupied for many minutes.
fn responses_max_output_replay_enabled(base_url: &str) -> bool {
    if !env_bool("OPENAI_RESPONSES_REPLAY_ON_MAX_OUTPUT", true) {
        return false;
    }
    let lowered = normalize_base_url(base_url).to_ascii_lowercase();
    !(lowered.starts_with("http://127.0.0.1")
        || lowered.starts_with("http://localhost")
        || lowered.starts_with("http://192.168.")
        || lowered.starts_with("http://10.")
        || lowered.starts_with("http://172.16.")
        || lowered.starts_with("http://172.17.")
        || lowered.starts_with("http://172.18.")
        || lowered.starts_with("http://172."))
}

fn endpoint(base_url: &str, path: impl AsRef<str>) -> String {
    format!(
        "{}/{}",
        normalize_base_url(base_url),
        path.as_ref().trim_start_matches('/'),
    )
}

fn completion_endpoint_fallback_enabled(base_url: &str) -> bool {
    if !env_bool("GAIL_OPENAI_LEGACY_COMPLETIONS_FALLBACK", true) {
        return false;
    }
    let lowered = base_url.to_ascii_lowercase();
    lowered.contains("localhost")
        || lowered.contains("127.0.0.1")
        || lowered.contains("192.168.")
        || lowered.contains(".svc.cluster.local")
}

fn extract_openai_response_text(data: &Value) -> String {
    if let Some(output_text) = data.get("output_text").and_then(Value::as_str)
        && !output_text.trim().is_empty()
    {
        return output_text.to_string();
    }
    let mut chunks = Vec::new();
    fn extract(value: &Value, chunks: &mut Vec<String>) {
        match value {
            Value::String(text) if !text.trim().is_empty() => chunks.push(text.clone()),
            Value::Array(items) => items.iter().for_each(|item| extract(item, chunks)),
            Value::Object(map) => {
                for key in ["text", "output_text", "summary", "refusal"] {
                    if let Some(Value::String(text)) = map.get(key)
                        && !text.trim().is_empty()
                    {
                        chunks.push(text.clone());
                        return;
                    }
                }
                if let Some(content) = map.get("content") {
                    extract(content, chunks);
                }
                if let Some(message) = map.get("message") {
                    extract(message, chunks);
                }
            }
            _ => {}
        }
    }
    // Chat Completions responses put usable assistant text under
    // choices[].message.content (or choices[].text for legacy completions).
    // Read that shape before falling back to the Responses API output shape;
    // native llama.cpp readiness uses the same Chat Completions transport.
    if let Some(choices) = data.get("choices") {
        extract(choices, &mut chunks);
    }
    if !chunks.is_empty() {
        return chunks.join("\n");
    }
    if let Some(output) = data.get("output") {
        extract(output, &mut chunks);
    }
    chunks.join("\n")
}

fn extract_openai_usage(data: &Value) -> Option<TokenUsage> {
    let usage = data.get("usage")?;
    let prompt = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(Value::as_u64)
        .map(|value| value as u32);
    let completion = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(Value::as_u64)
        .map(|value| value as u32);
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .map(|value| value as u32)
        .or_else(|| Some(prompt.unwrap_or(0).saturating_add(completion.unwrap_or(0))));
    let cached = usage
        .get("input_tokens_details")
        .and_then(|details| details.get("cached_tokens"))
        .and_then(Value::as_u64)
        .map(|value| value as u32);
    Some(TokenUsage {
        prompt,
        completion,
        total,
        cached,
        cost: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_chat_completion_message_content() {
        let response = json!({
            "choices": [{
                "message": {"role": "assistant", "content": "OK"}
            }]
        });

        assert_eq!(extract_openai_response_text(&response), "OK");
    }

    #[test]
    fn extracts_legacy_chat_completion_text() {
        let response = json!({"choices": [{"text": "OK"}]});

        assert_eq!(extract_openai_response_text(&response), "OK");
    }

    #[test]
    fn environment_key_never_backs_a_caller_endpoint() {
        let env = |name: &str| (name == "OPENAI_API_KEY").then(|| "server-env-key".to_string());
        let configured = ProviderProfile {
            provider_type: "openai".to_string(),
            ..ProviderProfile::default()
        };
        assert_eq!(
            resolve_api_key(&configured, "OPENAI_API_KEY", env).unwrap(),
            "server-env-key"
        );
        let caller = ProviderProfile {
            caller_endpoint: true,
            ..configured.clone()
        };
        assert_eq!(resolve_api_key(&caller, "OPENAI_API_KEY", env).unwrap(), "");
        let caller_with_key = ProviderProfile {
            api_key: Some("caller-key".to_string()),
            ..caller
        };
        assert_eq!(
            resolve_api_key(&caller_with_key, "OPENAI_API_KEY", env).unwrap(),
            "caller-key"
        );
        assert!(resolve_api_key(&configured, "NVIDIA_API_KEY", env).is_err());
        assert!(auth_headers("").get(http::header::AUTHORIZATION).is_none());
        assert!(
            auth_headers("  ")
                .get(http::header::AUTHORIZATION)
                .is_none()
        );
    }
}
