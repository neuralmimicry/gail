//! Agentic chat-completion support.
//!
//! Gail's OpenAI-compatible `/v1/chat/completions` is used for multi-turn
//! agent loops (observe, call a tool, read the result, act again). This
//! module holds the provider-independent parts of that contract:
//!
//! - per-provider capabilities (native tools, `json_schema`, thinking), with
//!   defaults by adapter and `gail.yaml` overrides;
//! - adapting one request to one provider: native passthrough where the
//!   provider supports a feature, the existing text emulation where it does
//!   not;
//! - splitting reasoning out of reply text, scoring native tool calls, and
//!   rendering tool calls as text for ledgers and emulated providers;
//! - session affinity, so consecutive turns of one conversation prefer the
//!   endpoint that already holds its prompt cache.
//!
//! Requests without tools, `json_schema`, an explicit thinking request or a
//! session key pass through every function here unchanged.

use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, Instant},
};

use http::StatusCode;
use once_cell::sync::Lazy;
use serde_json::{Map, Value, json};

use crate::{
    config::ProviderProfile,
    models::{ChatMessage, MessageContent, ProviderCompletionRequest},
    providers::{ProviderInvocationResponse, env_bool, normalize_provider_type},
};

/// What one provider endpoint can do natively.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProviderCapabilities {
    /// OpenAI `tools` / `tool_calls` / `role: "tool"` round trip.
    pub native_tools: bool,
    /// `response_format: {"type": "json_schema", ...}` (llama.cpp: grammar).
    pub json_schema: bool,
    /// The model can produce separate reasoning when asked.
    pub thinking: bool,
}

/// The native features one adapted request uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppliedCapabilities {
    pub native_tools: bool,
    pub native_json_schema: bool,
}

/// Capabilities of the endpoint `profile` describes.
///
/// Defaults: the OpenAI-compatible adapters (`openai`, which also serves
/// local llama.cpp, and `nvidia`) have native tools; `openai` also has
/// `json_schema`. The `anthropic` adapter translates tools, `json_schema`
/// and thinking to the Messages API, so it has all three. `gemini` and
/// `ollama` (which uses `/api/generate`) have neither and keep the text
/// emulation. `supports_native_tools`, `supports_json_schema` and
/// `supports_thinking` on a provider profile override the defaults; an
/// override cannot add a feature the adapter does not implement.
/// `GAIL_NATIVE_TOOLS=0` and `GAIL_NATIVE_JSON_SCHEMA=0` turn the native
/// paths off estate-wide.
pub fn provider_capabilities(profile: &ProviderProfile) -> ProviderCapabilities {
    let provider = normalize_provider_type(profile.provider_type.as_str());
    let model = profile.model.as_deref().unwrap_or_default();
    if provider == "anthropic" {
        return ProviderCapabilities {
            native_tools: env_bool("GAIL_NATIVE_TOOLS", true)
                && profile.supports_native_tools.unwrap_or(true),
            json_schema: env_bool("GAIL_NATIVE_JSON_SCHEMA", true)
                && profile.supports_json_schema.unwrap_or(true),
            thinking: profile.supports_thinking.unwrap_or(true),
        };
    }
    let openai_compatible = matches!(provider.as_str(), "openai" | "nvidia");
    if !openai_compatible {
        return ProviderCapabilities::default();
    }
    ProviderCapabilities {
        native_tools: env_bool("GAIL_NATIVE_TOOLS", true)
            && profile.supports_native_tools.unwrap_or(true),
        json_schema: env_bool("GAIL_NATIVE_JSON_SCHEMA", true)
            && profile.supports_json_schema.unwrap_or(provider == "openai"),
        thinking: profile
            .supports_thinking
            .unwrap_or_else(|| model_supports_thinking(model)),
    }
}

/// Name-based guess whether a model can think when asked. Configure
/// `supports_thinking` on the profile when the name does not tell.
pub fn model_supports_thinking(model: &str) -> bool {
    let lowered = model.trim().to_ascii_lowercase();
    let name = lowered.rsplit('/').next().unwrap_or(lowered.as_str());
    // Coder and 2507 "instruct" releases are the non-thinking variants.
    if name.contains("coder") || name.contains("instruct-2507") {
        return false;
    }
    [
        "qwen3",
        "qwen4",
        "qwq",
        "deepseek-r1",
        "r1-distill",
        "gpt-oss",
        "magistral",
        "thinking",
        "reasoning",
        "glm-4.5",
        "glm-4.6",
        "glm-z1",
        "gpt-5",
    ]
    .iter()
    .any(|marker| name.contains(marker))
        || ["o1", "o3", "o4", "codex"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Function name of one OpenAI tool definition.
pub fn openai_tool_name(tool: &Value) -> Option<String> {
    tool.get("function")
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .or_else(|| tool.get("name").and_then(Value::as_str))
        .filter(|name| !name.trim().is_empty())
        .map(|name| name.trim().to_string())
}

/// Function names of an OpenAI `tools` array.
pub fn tool_names(tools: Option<&Value>) -> Vec<String> {
    tools
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(openai_tool_name).collect())
        .unwrap_or_default()
}

/// The system instruction that emulates tools for providers without native
/// tool calling. Gail turns a reply in this shape into a `tool_calls` reply.
pub fn tool_call_system_hint(tools: Option<&Value>) -> Option<String> {
    let names = tool_names(tools);
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "The caller supplied OpenAI tools. If a tool should be used, return only valid JSON in this exact shape: {{\"tool_name\":\"<one of: {}>\",\"arguments\":{{...}}}}. Do not return bare tool arguments or prose.",
        names.join(", ")
    ))
}

/// Whether `format` is an OpenAI `json_schema` response format.
pub fn is_json_schema_format(format: &Value) -> bool {
    format
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("json_schema"))
        || format.get("json_schema").is_some()
}

/// The system instruction that asks for a JSON instance of `schema` (the
/// `json_schema.schema` value, or the whole `json_schema` object).
pub fn json_schema_system_hint(json_schema: Option<&Value>) -> String {
    let schema = json_schema
        .and_then(|value| value.get("schema").cloned().or_else(|| Some(value.clone())))
        .unwrap_or(Value::Null);
    let schema_text = serde_json::to_string(&schema).unwrap_or_else(|_| "{}".to_string());
    format!(
        "Return only a JSON data instance that satisfies this schema: {schema_text}. The schema is not the answer; do not echo `$defs`, `properties`, `required`, `title`, `type`, or `additionalProperties` unless those are explicitly required as user data fields."
    )
}

/// Explicit thinking request on an OpenAI chat request: a caller-supplied
/// `chat_template_kwargs.enable_thinking`, else `reasoning_effort` of `low`,
/// `medium` or `high`. `None` means "not asked": keep provider defaults.
pub fn explicit_thinking_request(
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&Value>,
) -> Option<bool> {
    if let Some(flag) = chat_template_kwargs
        .and_then(|kwargs| kwargs.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        return Some(flag);
    }
    match reasoning_effort
        .map(|effort| effort.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("low" | "medium" | "high") => Some(true),
        _ => None,
    }
}

/// `chat_template_kwargs` for a local llama.cpp request: the caller's
/// arguments with `enable_thinking` set by Gail. With no caller arguments and
/// no thinking request this is `{"enable_thinking": false}`, as before.
pub fn llamacpp_chat_template_kwargs(caller_kwargs: Option<&Value>, thinking: bool) -> Value {
    let mut kwargs = caller_kwargs
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    kwargs.insert("enable_thinking".to_string(), json!(thinking));
    Value::Object(kwargs)
}

fn is_trading_request(request: &ProviderCompletionRequest) -> bool {
    request
        .request_category
        .as_deref()
        .is_some_and(|category| category.eq_ignore_ascii_case("trading_advisory"))
}

/// Adapt `request` to a provider with `capabilities`. Equivalent to
/// [`apply_workload_capabilities`] for a request that is not in the trading
/// workload.
pub fn apply_provider_capabilities(
    capabilities: &ProviderCapabilities,
    request: &mut ProviderCompletionRequest,
) -> AppliedCapabilities {
    apply_workload_capabilities(capabilities, request, false)
}

/// Adapt `request` to a provider with `capabilities`.
///
/// Native features stay in `request.extensions` for the adapter to forward;
/// unsupported ones are replaced by the text emulation (system hints and tool
/// history rendered as text). `/v1/chat/completions` already puts the tool
/// and schema hints in `system`; for a provider with native tools the tool
/// hint is removed again so it does not compete with the native contract.
///
/// Trading keeps today's path. Trading advisory requests never use native
/// tools. Any request in the trading workload (`trading_workload`, which
/// includes OctoBot's own traffic) never uses native `json_schema` or
/// thinking; whether it uses native tools is decided by the caller through
/// `capabilities.native_tools` (`native_tools_workloads`).
pub fn apply_workload_capabilities(
    capabilities: &ProviderCapabilities,
    request: &mut ProviderCompletionRequest,
    trading_workload: bool,
) -> AppliedCapabilities {
    if request.extensions.is_empty() && !request.messages.iter().any(ChatMessage::is_tool_exchange)
    {
        return AppliedCapabilities::default();
    }
    let advisory = is_trading_request(request);
    let trading = advisory || trading_workload;
    let native_tools_supported = capabilities.native_tools && !advisory;
    let tools_hint = tool_call_system_hint(request.extensions.tools.as_ref());
    let native_tools = native_tools_supported && request.extensions.tools().is_some();
    if native_tools {
        if let Some(hint) = tools_hint.as_deref() {
            request.system = remove_system_segment(request.system.take(), hint);
        }
    } else {
        if let Some(hint) = tools_hint {
            ensure_system_segment(&mut request.system, hint);
        }
        request.extensions.tools = None;
        request.extensions.tool_choice = None;
        request.extensions.parallel_tool_calls = None;
    }
    if !native_tools_supported {
        render_tool_history_as_text(&mut request.messages);
    }

    let mut native_json_schema = false;
    match request.extensions.response_format.take() {
        Some(format) if is_json_schema_format(&format) => {
            if capabilities.json_schema && !trading {
                request.extensions.response_format = Some(format);
                native_json_schema = true;
            } else {
                ensure_system_segment(
                    &mut request.system,
                    json_schema_system_hint(format.get("json_schema")),
                );
            }
        }
        // Only `json_schema` is forwarded natively; other formats keep the
        // existing prompt-based contract.
        Some(_) | None => {}
    }

    if trading {
        request.extensions.enable_thinking = None;
        request.extensions.chat_template_kwargs = None;
    }
    AppliedCapabilities {
        native_tools,
        native_json_schema,
    }
}

/// Append `segment` to `system` unless it is already there.
fn ensure_system_segment(system: &mut Option<String>, segment: String) {
    match system {
        Some(existing) if existing.contains(segment.as_str()) => {}
        Some(existing) if !existing.trim().is_empty() => {
            existing.push_str("\n\n");
            existing.push_str(segment.as_str());
        }
        _ => *system = Some(segment),
    }
}

/// Remove one `\n\n`-separated `segment` from `system`.
fn remove_system_segment(system: Option<String>, segment: &str) -> Option<String> {
    let system = system?;
    let cleaned = if system.contains(&format!("\n\n{segment}")) {
        system.replacen(&format!("\n\n{segment}"), "", 1)
    } else if system.contains(&format!("{segment}\n\n")) {
        system.replacen(&format!("{segment}\n\n"), "", 1)
    } else {
        system.replacen(segment, "", 1)
    };
    let trimmed = cleaned.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Render a tool conversation as text for a provider without native tools:
/// assistant tool calls become JSON lines in the emulated
/// `{"tool_name", "arguments"}` shape, and tool results become user turns
/// that name the call they answer.
pub fn render_tool_history_as_text(messages: &mut [ChatMessage]) {
    for message in messages.iter_mut() {
        if let Some(calls) = message.tool_calls.take().filter(|calls| !calls.is_empty()) {
            let rendered = render_tool_calls_text(&calls);
            let existing = message.flattened_text();
            message.content = MessageContent::Text(if existing.trim().is_empty() {
                rendered
            } else {
                format!("{}\n{rendered}", existing.trim_end())
            });
        }
        if message.role.eq_ignore_ascii_case("tool") {
            let label = match (message.name.as_deref(), message.tool_call_id.as_deref()) {
                (Some(name), Some(id)) => format!("Tool result for `{name}` (call {id}):"),
                (Some(name), None) => format!("Tool result for `{name}`:"),
                (None, Some(id)) => format!("Tool result (call {id}):"),
                (None, None) => "Tool result:".to_string(),
            };
            message.content =
                MessageContent::Text(format!("{label}\n{}", message.flattened_text()));
            message.role = "user".to_string();
            message.name = None;
        }
        message.tool_call_id = None;
    }
}

/// Tool calls as JSON lines in the emulated `{"tool_name", "arguments"}`
/// shape, for emulated providers, ledgers and mirrors.
pub fn render_tool_calls_text(calls: &[Value]) -> String {
    calls
        .iter()
        .map(|call| {
            let function = call.get("function");
            let name = function
                .and_then(|function| function.get("name"))
                .or_else(|| call.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            let arguments = match function
                .and_then(|function| function.get("arguments"))
                .or_else(|| call.get("arguments"))
            {
                Some(Value::String(raw)) => {
                    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!(raw))
                }
                Some(value) => value.clone(),
                None => json!({}),
            };
            json!({"tool_name": name, "arguments": arguments}).to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Reply text for ledgers and mirrors: the text, or the rendered tool calls
/// when the reply is a tool call without text.
pub fn reply_record_text(text: &str, tool_calls: Option<&[Value]>) -> String {
    match tool_calls.filter(|calls| !calls.is_empty()) {
        Some(calls) if text.trim().is_empty() => render_tool_calls_text(calls),
        Some(calls) => format!("{text}\n{}", render_tool_calls_text(calls)),
        None => text.to_string(),
    }
}

/// Quality of a native tool-call reply, on the same scale as Gail's text
/// quality score: a well-formed call scores like a valid JSON answer, a call
/// whose arguments do not parse is usable but ranks lower, and a call
/// without a function name is not usable.
pub fn tool_calls_quality(calls: &[Value]) -> f64 {
    let mut quality = 3.4;
    for call in calls {
        let function = call.get("function");
        let named = function
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .is_some_and(|name| !name.trim().is_empty());
        if !named {
            return -1.0;
        }
        let arguments_ok = match function.and_then(|function| function.get("arguments")) {
            None | Some(Value::Null) | Some(Value::Object(_)) => true,
            Some(Value::String(raw)) => {
                raw.trim().is_empty() || serde_json::from_str::<Map<String, Value>>(raw).is_ok()
            }
            Some(_) => false,
        };
        if !arguments_ok {
            quality = 0.6;
        }
    }
    quality
}

/// Split model reasoning out of reply text.
///
/// A reply that starts with a complete `<think>...</think>` block always has
/// it removed. When thinking was requested, a reply that only closes the
/// block (the template opened it) is split at `</think>`, and an unterminated
/// block is all reasoning. Returns `(text, reasoning)`.
pub fn split_reasoning(content: &str, thinking_requested: bool) -> (String, Option<String>) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let trimmed = content.trim_start();
    let (reasoning, text) = if let Some(rest) = trimmed.strip_prefix(OPEN) {
        match rest.find(CLOSE) {
            Some(end) => (&rest[..end], &rest[end + CLOSE.len()..]),
            None if thinking_requested => (rest, ""),
            None => return (content.to_string(), None),
        }
    } else if thinking_requested && let Some(end) = content.find(CLOSE) {
        (&content[..end], &content[end + CLOSE.len()..])
    } else {
        return (content.to_string(), None);
    };
    let reasoning = reasoning.trim();
    (
        text.trim_start().to_string(),
        (!reasoning.is_empty()).then(|| reasoning.to_string()),
    )
}

/// Move a leading complete `<think>…</think>` block out of `response.text`
/// into `reasoning_content`, keeping reasoning the provider already returned
/// separately. Orchestration does this for every workload except trading,
/// whose replies are returned exactly as the provider sent them.
pub fn move_leading_reasoning(response: &mut ProviderInvocationResponse) {
    let (text, reasoning) = split_reasoning(response.text.as_str(), false);
    let Some(reasoning) = reasoning else {
        if text.len() != response.text.len() {
            // An empty think block: drop it from the text all the same.
            response.text = text;
        }
        return;
    };
    response.text = text;
    if response
        .reasoning_content
        .as_deref()
        .is_none_or(|existing| existing.trim().is_empty())
    {
        response.reasoning_content = Some(reasoning);
    }
}

/// Whether a provider error says it rejected a native tools or `json_schema`
/// request (rather than failing for another reason), so the request can be
/// retried with the text emulation.
pub fn native_feature_rejected(status: StatusCode, message: &str) -> bool {
    if !matches!(
        status,
        StatusCode::BAD_REQUEST
            | StatusCode::UNPROCESSABLE_ENTITY
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::NOT_IMPLEMENTED
    ) {
        return false;
    }
    let lowered = message.to_ascii_lowercase();
    [
        "tool",
        "function",
        "response_format",
        "json_schema",
        "schema",
        "grammar",
        "jinja",
    ]
    .iter()
    .any(|marker| lowered.contains(marker))
}

const SESSION_AFFINITY_TTL: Duration = Duration::from_secs(30 * 60);
const SESSION_AFFINITY_MAX_ENTRIES: usize = 4_096;

static SESSION_AFFINITY: Lazy<Mutex<HashMap<String, (String, Instant)>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

/// Affinity key for a request: the caller's source plus its session key.
pub fn session_affinity_key(source: Option<&str>, session: Option<&str>) -> Option<String> {
    let session = session.map(str::trim).filter(|value| !value.is_empty())?;
    Some(format!(
        "{}\u{1f}{session}",
        source.unwrap_or("unknown").trim()
    ))
}

/// Candidate that served the session's last turn, if recent.
pub fn session_affinity_candidate(key: &str) -> Option<String> {
    let mut entries = SESSION_AFFINITY.lock().ok()?;
    match entries.get(key) {
        Some((candidate_id, at)) if at.elapsed() <= SESSION_AFFINITY_TTL => {
            Some(candidate_id.clone())
        }
        Some(_) => {
            entries.remove(key);
            None
        }
        None => None,
    }
}

/// Remember the candidate that served the session's latest turn.
pub fn record_session_affinity(key: &str, candidate_id: &str) {
    let Ok(mut entries) = SESSION_AFFINITY.lock() else {
        return;
    };
    if entries.len() >= SESSION_AFFINITY_MAX_ENTRIES && !entries.contains_key(key) {
        entries.retain(|_, (_, at)| at.elapsed() <= SESSION_AFFINITY_TTL);
        if entries.len() >= SESSION_AFFINITY_MAX_ENTRIES
            && let Some(oldest) = entries
                .iter()
                .min_by_key(|(_, (_, at))| *at)
                .map(|(key, _)| key.clone())
        {
            entries.remove(&oldest);
        }
    }
    entries.insert(key.to_string(), (candidate_id.to_string(), Instant::now()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}
        ])
    }

    fn text(role: &str, value: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: MessageContent::Text(value.to_string()),
            ..ChatMessage::default()
        }
    }

    fn tool_conversation() -> Vec<ChatMessage> {
        vec![
            text("user", "Read README.md"),
            ChatMessage {
                role: "assistant".to_string(),
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"README.md\"}"}
                })]),
                ..ChatMessage::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                content: MessageContent::Text("# Gail".to_string()),
                tool_call_id: Some("call_1".to_string()),
                name: Some("read_file".to_string()),
                ..ChatMessage::default()
            },
        ]
    }

    fn request(provider: &str) -> ProviderCompletionRequest {
        let hint = tool_call_system_hint(Some(&tools())).unwrap();
        ProviderCompletionRequest {
            provider: provider.to_string(),
            model: Some("qwen3.5:9b".to_string()),
            api_key: None,
            access_token: None,
            base_url: None,
            messages: tool_conversation(),
            system: Some(format!("You are an agent.\n\n{hint}")),
            max_tokens: None,
            temperature: None,
            timeout_seconds: None,
            reasoning_effort: None,
            request_category: None,
            workflow: None,
            role: None,
            min_model_size_b: None,
            strict_no_downgrade: None,
            source: None,
            request_profile: None,
            extensions: crate::models::ChatExtensions {
                tools: Some(tools()),
                tool_choice: Some(json!("auto")),
                parallel_tool_calls: Some(false),
                ..Default::default()
            },
        }
    }

    #[test]
    fn capabilities_default_by_adapter_and_follow_overrides() {
        let openai = ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("qwen4:35b-a3b".to_string()),
            ..ProviderProfile::default()
        };
        assert_eq!(
            provider_capabilities(&openai),
            ProviderCapabilities {
                native_tools: true,
                json_schema: true,
                thinking: true
            }
        );
        let nvidia = ProviderProfile {
            provider_type: "nvidia".to_string(),
            model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
            ..ProviderProfile::default()
        };
        let caps = provider_capabilities(&nvidia);
        assert!(caps.native_tools && !caps.json_schema && !caps.thinking);
        for provider in ["ollama", "gemini"] {
            let profile = ProviderProfile {
                provider_type: provider.to_string(),
                supports_native_tools: Some(true),
                ..ProviderProfile::default()
            };
            assert_eq!(
                provider_capabilities(&profile),
                ProviderCapabilities::default()
            );
        }
        let opted_out = ProviderProfile {
            supports_native_tools: Some(false),
            supports_json_schema: Some(false),
            supports_thinking: Some(false),
            ..openai
        };
        assert_eq!(
            provider_capabilities(&opted_out),
            ProviderCapabilities::default()
        );
    }

    #[test]
    fn thinking_guess_skips_coder_and_instruct_variants() {
        assert!(model_supports_thinking("qwen3.5:9b"));
        assert!(model_supports_thinking("openai/o3-mini"));
        assert!(!model_supports_thinking("qwen3-coder:30b"));
        assert!(!model_supports_thinking("Qwen3-30B-A3B-Instruct-2507"));
        assert!(!model_supports_thinking("llama3.2"));
    }

    #[test]
    fn native_provider_keeps_tools_and_history_and_drops_the_tool_hint() {
        let mut request = request("openai");
        let applied = apply_provider_capabilities(
            &ProviderCapabilities {
                native_tools: true,
                json_schema: true,
                thinking: true,
            },
            &mut request,
        );
        assert!(applied.native_tools);
        assert_eq!(request.system.as_deref(), Some("You are an agent."));
        assert!(request.extensions.tools.is_some());
        assert_eq!(request.extensions.tool_choice, Some(json!("auto")));
        assert_eq!(
            serde_json::to_value(&request.messages).unwrap(),
            serde_json::to_value(tool_conversation()).unwrap()
        );
    }

    #[test]
    fn emulated_provider_gets_the_hint_and_text_history() {
        let mut request = request("ollama");
        let applied = apply_provider_capabilities(&ProviderCapabilities::default(), &mut request);
        assert!(!applied.native_tools);
        assert!(request.extensions.tools.is_none());
        assert!(request.extensions.tool_choice.is_none());
        assert!(
            request
                .system
                .as_deref()
                .unwrap()
                .ends_with("Do not return bare tool arguments or prose.")
        );
        assert_eq!(request.messages[1].role, "assistant");
        assert!(request.messages[1].tool_calls.is_none());
        assert_eq!(
            serde_json::from_str::<Value>(&request.messages[1].flattened_text()).unwrap(),
            json!({"tool_name": "read_file", "arguments": {"path": "README.md"}})
        );
        assert_eq!(request.messages[2].role, "user");
        assert_eq!(
            request.messages[2].flattened_text(),
            "Tool result for `read_file` (call call_1):\n# Gail"
        );
        assert!(request.messages[2].tool_call_id.is_none());
    }

    #[test]
    fn trading_requests_never_use_native_paths() {
        let mut request = request("openai");
        request.request_category = Some("trading_advisory".to_string());
        request.extensions.enable_thinking = Some(true);
        let applied = apply_provider_capabilities(
            &ProviderCapabilities {
                native_tools: true,
                json_schema: true,
                thinking: true,
            },
            &mut request,
        );
        assert_eq!(applied, AppliedCapabilities::default());
        assert!(request.extensions.is_empty());
    }

    #[test]
    fn json_schema_is_native_or_a_hint() {
        let format = json!({
            "type": "json_schema",
            "json_schema": {"name": "plan", "schema": {"type": "object", "required": ["steps"]}}
        });
        let mut native = request("openai");
        native.extensions = crate::models::ChatExtensions {
            response_format: Some(format.clone()),
            ..Default::default()
        };
        native.system = None;
        let applied = apply_provider_capabilities(
            &ProviderCapabilities {
                json_schema: true,
                ..Default::default()
            },
            &mut native,
        );
        assert!(applied.native_json_schema);
        assert_eq!(native.extensions.response_format, Some(format.clone()));
        assert!(native.system.is_none());

        let mut emulated = native.clone();
        emulated.extensions.response_format = Some(format.clone());
        let applied = apply_provider_capabilities(&ProviderCapabilities::default(), &mut emulated);
        assert!(!applied.native_json_schema);
        assert!(emulated.extensions.response_format.is_none());
        let hint = json_schema_system_hint(format.get("json_schema"));
        assert_eq!(emulated.system.as_deref(), Some(hint.as_str()));
        // The hint is not added twice.
        emulated.extensions.response_format = Some(format);
        apply_provider_capabilities(&ProviderCapabilities::default(), &mut emulated);
        assert_eq!(emulated.system.as_deref(), Some(hint.as_str()));
    }

    #[test]
    fn plain_requests_pass_through_unchanged() {
        let mut request = request("openai");
        request.messages = vec![text("user", "hello")];
        request.system = Some("sys".to_string());
        request.extensions = Default::default();
        let before = serde_json::to_value(&request).unwrap();
        let applied = apply_provider_capabilities(&ProviderCapabilities::default(), &mut request);
        assert_eq!(applied, AppliedCapabilities::default());
        assert_eq!(serde_json::to_value(&request).unwrap(), before);
        assert!(before.get("extensions").is_none());
    }

    #[test]
    fn explicit_thinking_requests() {
        assert_eq!(explicit_thinking_request(None, None), None);
        assert_eq!(explicit_thinking_request(Some("minimal"), None), None);
        assert_eq!(explicit_thinking_request(Some("High"), None), Some(true));
        assert_eq!(
            explicit_thinking_request(Some("high"), Some(&json!({"enable_thinking": false}))),
            Some(false)
        );
        assert_eq!(
            explicit_thinking_request(None, Some(&json!({"enable_thinking": true}))),
            Some(true)
        );
        assert_eq!(
            llamacpp_chat_template_kwargs(None, false),
            json!({"enable_thinking": false})
        );
        assert_eq!(
            llamacpp_chat_template_kwargs(
                Some(&json!({"enable_thinking": false, "reasoning_effort": "high"})),
                true
            ),
            json!({"enable_thinking": true, "reasoning_effort": "high"})
        );
    }

    #[test]
    fn reasoning_is_split_from_text() {
        assert_eq!(
            split_reasoning("<think>\nplan\n</think>\n\nanswer", false),
            ("answer".to_string(), Some("plan".to_string()))
        );
        assert_eq!(
            split_reasoning("<think>\n\n</think>\n\nanswer", false),
            ("answer".to_string(), None)
        );
        assert_eq!(
            split_reasoning("plan</think>answer", true),
            ("answer".to_string(), Some("plan".to_string()))
        );
        assert_eq!(
            split_reasoning("plan</think>answer", false),
            ("plan</think>answer".to_string(), None)
        );
        assert_eq!(
            split_reasoning("<think>still going", true),
            (String::new(), Some("still going".to_string()))
        );
        assert_eq!(
            split_reasoning("<think>still going", false),
            ("<think>still going".to_string(), None)
        );
    }

    #[test]
    fn tool_call_quality_ranks_well_formed_calls_like_json() {
        let good = json!({"id": "1", "type": "function", "function": {"name": "finish", "arguments": "{}"}});
        let no_args =
            json!({"id": "2", "type": "function", "function": {"name": "finish", "arguments": ""}});
        let bad_args = json!({"id": "3", "type": "function", "function": {"name": "finish", "arguments": "{oops"}});
        let unnamed = json!({"id": "4", "type": "function", "function": {"arguments": "{}"}});
        assert!(tool_calls_quality(&[good.clone(), no_args]) > 3.0);
        assert!((0.5..1.0).contains(&tool_calls_quality(&[good.clone(), bad_args])));
        assert!(tool_calls_quality(&[good, unnamed]) < 0.0);
    }

    #[test]
    fn native_rejections_are_recognised() {
        assert!(native_feature_rejected(
            StatusCode::INTERNAL_SERVER_ERROR,
            "tools param requires --jinja flag"
        ));
        assert!(native_feature_rejected(
            StatusCode::BAD_REQUEST,
            "Unsupported response_format type json_schema"
        ));
        assert!(!native_feature_rejected(
            StatusCode::BAD_REQUEST,
            "context length exceeded"
        ));
        assert!(!native_feature_rejected(
            StatusCode::TOO_MANY_REQUESTS,
            "tool rate limit"
        ));
    }

    #[test]
    fn session_affinity_remembers_the_last_candidate() {
        assert_eq!(session_affinity_key(Some("refiner"), Some("  ")), None);
        let key = session_affinity_key(Some("refiner"), Some("agentic-test-session")).unwrap();
        assert_eq!(session_affinity_candidate(&key), None);
        record_session_affinity(&key, "openai:qc02:qwen3.5:9b");
        assert_eq!(
            session_affinity_candidate(&key).as_deref(),
            Some("openai:qc02:qwen3.5:9b")
        );
        let other = session_affinity_key(Some("conductor"), Some("agentic-test-session")).unwrap();
        assert_eq!(session_affinity_candidate(&other), None);
    }

    #[test]
    fn trading_workload_keeps_schema_and_thinking_on_todays_path() {
        let everything = ProviderCapabilities {
            native_tools: true,
            json_schema: true,
            thinking: true,
        };
        let schema = json!({"type": "json_schema", "json_schema": {"name": "advice", "schema": {"type": "object"}}});
        let trading_request = || {
            let mut request = request("openai");
            request.extensions.response_format = Some(schema.clone());
            request.extensions.enable_thinking = Some(true);
            request.extensions.chat_template_kwargs = Some(json!({"enable_thinking": true}));
            request
        };

        // Outside trading every native feature is kept.
        let mut interactive = trading_request();
        let applied = apply_workload_capabilities(&everything, &mut interactive, false);
        assert!(applied.native_tools && applied.native_json_schema);
        assert_eq!(interactive.extensions.enable_thinking, Some(true));

        // In the trading workload json_schema becomes the prompt hint and the
        // thinking request is dropped. Native tools follow the capabilities
        // the caller passes (orchestration gates them by workload).
        let mut trading = trading_request();
        let applied = apply_workload_capabilities(&everything, &mut trading, true);
        assert!(applied.native_tools);
        assert!(!applied.native_json_schema);
        assert_eq!(trading.extensions.response_format, None);
        assert!(trading.system.as_deref().unwrap().contains("JSON"));
        assert_eq!(trading.extensions.enable_thinking, None);
        assert_eq!(trading.extensions.chat_template_kwargs, None);

        let no_native_tools = ProviderCapabilities {
            native_tools: false,
            ..everything
        };
        let mut trading = trading_request();
        let applied = apply_workload_capabilities(&no_native_tools, &mut trading, true);
        assert!(!applied.native_tools);
        assert!(trading.extensions.tools.is_none());
        assert!(
            trading.system.as_deref().unwrap().contains("\"tool_name\""),
            "the emulation hint stays in system"
        );
        assert!(
            trading
                .messages
                .iter()
                .all(|message| message.role != "tool")
        );
    }

    fn invocation(text: &str, reasoning: Option<&str>) -> ProviderInvocationResponse {
        ProviderInvocationResponse {
            text: text.to_string(),
            raw: None,
            latency_ms: 1,
            provider: "openai".to_string(),
            model: "qwen3.5:9b".to_string(),
            usage: None,
            tool_calls: None,
            reasoning_content: reasoning.map(str::to_string),
            finish_reason: None,
        }
    }

    #[test]
    fn leading_reasoning_moves_out_of_the_text() {
        let mut response = invocation("<think>\nweigh it\n</think>\n\nHOLD", None);
        move_leading_reasoning(&mut response);
        assert_eq!(response.text, "HOLD");
        assert_eq!(response.reasoning_content.as_deref(), Some("weigh it"));

        let mut provided = invocation("<think>inline</think>HOLD", Some("separate"));
        move_leading_reasoning(&mut provided);
        assert_eq!(provided.text, "HOLD");
        assert_eq!(provided.reasoning_content.as_deref(), Some("separate"));

        let mut empty_block = invocation("<think>\n\n</think>\n\nHOLD", None);
        move_leading_reasoning(&mut empty_block);
        assert_eq!(empty_block.text, "HOLD");
        assert_eq!(empty_block.reasoning_content, None);

        for unchanged in ["HOLD", "  HOLD <think>x</think>", "<think>unterminated"] {
            let mut response = invocation(unchanged, None);
            move_leading_reasoning(&mut response);
            assert_eq!(response.text, unchanged);
            assert_eq!(response.reasoning_content, None);
        }
    }
}
