use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::aer::AerEvent;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SelectionMode {
    Fastest,
    #[default]
    Best,
    RoundRobin,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum AarnnResponsePreference {
    #[default]
    LlmPreferred,
    PreferAarnnWhenConfident,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AarnnMirrorDirection {
    Input,
    Output,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageUrlValue {
    pub url: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlValue },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Default for MessageContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// OpenAI allows `content: null` (or no content) on an assistant message that
/// carries `tool_calls`. Read both as empty text.
fn nullable_message_content<'de, D>(deserializer: D) -> Result<MessageContent, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<MessageContent>::deserialize(deserializer)?.unwrap_or_default())
}

impl MessageContent {
    pub fn flattened_text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text { text } => text.clone(),
                    ContentPart::ImageUrl { image_url } => image_url.url.clone(),
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub fn image_data_urls(&self) -> Vec<String> {
        match self {
            Self::Text(_) => Vec::new(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    ContentPart::ImageUrl { image_url } => Some(image_url.url.clone()),
                    ContentPart::Text { .. } => None,
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "nullable_message_content")]
    pub content: MessageContent,
    /// Assistant tool calls, kept verbatim (OpenAI chat-completions shape) so
    /// a tool conversation round-trips to providers with native tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    /// On a `role: "tool"` message, the id of the call it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional participant or tool name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn flattened_text(&self) -> String {
        self.content.flattened_text()
    }

    /// The message's non-empty `tool_calls`, if any.
    pub fn tool_calls(&self) -> Option<&[Value]> {
        self.tool_calls.as_deref().filter(|calls| !calls.is_empty())
    }

    /// Whether the message is part of a tool conversation: an assistant tool
    /// call or a tool result.
    pub fn is_tool_exchange(&self) -> bool {
        self.tool_calls().is_some()
            || self.tool_call_id.is_some()
            || self.role.eq_ignore_ascii_case("tool")
    }
}

/// OpenAI chat-completions features that Gail forwards natively to providers
/// that support them, and emulates (or drops) for providers that do not.
///
/// Set by `/v1/chat/completions`; native API callers may pass the same
/// object as `extensions`. Every field is optional and an empty value is
/// never serialized, so requests without it are unchanged.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatExtensions {
    /// OpenAI `tools` (function definitions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// A `json_schema` response format, forwarded as-is where supported so
    /// the provider can constrain its output (llama.cpp: grammar).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    /// Explicit thinking request. `Some(true)` only when the caller asked for
    /// reasoning; `None` keeps each provider's default (local llama.cpp:
    /// thinking off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Caller-supplied llama.cpp `chat_template_kwargs`, merged into the
    /// request for local llama.cpp endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Value>,
    /// Caller prompt-cache / session key. Consecutive requests with the same
    /// key prefer the same endpoint, so its prompt cache is reused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
}

impl ChatExtensions {
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// The non-empty `tools` array, if any.
    pub fn tools(&self) -> Option<&Vec<Value>> {
        self.tools
            .as_ref()
            .and_then(Value::as_array)
            .filter(|tools| !tools.is_empty())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct CostInfo {
    pub amount: f64,
    pub currency: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct TokenUsage {
    pub prompt: Option<u32>,
    pub completion: Option<u32>,
    pub total: Option<u32>,
    pub cached: Option<u32>,
    pub cost: Option<CostInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderCompletionRequest {
    pub provider: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub access_token: Option<String>,
    pub base_url: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub timeout_seconds: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub request_category: Option<String>,
    pub workflow: Option<String>,
    pub role: Option<String>,
    pub min_model_size_b: Option<f64>,
    pub strict_no_downgrade: Option<bool>,
    /// Authenticated API source, such as `refiner`, `continuum`, or `tracey`.
    #[serde(default)]
    pub source: Option<String>,
    /// Optional caller-supplied workload profile (for example `research` or
    /// `project_solver`). Gail derives one from workflow/tags when omitted.
    #[serde(default)]
    pub request_profile: Option<String>,
    /// Native tools, `json_schema` and thinking controls (see
    /// [`ChatExtensions`]).
    #[serde(default, skip_serializing_if = "ChatExtensions::is_empty")]
    pub extensions: ChatExtensions,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionRequest {
    /// Correlation ID supplied by Refiner; generated when absent.
    #[serde(default)]
    pub request_id: Option<String>,
    pub workflow: Option<String>,
    pub role: Option<String>,
    pub preferred_provider: Option<String>,
    pub preferred_model: Option<String>,
    pub preferred_api_key: Option<String>,
    pub preferred_access_token: Option<String>,
    pub fallback_provider: Option<String>,
    pub fallback_model: Option<String>,
    pub fallback_api_key: Option<String>,
    pub fallback_access_token: Option<String>,
    pub base_url: Option<String>,
    pub include_configured: Option<bool>,
    pub selection_mode: Option<SelectionMode>,
    pub max_candidates: Option<usize>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub timeout_seconds: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub request_category: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub request_profile: Option<String>,
    /// Native tools, `json_schema` and thinking controls (see
    /// [`ChatExtensions`]).
    #[serde(default, skip_serializing_if = "ChatExtensions::is_empty")]
    pub extensions: ChatExtensions,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAIReasoningConfig {
    pub effort: Option<String>,
    pub summary: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAIResponseFormat {
    #[serde(rename = "type")]
    pub format_type: Option<String>,
    pub json_schema: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAITextConfig {
    pub format: Option<OpenAIResponseFormat>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAIChatCompletionRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub instructions: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stream: Option<bool>,
    pub response_format: Option<OpenAIResponseFormat>,
    pub tools: Option<Value>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning: Option<OpenAIReasoningConfig>,
    /// OpenAI chat-completions reasoning effort. `low`, `medium` or `high`
    /// also turns thinking on for local llama.cpp models.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// llama.cpp chat-template arguments, e.g. `{"enable_thinking": true}`.
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    /// OpenAI prompt-cache key; Gail also uses it for session affinity.
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    pub workflow: Option<String>,
    pub role: Option<String>,
    pub provider: Option<String>,
    pub api_key: Option<String>,
    pub access_token: Option<String>,
    pub base_url: Option<String>,
    pub include_configured: Option<bool>,
    pub selection_mode: Option<SelectionMode>,
    pub max_candidates: Option<usize>,
    pub request_category: Option<String>,
    pub metadata: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAIResponseRequest {
    pub model: String,
    pub input: Value,
    pub instructions: Option<String>,
    pub temperature: Option<f32>,
    pub max_output_tokens: Option<u32>,
    pub stream: Option<bool>,
    pub text: Option<OpenAITextConfig>,
    pub reasoning: Option<OpenAIReasoningConfig>,
    pub workflow: Option<String>,
    pub role: Option<String>,
    pub provider: Option<String>,
    pub api_key: Option<String>,
    pub access_token: Option<String>,
    pub base_url: Option<String>,
    pub include_configured: Option<bool>,
    pub selection_mode: Option<SelectionMode>,
    pub max_candidates: Option<usize>,
    pub request_category: Option<String>,
    pub metadata: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateSummary {
    pub candidate_id: String,
    pub provider: String,
    pub model: String,
    pub configured_model: String,
    pub resolved_model: String,
    pub source: String,
    /// Stable serving-system identity (for example `native-qc03`).
    #[serde(default)]
    pub host_id: Option<String>,
    pub specialties: Vec<String>,
    pub roles: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateInvocationSummary {
    #[serde(flatten)]
    pub summary: CandidateSummary,
    pub latency_ms: Option<u64>,
    pub quality: f64,
    pub score: f64,
    pub status: String,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionTrace {
    pub workflow: String,
    pub role: String,
    pub task_tags: Vec<String>,
    pub selection_mode: SelectionMode,
    pub returned_early: bool,
    pub early_success_enabled: bool,
    pub early_success_settle_seconds: f64,
    pub selected: CandidateSummary,
    pub candidates: Vec<CandidateInvocationSummary>,
    pub metrics_store_path: String,
    pub specialist_engines: Option<serde_json::Value>,
    pub final_source: String,
    pub final_provider: String,
    pub final_model: String,
    pub aarnn_mirroring: Option<AarnnMirrorTrace>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub request_id: String,
    pub text: String,
    pub provider: String,
    pub model: String,
    pub latency_ms: u64,
    /// Average observed response time available when this request was received.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing_time_estimate_ms: Option<u64>,
    pub usage: Option<TokenUsage>,
    pub trace: Option<CompletionTrace>,
    pub raw: Option<Value>,
    /// Native tool calls returned by the provider, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    /// Reasoning returned separately from `text` (never mixed into it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// The provider's `finish_reason`, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AarnnMirrorRequest {
    /// Gail request identifier for this mirrored exchange.
    pub request_id: String,
    /// Conversation/thread identifier used to group related mirrors.
    pub conversation_id: String,
    pub workflow: String,
    pub role: String,
    /// Input mirrors prompt-side context; output mirrors LLM response text.
    pub direction: AarnnMirrorDirection,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub request_category: Option<String>,
    pub system: Option<String>,
    pub prompt_text: Option<String>,
    /// Direction-specific text transformed into spikes/AER payload.
    pub text: String,
    #[serde(default)]
    pub message_roles: Vec<String>,
    /// Sensory/output base addresses used to encode/decode AER events.
    pub aer_base: u32,
    pub output_base: u32,
    /// Hex encoded `AER1` payload derived from `sensory_spikes`.
    pub aer_payload_hex: String,
    #[serde(default)]
    pub sensory_spikes: Vec<u8>,
    pub network_id: Option<String>,
    pub node_id: Option<String>,
    /// Output-only hint requesting candidate reply metadata from AARNN.
    pub request_candidate_reply: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct AarnnMirrorCandidate {
    pub reply_text: Option<String>,
    pub confidence: Option<f64>,
    #[serde(default)]
    pub usable: bool,
    pub source: Option<String>,
    #[serde(default)]
    pub output_spike_indices: Vec<u32>,
    pub output_aer_payload_hex: Option<String>,
    #[serde(default)]
    pub decoder_version: u64,
    #[serde(default)]
    pub decoder_mapped_neurons: usize,
    #[serde(default)]
    pub network_neurons: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct AarnnMirrorStimulus {
    #[serde(default)]
    pub attempted: bool,
    #[serde(default)]
    pub accepted_batches: usize,
    pub target: Option<String>,
    pub network_id: Option<String>,
    pub error: Option<String>,
    pub output_step_index: Option<u64>,
    #[serde(default)]
    pub output_spike_indices: Vec<u32>,
    pub output_aer_payload_hex: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct AarnnMirrorResponse {
    #[serde(default)]
    pub accepted: bool,
    pub request_id: Option<String>,
    pub conversation_id: Option<String>,
    pub direction: Option<AarnnMirrorDirection>,
    #[serde(default)]
    pub text_chars: usize,
    #[serde(default)]
    pub spike_count: usize,
    pub aer_payload_hex: Option<String>,
    pub candidate: Option<AarnnMirrorCandidate>,
    /// Optional stimulation execution details from AARNN.
    pub stimulation: Option<AarnnMirrorStimulus>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AarnnMirrorInvocationTrace {
    /// Requested mirror direction (`input` or `output`).
    pub direction: AarnnMirrorDirection,
    #[serde(default)]
    pub request_category: Option<String>,
    /// Whether AARNN accepted and processed this exchange.
    pub accepted: bool,
    pub endpoint: String,
    pub latency_ms: u64,
    pub text_chars: usize,
    pub spike_count: usize,
    pub candidate: Option<AarnnMirrorCandidate>,
    pub stimulation: Option<AarnnMirrorStimulus>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AarnnMirrorTrace {
    /// Combined mirror traces attached to a Gail completion response.
    pub enabled: bool,
    pub endpoint: String,
    pub mirror_input: bool,
    pub mirror_output: bool,
    pub response_preference: AarnnResponsePreference,
    pub candidate_confidence_threshold: f64,
    pub candidate_min_reply_chars: usize,
    pub input: Option<AarnnMirrorInvocationTrace>,
    pub output: Option<AarnnMirrorInvocationTrace>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AarnnBridgeStatus {
    pub enabled: bool,
    pub available: bool,
    pub endpoint: Option<String>,
    pub timeout_seconds: f64,
    pub queue_capacity: usize,
    pub worker_count: usize,
    pub enqueue_timeout_ms: u64,
    pub candidate_wait_timeout_ms: u64,
    pub mirror_input: bool,
    pub mirror_output: bool,
    pub request_candidate_reply: bool,
    pub response_preference: AarnnResponsePreference,
    pub candidate_confidence_threshold: f64,
    pub candidate_min_reply_chars: usize,
    pub network_id: Option<String>,
    pub node_id: Option<String>,
    pub sensory_size: usize,
    pub output_size: usize,
    pub aer_sensory_base: u32,
    pub aer_output_base: u32,
    pub max_text_chars: usize,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptionResponse {
    pub request_id: String,
    pub text: String,
    pub provider: String,
    pub model: String,
    pub latency_ms: u64,
    pub usage: Option<TokenUsage>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuromorphicPredictRequest {
    pub engine_name: Option<String>,
    #[serde(default)]
    pub inputs: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuromorphicPredictResponse {
    pub score: f64,
    pub fired: bool,
    pub mode: String,
    pub threshold: f64,
    pub input_spikes: Vec<u8>,
    pub output_spikes: Vec<u8>,
    pub aer_payload_hex: String,
    /// Average observed SNN response time available when this request was received.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing_time_estimate_ms: Option<u64>,
    pub raw: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuromorphicAnalyzeRequest {
    pub text: String,
    pub workflow: Option<String>,
    pub role: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpecialistAnalysisResponse {
    pub relevant: bool,
    pub engine_count: usize,
    pub engines: Vec<Value>,
    pub selected: Option<Value>,
    pub combined_specialties: Vec<String>,
    pub context_blocks: Vec<String>,
    pub context: String,
    /// Average observed SNN analysis time available when this request was received.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing_time_estimate_ms: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AerEncodeRequest {
    pub ts_us: Option<u64>,
    pub base_addr: u32,
    pub spikes: Option<Vec<u8>>,
    pub events: Option<Vec<AerEvent>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AerEncodeResponse {
    pub payload_hex: String,
    pub event_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AerDecodeRequest {
    pub payload_hex: String,
    pub base_addr: Option<u32>,
    pub length: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AerDecodeResponse {
    pub events: Vec<AerEvent>,
    pub spikes: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub service: String,
    pub version: String,
    pub build: crate::build_info::BuildInfo,
}

/// Application-level readiness is deliberately separate from process health.
/// A Gail process can be alive while every configured model endpoint is cold,
/// unavailable, or returning unusable output.  Kubernetes and upstream
/// callers use this response to avoid sending traffic into that state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadinessResponse {
    pub ready: bool,
    pub service: String,
    pub version: String,
    pub build: crate::build_info::BuildInfo,
    pub providers_checked: usize,
    pub providers_ready: usize,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuthContext {
    pub client_id: Option<String>,
}
