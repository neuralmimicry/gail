use std::{fs, path::Path};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    errors::{GailError, Result},
    models::{AarnnResponsePreference, SelectionMode},
    trading::config::TradingConfig,
};

pub const MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS: u64 = 1_200_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct GailConfig {
    pub governance: crate::governance::GovernanceConfig,
    /// Alexa custom-skill endpoint (`/v1/integrations/alexa`); off by default.
    pub alexa: crate::alexa::AlexaConfig,
    pub server: ServerConfig,
    pub security: SecurityConfig,
    pub orchestration: OrchestrationConfig,
    pub llm_ledger: LlmLedgerConfig,
    pub mirror_worker: MirrorWorkerConfig,
    pub trainer: TrainerConfig,
    pub aarnn_bridge: AarnnBridgeConfig,
    pub audit_logging: AuditLoggingConfig,
    pub nmc_telemetry: NmcTelemetryConfig,
    pub providers: Vec<ProviderProfile>,
    pub specialists: Vec<SpecialistProfile>,
    pub storage: StorageConfig,
    pub trading: TradingConfig,
    pub trading_dashboard: TradingDashboardConfig,
    pub comparative_validation: ComparativeValidationConfig,
    /// Optional native ELM capability. Old configuration files default to off.
    pub elm: crate::elm_config::ElmConfig,
    /// Automatic rotation of local endpoints to the newest model release.
    /// Off by default; see `docs/model-rotation.md`.
    pub model_rotation: crate::model_rotation::ModelRotationConfig,
    /// Planned maintenance windows for advisor endpoints (a training runner
    /// freeing a GPU host). Off until `allowed_endpoints` names one; see
    /// `crate::advisor_maintenance`.
    pub advisor_maintenance: crate::advisor_maintenance::AdvisorMaintenanceConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ComparativeValidationConfig {
    pub enabled: bool,
    pub retain_content_for_validation: bool,
    pub sample_interval_seconds: u64,
    pub minimum_samples: usize,
    pub minimum_useful_rate: f64,
    pub minimum_candidate_quality: f64,
    pub minimum_similarity: f64,
    pub quality_tolerance: f64,
    pub minimum_quality_improvement: f64,
    pub admission_ttl_seconds: u64,
}

impl Default for ComparativeValidationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            retain_content_for_validation: true,
            sample_interval_seconds: 300,
            minimum_samples: 20,
            minimum_useful_rate: 0.75,
            minimum_candidate_quality: 0.5,
            minimum_similarity: 0.35,
            quality_tolerance: 0.08,
            minimum_quality_improvement: 0.05,
            admission_ttl_seconds: 3600,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub public_base_url: Option<String>,
}

/// Customers-backed browser access for Gail's trading-owned dashboard.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TradingDashboardConfig {
    pub enabled: bool,
    pub customers_session_url: String,
    pub customers_session_cookie_name: String,
    pub customers_login_url: String,
    pub customers_timeout_ms: u64,
}

impl Default for TradingDashboardConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            customers_session_url: "http://customers.customers.svc.cluster.local:5010/api/session"
                .to_string(),
            customers_session_cookie_name: "nm_customers_session_v2".to_string(),
            customers_login_url: "https://api.neuralmimicry.ai/auth/external-login".to_string(),
            customers_timeout_ms: 2_000,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    pub api_tokens: Vec<ApiTokenConfig>,
    pub allow_unauthenticated_health: bool,
    pub allow_unauthenticated_metrics: bool,
    /// Extra provider endpoints that API callers may name in a request
    /// `base_url`, beyond the configured `providers[].base_url` values.
    ///
    /// Each entry is an `http(s)://host[:port][/path]` prefix. A request URL
    /// matches when scheme, host and port are equal and its path equals the
    /// entry path or sits below it on a `/` boundary. Entries must not carry
    /// user credentials, a query or a fragment. Gail never attaches its own
    /// provider credentials to an allow-listed endpoint; only the caller's
    /// `api_key`/`access_token` is sent. Empty by default: callers can then
    /// name only configured provider endpoints. See
    /// `crate::request_endpoints`.
    pub allowed_request_endpoints: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ApiTokenConfig {
    pub client_id: String,
    pub token: String,
    pub scopes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct OrchestrationConfig {
    pub enabled: bool,
    pub selection_mode: SelectionMode,
    pub max_parallel_candidates: usize,
    pub interactive_pool_max_in_flight: usize,
    pub solver_pool_max_in_flight: usize,
    /// Reserved capacity for latency-sensitive trading advisories.  Trading
    /// requests use this pool instead of competing with interactive chat or
    /// long-running solver/research requests.
    pub trading_pool_max_in_flight: usize,
    /// Per-class admission waits let short interactive calls fail quickly
    /// while long solver and trading work remains queued independently.
    pub interactive_pool_wait_timeout_ms: u64,
    pub solver_pool_wait_timeout_ms: u64,
    pub trading_pool_wait_timeout_ms: u64,
    pub workload_pool_wait_timeout_ms: u64,
    /// Bounded backpressure wait for a provider/host resource reservation.
    pub candidate_queue_wait_timeout_ms: u64,
    /// Prevent equivalent provider/model work from running twice in one wave.
    pub deduplicate_model_candidates: bool,
    /// Compact oversized prompt histories before they reach a provider.
    pub prompt_compaction_enabled: bool,
    /// Context window assumed for local Ollama/OpenAI-compatible profiles
    /// without an explicit provider-level value.
    #[serde(alias = "default_ollama_context_window_tokens")]
    pub default_local_context_window_tokens: usize,
    /// Conservative tokenizer-independent estimate used for prompt budgeting.
    pub prompt_chars_per_token: usize,
    /// Space reserved for provider chat templates and token-estimation variance.
    pub prompt_safety_margin_tokens: usize,
    pub include_configured_candidates: bool,
    pub health_ttl_seconds: f64,
    pub early_success_enabled: bool,
    pub early_success_settle_seconds: f64,
    pub early_success_min_quality: f64,
    pub candidate_timeout_cap_seconds: Option<u64>,
    pub automation_candidate_timeout_cap_seconds: Option<u64>,
    pub interactive_model_floor_b: f64,
    pub solver_model_floor_b: f64,
    pub strict_no_downgrade: bool,
    pub always_route_specialists: bool,
    /// Workload classes whose requests may use native tool calling. Others
    /// keep the text emulation (and, on llama.cpp, the forced JSON grammar).
    /// Trading is left out by default; a provider's own
    /// `native_tools_workloads` overrides this list.
    pub native_tools_workloads: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AarnnBridgeConfig {
    pub enabled: bool,
    pub endpoint: Option<String>,
    pub access_token: Option<String>,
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
    pub max_text_chars: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NmcTelemetryConfig {
    pub enabled: bool,
    pub base_url: Option<String>,
    pub access_token: Option<String>,
    pub timeout_seconds: f64,
    pub cache_ttl_seconds: f64,
    pub stale_after_seconds: u64,
    pub adaptive_policy: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AuditLoggingConfig {
    pub enabled: bool,
    pub log_llm_prompts: bool,
    pub log_llm_responses: bool,
    /// Full prompt/response bodies require an explicit opt-in.
    pub store_llm_content: bool,
    pub log_aer_payloads: bool,
    pub max_chars: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmLedgerConfig {
    pub enabled: bool,
    pub queue_capacity: usize,
    pub enqueue_timeout_ms: u64,
    pub max_prompt_chars: usize,
    pub max_response_chars: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MirrorWorkerConfig {
    pub enabled: bool,
    pub poll_interval_ms: u64,
    pub batch_size: usize,
    pub max_attempts: u32,
    pub retry_backoff_seconds: u64,
    /// Minimum time between two comparative-validation replays. A replay
    /// stimulates the shared AARNN network again with an exchange it has
    /// already received, and the network's embodied clients pause while a
    /// mirrored exchange is in flight, so periodic re-validation is paced.
    /// Delivery of exchanges not yet mirrored is never paced. 0 disables.
    pub validation_replay_interval_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerServingTarget {
    /// Stable host identity. This must match the provider host_id emitted by
    /// Gail so historical throughput can be used as a tie-breaker.
    pub host_id: String,
    /// OpenAI-compatible llama.cpp base URL, including the /v1 suffix.
    pub endpoint: String,
    /// Model ID returned by the serving endpoint. This is separate from
    /// `base_model` because an adapter-backed endpoint advertises the stable
    /// trained-model alias rather than the underlying Qwen base.
    pub model_alias: Option<String>,
    /// Base model loaded by the target. Adapters are never sent to a target
    /// with a different base model.
    pub base_model: String,
    /// Configured framebuffer capacity in MiB. The trainer uses this as the
    /// deterministic capacity ordering; readiness still comes from the API.
    pub vram_mb: u64,
    pub enabled: bool,
}

impl Default for TrainerServingTarget {
    fn default() -> Self {
        Self {
            host_id: String::new(),
            endpoint: String::new(),
            model_alias: None,
            base_model: String::new(),
            vram_mb: 0,
            enabled: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerConfig {
    pub enabled: bool,
    pub poll_interval_seconds: u64,
    pub min_samples: usize,
    pub max_samples_per_snapshot: usize,
    pub include_degraded: bool,
    /// Providers whose ledger rows never become training data. Default:
    /// `anthropic`, as Anthropic's terms do not allow its outputs to train
    /// other models. Those rows are still mirrored to AARNN.
    pub exclude_providers: Vec<String>,
    pub max_attempts: u32,
    pub retry_backoff_seconds: u64,
    pub recover_infrastructure_failures: bool,
    pub recovery_batch_size: usize,
    pub algorithm: String,
    pub command_template: Option<String>,
    pub command_timeout_seconds: u64,
    pub model_prefix: String,
    pub model_alias: String,
    pub ollama_base_model: String,
    pub rotate_keep: usize,
    /// Number of completed on-disk training snapshots to retain.  The active
    /// snapshot and any in-progress snapshot are retained in addition to this
    /// rolling history so a restart cannot delete the model it must resume.
    pub snapshot_retention: usize,
    pub register_with_ollama: bool,
    pub ollama_cli: String,
    pub ollama_host: Option<String>,
    /// Optional command used to convert a PEFT/Safetensors adapter into a
    /// serving-runtime adapter (normally a GGUF LoRA adapter).  The command
    /// receives the placeholders `{adapter}`, `{output}`, `{base_model}`,
    /// `{snapshot}`, and `{snapshot_id}`.  This is required for model
    /// families which Ollama cannot import directly from Safetensors, such
    /// as Qwen3.5.
    pub ollama_adapter_conversion_command: Option<String>,
    /// Optional llama.cpp targets for the promoted local adapter. An empty
    /// list preserves the legacy single Ollama/qc01 publication path.
    pub serving_targets: Vec<TrainerServingTarget>,
    pub output_root: String,
    /// Permit base models the family table marks heavy (Qwen4-35B-A3B).
    /// A LoRA on such a base needs tens of GB of accelerator memory; leave
    /// this off unless the training hardware has been sized for it. See
    /// docs/trainer-base-models.md.
    pub allow_heavy_base_models: bool,
    /// Optional teacher stage (off by default): a larger model answers the
    /// ledger prompts of a snapshot and its accepted answers become
    /// training targets. See `docs/trainer-teacher-distillation.md`.
    /// An invalid section never stops Gail from loading: it becomes a
    /// disabled teacher that carries the error (see
    /// [`TrainerTeacherConfig::config_error`]).
    #[serde(default, deserialize_with = "deserialize_teacher_leniently")]
    pub teacher: TrainerTeacherConfig,
}

/// Parse `trainer.teacher` without ever failing the whole configuration.
///
/// The serve role runs trading and live traffic and shares this file with the
/// trainer, so a typo in the teacher section (an unknown `mode`, a string
/// where a number belongs) must not take it down. A section that does not
/// parse becomes a disabled teacher carrying the parse error; a missing or
/// empty section is the default (disabled) teacher.
fn deserialize_teacher_leniently<'de, D>(
    deserializer: D,
) -> std::result::Result<TrainerTeacherConfig, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_yaml::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Ok(TrainerTeacherConfig::default());
    }
    Ok(
        serde_yaml::from_value::<TrainerTeacherConfig>(value).unwrap_or_else(|error| {
            TrainerTeacherConfig::invalid(format!("trainer.teacher could not be parsed: {error}"))
        }),
    )
}

/// How accepted teacher answers enter a training snapshot.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TeacherMode {
    /// The teacher's answer replaces the recorded response as the target.
    #[default]
    Relabel,
    /// The recorded example is kept and the teacher's answer is added as a
    /// second example for the same prompt.
    Augment,
}

impl TeacherMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Relabel => "relabel",
            Self::Augment => "augment",
        }
    }
}

/// `trainer.teacher`: distillation from a larger teacher model.
///
/// The trainer worker sends each selected ledger prompt to the serve role's
/// teacher gateway (`POST /v1/internal/teacher/completions`). The gateway
/// resolves `model` through Gail's normal routing, refuses or preempts the
/// call whenever live traffic is in flight, and keeps teacher traffic out of
/// the ledger, the AARNN mirror and the request metrics. A teacher answer
/// replaces or joins an example only if it passes the quality checks; the
/// recorded response is kept otherwise.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerTeacherConfig {
    /// Off by default. Both roles read it: the trainer runs the stage, and
    /// the serve role's teacher gateway refuses every call while it is false.
    pub enabled: bool,
    /// Model string resolved by Gail's routing exactly like a request model
    /// (for example the model-rotation alias `qwen-latest`). Orchestrated
    /// names (`gail-auto`, `auto`) fan out and are refused.
    pub model: String,
    pub mode: TeacherMode,
    /// Base URL of the Gail serve role, which hosts the teacher gateway.
    pub gail_base_url: Option<String>,
    /// Environment variable holding a Gail bearer token with the `teacher`
    /// scope. The token is never read from this file.
    pub gail_token_env: String,
    /// Upper bound on teacher calls per snapshot. Other rows keep their
    /// recorded response.
    pub max_examples_per_snapshot: usize,
    /// Teacher calls in flight from the trainer (1..=4). The gateway also
    /// caps concurrent teacher calls at this value.
    pub concurrency: usize,
    /// Per-call deadline, enforced by the trainer and by the gateway.
    pub request_timeout_seconds: u64,
    /// Wall-clock budget for the whole stage. When it runs out, the
    /// remaining rows keep their recorded response and the snapshot proceeds.
    pub stage_budget_seconds: u64,
    pub max_tokens: u32,
    pub temperature: f32,
    /// Rows whose system prompt plus prompt exceed this are not sent.
    pub max_prompt_chars: usize,
    /// Pause between two teacher calls, even when Gail is idle.
    pub min_interval_ms: u64,
    /// Back-off after a busy answer (429/503, live traffic, preemption).
    /// Doubles per consecutive busy answer up to `busy_backoff_max_ms`; a
    /// longer `Retry-After` wins.
    pub busy_backoff_initial_ms: u64,
    pub busy_backoff_max_ms: u64,
    /// Consecutive non-busy failures (errors, timeouts) that end the stage.
    pub max_consecutive_errors: u32,
    /// Minimum `provider_admission::response_quality` (0..1] a teacher
    /// answer must reach. It must also score at least as high as the
    /// recorded response.
    pub quality_floor: f64,
    /// A teacher answer is used only when the model that actually answered
    /// contains one of these strings (case-insensitive), so a family alias
    /// that fell back to an older generation is not recorded as the
    /// teacher. Empty accepts any model.
    pub require_resolved_model: Vec<String>,
    /// Set when the section is invalid (it does not parse, or it is enabled
    /// with a fan-out model). The teacher is then off on every role: the
    /// serve role logs a warning and its gateway refuses every call
    /// (`teacher_config_invalid`), and the trainer logs an error, records
    /// the reason in the snapshot lineage and trains on the recorded
    /// responses. Never read from the file.
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub config_error: Option<String>,
}

impl Default for TrainerTeacherConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: "qwen-latest".to_string(),
            mode: TeacherMode::Relabel,
            gail_base_url: None,
            gail_token_env: "GAIL_TEACHER_TOKEN".to_string(),
            max_examples_per_snapshot: 32,
            concurrency: 1,
            request_timeout_seconds: 300,
            stage_budget_seconds: 1_800,
            max_tokens: 2_048,
            temperature: 0.2,
            max_prompt_chars: 24_000,
            min_interval_ms: 2_000,
            busy_backoff_initial_ms: 5_000,
            busy_backoff_max_ms: 300_000,
            max_consecutive_errors: 3,
            quality_floor: 0.75,
            require_resolved_model: vec!["qwen4".to_string()],
            config_error: None,
        }
    }
}

impl TrainerTeacherConfig {
    /// A disabled teacher that records why its section was rejected.
    pub fn invalid(reason: impl Into<String>) -> Self {
        Self {
            enabled: false,
            config_error: Some(reason.into()),
            ..Self::default()
        }
    }

    /// Log an invalid section once at start-up: an error on the trainer
    /// role, which would have run the stage, and a warning on every other
    /// role, which carries on with the teacher off.
    pub fn log_config_problem(&self, trainer_role: bool) {
        let Some(error) = self.config_error.as_deref() else {
            return;
        };
        if trainer_role {
            tracing::error!(
                error,
                "trainer.teacher is invalid; the teacher stage is off and the trainer trains on recorded responses until the section is fixed"
            );
        } else {
            tracing::warn!(
                error,
                "trainer.teacher is invalid; the teacher is treated as disabled (the teacher gateway refuses every call) and nothing else is affected"
            );
        }
    }

    /// Never fails: an invalid section turns the teacher off and records
    /// the reason in `config_error` instead (see `deserialize_teacher_leniently`).
    fn normalize(&mut self) {
        self.model = normalize_optional_string(Some(self.model.as_str()))
            .unwrap_or_else(|| "qwen-latest".to_string());
        if self.enabled
            && matches!(
                self.model.to_ascii_lowercase().as_str(),
                "gail-auto" | "auto" | "orchestrated" | "gail/gail-auto" | "gail/auto"
            )
        {
            self.enabled = false;
            self.config_error = Some(format!(
                "trainer.teacher.model {:?} fans out to several candidates; name one model or alias such as qwen-latest",
                self.model
            ));
        }
        if self.config_error.is_some() {
            self.enabled = false;
        }
        self.gail_base_url = normalize_optional_url(self.gail_base_url.as_deref());
        self.gail_token_env = normalize_optional_string(Some(self.gail_token_env.as_str()))
            .unwrap_or_else(|| "GAIL_TEACHER_TOKEN".to_string());
        self.max_examples_per_snapshot = self.max_examples_per_snapshot.clamp(1, 100_000);
        self.concurrency = self.concurrency.clamp(1, 4);
        self.request_timeout_seconds = self.request_timeout_seconds.clamp(10, 3_600);
        self.stage_budget_seconds = self.stage_budget_seconds.clamp(60, 86_400);
        self.max_tokens = self.max_tokens.clamp(16, 32_768);
        self.temperature = if self.temperature.is_finite() {
            self.temperature.clamp(0.0, 2.0)
        } else {
            0.2
        };
        self.max_prompt_chars = self.max_prompt_chars.clamp(256, 262_144);
        self.min_interval_ms = self.min_interval_ms.min(3_600_000);
        self.busy_backoff_initial_ms = self.busy_backoff_initial_ms.clamp(100, 3_600_000);
        self.busy_backoff_max_ms = self
            .busy_backoff_max_ms
            .clamp(self.busy_backoff_initial_ms, 3_600_000);
        self.max_consecutive_errors = self.max_consecutive_errors.clamp(1, 1_000);
        self.quality_floor = if self.quality_floor.is_finite() {
            // Zero would admit empty, refused or truncated JSON answers.
            self.quality_floor.clamp(0.05, 1.0)
        } else {
            0.75
        };
        self.require_resolved_model = self
            .require_resolved_model
            .iter()
            .filter_map(|item| normalize_optional_string(Some(item.as_str())))
            .map(|item| item.to_ascii_lowercase())
            .collect();
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub metrics_path: String,
    pub adaptive_schema_path: String,
    pub api_issues_path: String,
    pub llm_ledger_path: String,
    pub trainer_output_path: String,
    pub postgres_dsn: Option<String>,
    pub ollama_model_store_path: Option<String>,
    /// Encrypted runtime credentials for model-provider downloads.
    pub model_credentials_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderProfile {
    pub name: String,
    #[serde(rename = "provider", alias = "type")]
    pub provider_type: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub access_token: Option<String>,
    pub base_url: Option<String>,
    /// Provider/model context window. `None` means provider-managed except for
    /// Ollama, which uses the orchestration default.
    pub context_window_tokens: Option<usize>,
    /// Forward OpenAI `tools`/`tool_calls` natively. Unset: on for the
    /// `openai` and `nvidia` adapters, off (text emulation) otherwise.
    pub supports_native_tools: Option<bool>,
    /// Forward `response_format: json_schema` natively. Unset: on for the
    /// `openai` adapter (including llama.cpp), off otherwise.
    pub supports_json_schema: Option<bool>,
    /// The model can think when asked. Unset: guessed from the model name.
    pub supports_thinking: Option<bool>,
    /// Workload classes this provider may serve: any of `interactive`,
    /// `solver` and `trading`. Unset or empty: every class. When set, the
    /// provider is never a candidate for another class, whichever route the
    /// request takes (`gail-auto`, an alias, a bare model name, a fallback
    /// wave or `/v1/llm/direct-complete`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workloads: Option<Vec<String>>,
    /// Workload classes whose requests may use native tools on this
    /// provider. Unset: `orchestration.native_tools_workloads`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_tools_workloads: Option<Vec<String>>,
    pub roles: Vec<String>,
    pub specialties: Vec<String>,
    pub weight: f64,
    pub preferred: bool,
    pub source: Option<String>,
    pub host_group: Option<String>,
    pub priority_bias: f64,
    pub usage_penalty_decay_seconds: f64,
    pub max_concurrent_requests: Option<usize>,
    pub resource_cost_cpu: f64,
    pub resource_cost_ram_mb: u64,
    pub resource_cost_vram_mb: u64,
    pub host_cpu_budget: Option<f64>,
    pub host_ram_budget_mb: Option<u64>,
    pub host_vram_budget_mb: Option<u64>,
    pub nmc_agent_id: Option<String>,
    pub nmc_host: Option<String>,
    /// Set by Gail, never read from configuration: `base_url` was named by an
    /// API caller and is not a configured endpoint for this provider type.
    /// Adapters then use only the credentials on this profile (the caller's)
    /// and never fall back to server-held environment keys (GAIL-G01).
    #[serde(skip)]
    pub caller_endpoint: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecialistProfile {
    pub name: String,
    #[serde(rename = "type", alias = "engine")]
    pub engine_type: String,
    pub endpoint: Option<String>,
    pub socket_path: Option<String>,
    pub repo_root: Option<String>,
    pub allow_offline_heuristic: bool,
    pub sensory_size: usize,
    pub output_size: usize,
    pub aer_sensory_base: u32,
    pub aer_output_base: u32,
    pub timeout_seconds: f64,
    pub health_ttl_seconds: f64,
    pub spike_threshold: f64,
    pub roles: Vec<String>,
    pub specialties: Vec<String>,
    pub keyword_hints: Vec<String>,
    pub guidance_lines: Vec<String>,
    pub description: Option<String>,
    pub weight: f64,
    pub prefer_aarnn_designs: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "0.0.0.0:8080".to_string(),
            public_base_url: None,
        }
    }
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            api_tokens: Vec::new(),
            allow_unauthenticated_health: true,
            allow_unauthenticated_metrics: true,
            allowed_request_endpoints: Vec::new(),
        }
    }
}

impl Default for OrchestrationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            selection_mode: SelectionMode::Best,
            max_parallel_candidates: 8,
            interactive_pool_max_in_flight: 8,
            solver_pool_max_in_flight: 4,
            trading_pool_max_in_flight: 3,
            interactive_pool_wait_timeout_ms: 30_000,
            solver_pool_wait_timeout_ms: 900_000,
            trading_pool_wait_timeout_ms: 900_000,
            workload_pool_wait_timeout_ms: 30_000,
            candidate_queue_wait_timeout_ms: 30_000,
            deduplicate_model_candidates: false,
            prompt_compaction_enabled: true,
            default_local_context_window_tokens: 16_384,
            // JSON, tool schemas, and Qwen chat templates routinely tokenize
            // more densely than natural-language prose. Three characters per
            // token keeps the transport-independent estimate below the real
            // provider context limit observed in production.
            prompt_chars_per_token: 3,
            prompt_safety_margin_tokens: 1_024,
            include_configured_candidates: true,
            health_ttl_seconds: 1800.0,
            early_success_enabled: true,
            early_success_settle_seconds: 0.75,
            early_success_min_quality: 0.5,
            candidate_timeout_cap_seconds: Some(45),
            automation_candidate_timeout_cap_seconds: Some(12),
            interactive_model_floor_b: 0.5,
            solver_model_floor_b: 1.5,
            strict_no_downgrade: true,
            always_route_specialists: false,
            native_tools_workloads: default_native_tools_workloads(),
        }
    }
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            metrics_path: "data/provider_metrics.json".to_string(),
            adaptive_schema_path: "data/adaptive_api_schema.json".to_string(),
            api_issues_path: "data/api_issues.json".to_string(),
            llm_ledger_path: "data/llm_interactions.jsonl".to_string(),
            trainer_output_path: "data/training".to_string(),
            postgres_dsn: None,
            ollama_model_store_path: None,
            model_credentials_path: "data/model_credentials/credentials.enc".to_string(),
        }
    }
}

impl Default for LlmLedgerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            queue_capacity: 4096,
            enqueue_timeout_ms: 25,
            max_prompt_chars: 65_536,
            max_response_chars: 65_536,
        }
    }
}

impl Default for MirrorWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_interval_ms: 2_000,
            batch_size: 64,
            max_attempts: 6,
            retry_backoff_seconds: 60,
            validation_replay_interval_ms: 30_000,
        }
    }
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            poll_interval_seconds: 60,
            min_samples: 64,
            max_samples_per_snapshot: 512,
            include_degraded: false,
            exclude_providers: vec!["anthropic".to_string()],
            max_attempts: 6,
            retry_backoff_seconds: 300,
            recover_infrastructure_failures: false,
            recovery_batch_size: 20_000,
            algorithm: "qlora_sft".to_string(),
            command_template: None,
            command_timeout_seconds: 86_400,
            model_prefix: "gail-inhouse".to_string(),
            model_alias: "gail-inhouse:latest".to_string(),
            ollama_base_model: "qwen2.5-coder:1.5b".to_string(),
            rotate_keep: 6,
            snapshot_retention: 6,
            register_with_ollama: true,
            ollama_cli: "ollama".to_string(),
            ollama_host: None,
            ollama_adapter_conversion_command: None,
            serving_targets: Vec::new(),
            output_root: "data/training".to_string(),
            allow_heavy_base_models: false,
            teacher: TrainerTeacherConfig::default(),
        }
    }
}

impl Default for AarnnBridgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            endpoint: None,
            access_token: None,
            timeout_seconds: 4.0,
            queue_capacity: 256,
            worker_count: 2,
            enqueue_timeout_ms: 35,
            candidate_wait_timeout_ms: 300,
            mirror_input: true,
            mirror_output: true,
            request_candidate_reply: true,
            response_preference: AarnnResponsePreference::LlmPreferred,
            candidate_confidence_threshold: 0.98,
            candidate_min_reply_chars: 24,
            network_id: None,
            node_id: None,
            max_text_chars: 8192,
        }
    }
}

impl Default for NmcTelemetryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_url: None,
            access_token: None,
            timeout_seconds: 2.0,
            cache_ttl_seconds: 5.0,
            stale_after_seconds: 300,
            adaptive_policy: Some("balanced".to_string()),
        }
    }
}

impl Default for AuditLoggingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            log_llm_prompts: true,
            log_llm_responses: true,
            store_llm_content: false,
            log_aer_payloads: true,
            max_chars: 65_536,
        }
    }
}

impl Default for ProviderProfile {
    fn default() -> Self {
        Self {
            name: String::new(),
            provider_type: String::new(),
            model: None,
            api_key: None,
            access_token: None,
            base_url: None,
            context_window_tokens: None,
            supports_native_tools: None,
            supports_json_schema: None,
            supports_thinking: None,
            workloads: None,
            native_tools_workloads: None,
            roles: Vec::new(),
            specialties: Vec::new(),
            weight: 0.0,
            preferred: false,
            source: None,
            host_group: None,
            priority_bias: 0.0,
            usage_penalty_decay_seconds: 600.0,
            max_concurrent_requests: None,
            resource_cost_cpu: 0.0,
            resource_cost_ram_mb: 0,
            resource_cost_vram_mb: 0,
            host_cpu_budget: None,
            host_ram_budget_mb: None,
            host_vram_budget_mb: None,
            nmc_agent_id: None,
            nmc_host: None,
            caller_endpoint: false,
        }
    }
}

impl Default for SpecialistProfile {
    fn default() -> Self {
        Self {
            name: "AARNN".to_string(),
            engine_type: "aarnn".to_string(),
            endpoint: None,
            socket_path: None,
            repo_root: None,
            allow_offline_heuristic: true,
            sensory_size: 32,
            output_size: 16,
            aer_sensory_base: 4096,
            aer_output_base: 16384,
            timeout_seconds: 2.0,
            health_ttl_seconds: 300.0,
            spike_threshold: 0.5,
            roles: vec![
                "planner".to_string(),
                "reviewer".to_string(),
                "researcher".to_string(),
                "assistant".to_string(),
            ],
            specialties: vec![
                "aarnn".to_string(),
                "snn".to_string(),
                "neuromorphic".to_string(),
                "aer".to_string(),
            ],
            keyword_hints: Vec::new(),
            guidance_lines: Vec::new(),
            description: None,
            weight: 0.0,
            prefer_aarnn_designs: true,
        }
    }
}

impl GailConfig {
    pub fn load(path: &Path) -> Result<Self> {
        if path.exists() {
            let raw = fs::read_to_string(path)?;
            let rendered = interpolate_env(&raw);
            let mut config: GailConfig = serde_yaml::from_str(&rendered)?;
            config.normalize()?;
            return Ok(config);
        }
        let mut config = GailConfig::default();
        config.normalize()?;
        Ok(config)
    }

    fn normalize(&mut self) -> Result<()> {
        let trainer_command_env = std::env::var("GAIL_TRAINER_COMMAND")
            .ok()
            .filter(|value| !value.trim().is_empty());
        let ollama_host_env = std::env::var("OLLAMA_HOST")
            .ok()
            .filter(|value| !value.trim().is_empty());
        self.elm.normalize()?;
        self.alexa.normalize();
        self.model_rotation.normalize()?;
        if self.server.bind_addr.trim().is_empty() {
            return Err(GailError::invalid_config(
                "server.bind_addr must not be empty",
            ));
        }
        self.server.public_base_url =
            normalize_optional_url(self.server.public_base_url.as_deref());
        self.trading_dashboard.customers_timeout_ms = self
            .trading_dashboard
            .customers_timeout_ms
            .clamp(200, 15_000);
        if self.trading_dashboard.enabled {
            let session_url = url::Url::parse(self.trading_dashboard.customers_session_url.trim())
                .map_err(|_| {
                    GailError::invalid_config("invalid trading dashboard Customers session URL")
                })?;
            if !matches!(session_url.scheme(), "http" | "https")
                || session_url.host_str().is_none()
                || !session_url.username().is_empty()
                || session_url.password().is_some()
                || session_url.query().is_some()
                || session_url.fragment().is_some()
            {
                return Err(GailError::invalid_config(
                    "trading dashboard Customers session URL must be an HTTP(S) endpoint without credentials, query or fragment",
                ));
            }
            let login_url = url::Url::parse(self.trading_dashboard.customers_login_url.trim())
                .map_err(|_| {
                    GailError::invalid_config("invalid trading dashboard Customers login URL")
                })?;
            if login_url.scheme() != "https"
                || login_url.host_str().is_none()
                || !login_url.username().is_empty()
                || login_url.password().is_some()
                || login_url.fragment().is_some()
            {
                return Err(GailError::invalid_config(
                    "trading dashboard Customers login URL must be an HTTPS URL without credentials or fragment",
                ));
            }
            let cookie_name = self.trading_dashboard.customers_session_cookie_name.trim();
            if cookie_name.is_empty()
                || !cookie_name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
            {
                return Err(GailError::invalid_config(
                    "trading dashboard Customers session cookie name is invalid",
                ));
            }
            self.trading_dashboard.customers_session_url = session_url.to_string();
            self.trading_dashboard.customers_login_url = login_url.to_string();
            self.trading_dashboard.customers_session_cookie_name = cookie_name.to_string();
        }
        if self.orchestration.max_parallel_candidates == 0 {
            self.orchestration.max_parallel_candidates = 1;
        }
        self.orchestration.interactive_pool_max_in_flight = self
            .orchestration
            .interactive_pool_max_in_flight
            .clamp(1, 4096);
        self.orchestration.solver_pool_max_in_flight =
            self.orchestration.solver_pool_max_in_flight.clamp(1, 4096);
        self.orchestration.trading_pool_max_in_flight =
            self.orchestration.trading_pool_max_in_flight.clamp(1, 4096);
        self.orchestration.interactive_pool_wait_timeout_ms = self
            .orchestration
            .interactive_pool_wait_timeout_ms
            .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS);
        self.orchestration.solver_pool_wait_timeout_ms = self
            .orchestration
            .solver_pool_wait_timeout_ms
            .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS);
        self.orchestration.trading_pool_wait_timeout_ms = self
            .orchestration
            .trading_pool_wait_timeout_ms
            .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS);
        self.orchestration.workload_pool_wait_timeout_ms = self
            .orchestration
            .workload_pool_wait_timeout_ms
            .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS);
        self.orchestration.candidate_queue_wait_timeout_ms = self
            .orchestration
            .candidate_queue_wait_timeout_ms
            .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS);
        self.orchestration.default_local_context_window_tokens = self
            .orchestration
            .default_local_context_window_tokens
            .clamp(1_024, 4_194_304);
        self.orchestration.prompt_chars_per_token =
            self.orchestration.prompt_chars_per_token.clamp(1, 16);
        self.orchestration.prompt_safety_margin_tokens = self
            .orchestration
            .prompt_safety_margin_tokens
            .clamp(0, 262_144);
        if self.orchestration.health_ttl_seconds < 30.0 {
            self.orchestration.health_ttl_seconds = 30.0;
        }
        self.orchestration.native_tools_workloads = normalize_workload_list(
            "orchestration.native_tools_workloads",
            std::mem::take(&mut self.orchestration.native_tools_workloads),
        )?;
        self.orchestration.interactive_model_floor_b =
            self.orchestration.interactive_model_floor_b.max(0.0);
        self.orchestration.solver_model_floor_b = self.orchestration.solver_model_floor_b.max(0.0);
        if self.orchestration.solver_model_floor_b < self.orchestration.interactive_model_floor_b {
            self.orchestration.solver_model_floor_b = self.orchestration.interactive_model_floor_b;
        }
        self.comparative_validation.sample_interval_seconds = self
            .comparative_validation
            .sample_interval_seconds
            .clamp(10, 86_400);
        self.comparative_validation.minimum_samples =
            self.comparative_validation.minimum_samples.clamp(1, 10_000);
        self.comparative_validation.minimum_useful_rate = self
            .comparative_validation
            .minimum_useful_rate
            .clamp(0.0, 1.0);
        self.comparative_validation.minimum_candidate_quality = self
            .comparative_validation
            .minimum_candidate_quality
            .clamp(0.0, 1.0);
        self.comparative_validation.minimum_similarity = self
            .comparative_validation
            .minimum_similarity
            .clamp(0.0, 1.0);
        self.comparative_validation.quality_tolerance = self
            .comparative_validation
            .quality_tolerance
            .clamp(0.0, 1.0);
        self.comparative_validation.minimum_quality_improvement = self
            .comparative_validation
            .minimum_quality_improvement
            .clamp(0.0, 1.0);
        self.comparative_validation.admission_ttl_seconds = self
            .comparative_validation
            .admission_ttl_seconds
            .clamp(10, 604_800);
        self.aarnn_bridge.endpoint = normalize_optional_url(self.aarnn_bridge.endpoint.as_deref());
        self.aarnn_bridge.access_token =
            normalize_optional_string(self.aarnn_bridge.access_token.as_deref());
        self.aarnn_bridge.network_id =
            normalize_optional_string(self.aarnn_bridge.network_id.as_deref());
        self.aarnn_bridge.node_id = normalize_optional_string(self.aarnn_bridge.node_id.as_deref());
        self.aarnn_bridge.timeout_seconds = self.aarnn_bridge.timeout_seconds.max(0.2);
        self.aarnn_bridge.queue_capacity = self.aarnn_bridge.queue_capacity.clamp(8, 32_768);
        self.aarnn_bridge.worker_count = self.aarnn_bridge.worker_count.clamp(1, 128);
        self.aarnn_bridge.enqueue_timeout_ms =
            self.aarnn_bridge.enqueue_timeout_ms.clamp(1, 10_000);
        self.aarnn_bridge.candidate_wait_timeout_ms =
            self.aarnn_bridge.candidate_wait_timeout_ms.min(30_000);
        self.aarnn_bridge.candidate_confidence_threshold = self
            .aarnn_bridge
            .candidate_confidence_threshold
            .clamp(0.0, 1.0);
        self.aarnn_bridge.candidate_min_reply_chars =
            self.aarnn_bridge.candidate_min_reply_chars.max(1);
        self.aarnn_bridge.max_text_chars = self.aarnn_bridge.max_text_chars.clamp(128, 65_536);
        self.audit_logging.max_chars = self.audit_logging.max_chars.clamp(256, 262_144);
        self.nmc_telemetry.base_url =
            normalize_optional_url(self.nmc_telemetry.base_url.as_deref());
        self.nmc_telemetry.access_token =
            normalize_optional_string(self.nmc_telemetry.access_token.as_deref());
        self.nmc_telemetry.timeout_seconds = self.nmc_telemetry.timeout_seconds.max(0.2);
        self.nmc_telemetry.cache_ttl_seconds = self.nmc_telemetry.cache_ttl_seconds.max(0.2);
        self.nmc_telemetry.stale_after_seconds =
            self.nmc_telemetry.stale_after_seconds.clamp(5, 86_400);
        self.nmc_telemetry.adaptive_policy =
            normalize_nmc_policy(self.nmc_telemetry.adaptive_policy.as_deref());
        if self.storage.metrics_path.trim().is_empty() {
            self.storage.metrics_path = "data/provider_metrics.json".to_string();
        }
        if self.storage.adaptive_schema_path.trim().is_empty() {
            self.storage.adaptive_schema_path = "data/adaptive_api_schema.json".to_string();
        }
        if self.storage.api_issues_path.trim().is_empty() {
            self.storage.api_issues_path = "data/api_issues.json".to_string();
        }
        if self.storage.llm_ledger_path.trim().is_empty() {
            self.storage.llm_ledger_path = "data/llm_interactions.jsonl".to_string();
        }
        if self.storage.trainer_output_path.trim().is_empty() {
            self.storage.trainer_output_path = "data/training".to_string();
        }
        if self
            .storage
            .postgres_dsn
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .is_empty()
        {
            self.storage.postgres_dsn = std::env::var("GAIL_POSTGRES_DSN")
                .ok()
                .or_else(|| std::env::var("DATABASE_URL").ok())
                .filter(|value| !value.trim().is_empty());
        }
        self.llm_ledger.queue_capacity = self.llm_ledger.queue_capacity.clamp(128, 131_072);
        self.llm_ledger.enqueue_timeout_ms = self.llm_ledger.enqueue_timeout_ms.clamp(1, 60_000);
        self.llm_ledger.max_prompt_chars = self.llm_ledger.max_prompt_chars.clamp(256, 262_144);
        self.llm_ledger.max_response_chars = self.llm_ledger.max_response_chars.clamp(256, 262_144);
        self.mirror_worker.poll_interval_ms =
            self.mirror_worker.poll_interval_ms.clamp(100, 60_000);
        self.mirror_worker.batch_size = self.mirror_worker.batch_size.clamp(1, 4096);
        self.mirror_worker.max_attempts = self.mirror_worker.max_attempts.clamp(1, 1_000);
        self.mirror_worker.retry_backoff_seconds =
            self.mirror_worker.retry_backoff_seconds.clamp(1, 86_400);
        self.mirror_worker.validation_replay_interval_ms = self
            .mirror_worker
            .validation_replay_interval_ms
            .min(3_600_000);
        self.trainer.poll_interval_seconds = self.trainer.poll_interval_seconds.clamp(5, 86_400);
        self.trainer.min_samples = self.trainer.min_samples.clamp(1, 1_000_000);
        self.trainer.max_samples_per_snapshot =
            self.trainer.max_samples_per_snapshot.clamp(1, 1_000_000);
        self.trainer.max_attempts = self.trainer.max_attempts.clamp(1, 1_000);
        self.trainer.retry_backoff_seconds = self.trainer.retry_backoff_seconds.clamp(1, 604_800);
        self.trainer.recovery_batch_size = self.trainer.recovery_batch_size.clamp(1, 100_000);
        self.trainer.algorithm = normalize_optional_string(Some(self.trainer.algorithm.as_str()))
            .unwrap_or_else(|| "qlora_sft".to_string());
        self.trainer.command_template = normalize_optional_string(
            self.trainer
                .command_template
                .as_deref()
                .or(trainer_command_env.as_deref()),
        );
        self.trainer.command_timeout_seconds =
            self.trainer.command_timeout_seconds.clamp(30, 604_800);
        self.trainer.model_prefix =
            normalize_optional_string(Some(self.trainer.model_prefix.as_str()))
                .unwrap_or_else(|| "gail-inhouse".to_string());
        self.trainer.model_alias =
            normalize_optional_string(Some(self.trainer.model_alias.as_str()))
                .unwrap_or_else(|| "gail-inhouse:latest".to_string());
        self.trainer.ollama_base_model =
            normalize_optional_string(Some(self.trainer.ollama_base_model.as_str()))
                .unwrap_or_else(|| "qwen2.5-coder:1.5b".to_string());
        self.trainer.rotate_keep = self.trainer.rotate_keep.clamp(1, 128);
        self.trainer.snapshot_retention = self.trainer.snapshot_retention.clamp(2, 128);
        self.trainer.ollama_cli = normalize_optional_string(Some(self.trainer.ollama_cli.as_str()))
            .unwrap_or_else(|| "ollama".to_string());
        self.trainer.ollama_host = normalize_optional_url(
            self.trainer
                .ollama_host
                .as_deref()
                .or(ollama_host_env.as_deref()),
        );
        let adapter_conversion_env = std::env::var("GAIL_OLLAMA_ADAPTER_CONVERSION_COMMAND").ok();
        self.trainer.ollama_adapter_conversion_command = normalize_optional_string(
            self.trainer
                .ollama_adapter_conversion_command
                .as_deref()
                .or(adapter_conversion_env.as_deref()),
        );
        self.trainer.output_root =
            normalize_optional_string(Some(self.trainer.output_root.as_str()))
                .unwrap_or_else(|| self.storage.trainer_output_path.clone());
        self.trainer.teacher.normalize();
        for target in &mut self.trainer.serving_targets {
            target.host_id =
                normalize_optional_string(Some(target.host_id.as_str())).unwrap_or_default();
            target.endpoint =
                normalize_optional_url(Some(target.endpoint.as_str())).unwrap_or_default();
            target.model_alias = normalize_optional_string(target.model_alias.as_deref());
            target.base_model =
                normalize_optional_string(Some(target.base_model.as_str())).unwrap_or_default();
        }
        for provider in &mut self.providers {
            provider.provider_type =
                normalize_optional_string(Some(provider.provider_type.as_str()))
                    .unwrap_or_default();
            provider.model = normalize_optional_string(provider.model.as_deref());
            provider.api_key = normalize_secret_string(provider.api_key.as_deref());
            provider.access_token = normalize_secret_string(provider.access_token.as_deref());
            provider.base_url = normalize_optional_url(provider.base_url.as_deref());
            provider.context_window_tokens = provider
                .context_window_tokens
                .map(|value| value.clamp(1_024, 4_194_304));
            provider.roles = provider
                .roles
                .iter()
                .filter_map(|item| normalize_optional_string(Some(item.as_str())))
                .collect();
            provider.specialties = provider
                .specialties
                .iter()
                .filter_map(|item| normalize_optional_string(Some(item.as_str())))
                .collect();
            provider.workloads =
                normalize_provider_workloads(provider.name.as_str(), provider.workloads.take())?;
            provider.native_tools_workloads = provider
                .native_tools_workloads
                .take()
                .map(|list| {
                    normalize_workload_list(
                        &format!("provider `{}` native_tools_workloads", provider.name),
                        list,
                    )
                })
                .transpose()?;
            provider.source = normalize_optional_string(provider.source.as_deref());
            provider.host_group = normalize_optional_string(provider.host_group.as_deref());
            provider.priority_bias = provider.priority_bias.clamp(-10.0, 10.0);
            provider.usage_penalty_decay_seconds = provider.usage_penalty_decay_seconds.max(30.0);
            provider.max_concurrent_requests = provider.max_concurrent_requests.and_then(|value| {
                if value == 0 {
                    None
                } else {
                    Some(value.min(4096))
                }
            });
            provider.resource_cost_cpu = provider.resource_cost_cpu.max(0.0);
            provider.resource_cost_ram_mb = provider.resource_cost_ram_mb.min(16_777_216);
            provider.resource_cost_vram_mb = provider.resource_cost_vram_mb.min(16_777_216);
            provider.host_cpu_budget = provider.host_cpu_budget.and_then(|value| {
                if value <= 0.0 {
                    None
                } else {
                    Some(value.min(4096.0))
                }
            });
            provider.host_ram_budget_mb = provider.host_ram_budget_mb.and_then(|value| {
                if value == 0 {
                    None
                } else {
                    Some(value.min(16_777_216))
                }
            });
            provider.host_vram_budget_mb = provider.host_vram_budget_mb.and_then(|value| {
                if value == 0 {
                    None
                } else {
                    Some(value.min(16_777_216))
                }
            });
            provider.nmc_agent_id = normalize_optional_string(provider.nmc_agent_id.as_deref());
            provider.nmc_host = normalize_optional_string(provider.nmc_host.as_deref());
            if provider.source.is_none() {
                provider.source = Some("config".to_string());
            }
            provider.name = normalize_optional_string(Some(provider.name.as_str()))
                .unwrap_or_else(|| provider.provider_type.clone());
            if provider.name.trim().is_empty() {
                provider.name = provider.provider_type.clone();
            }
        }
        self.security.allowed_request_endpoints = self
            .security
            .allowed_request_endpoints
            .iter()
            .filter_map(|entry| normalize_optional_string(Some(entry.as_str())))
            .collect();
        for token in &mut self.security.api_tokens {
            token.token = normalize_secret_string(Some(token.token.as_str())).unwrap_or_default();
        }
        self.providers
            .retain(|provider| !provider.provider_type.trim().is_empty());
        for specialist in &mut self.specialists {
            if specialist.name.trim().is_empty() {
                specialist.name = "AARNN".to_string();
            }
            if specialist.keyword_hints.is_empty() {
                specialist.keyword_hints = specialist.specialties.clone();
            }
        }
        self.trading.normalize();
        Ok(())
    }
}

/// Workload classes a provider profile may name in `workloads`. These match
/// the orchestration workload classes.
pub const PROVIDER_WORKLOAD_CLASSES: [&str; 3] = ["interactive", "solver", "trading"];

impl ProviderProfile {
    /// Whether this profile may serve the workload class `label`. A profile
    /// without `workloads` serves every class.
    pub fn allows_workload(&self, label: &str) -> bool {
        self.workloads.as_ref().is_none_or(|allowed| {
            allowed
                .iter()
                .any(|item| item.trim().eq_ignore_ascii_case(label.trim()))
        })
    }
}

/// The default `orchestration.native_tools_workloads`: everything but
/// trading, whose requests keep the text emulation.
fn default_native_tools_workloads() -> Vec<String> {
    vec!["interactive".to_string(), "solver".to_string()]
}

/// Lower-case, de-duplicate and check a provider's `workloads`. An unknown
/// class is a configuration error rather than a silent exclusion; an empty
/// list means unset.
fn normalize_provider_workloads(
    provider_name: &str,
    workloads: Option<Vec<String>>,
) -> Result<Option<Vec<String>>> {
    let Some(workloads) = workloads else {
        return Ok(None);
    };
    let normalized = normalize_workload_list(&format!("provider `{provider_name}`"), workloads)?;
    Ok((!normalized.is_empty()).then_some(normalized))
}

/// Lower-case, de-duplicate and check a list of workload classes. An unknown
/// class is a configuration error.
fn normalize_workload_list(owner: &str, workloads: Vec<String>) -> Result<Vec<String>> {
    let mut normalized: Vec<String> = Vec::new();
    for item in workloads {
        let value = item.trim().to_ascii_lowercase();
        if value.is_empty() {
            continue;
        }
        if !PROVIDER_WORKLOAD_CLASSES.contains(&value.as_str()) {
            return Err(GailError::invalid_config(format!(
                "{owner} names unknown workload `{item}`; expected any of {}",
                PROVIDER_WORKLOAD_CLASSES.join(", ")
            )));
        }
        if !normalized.contains(&value) {
            normalized.push(value);
        }
    }
    Ok(normalized)
}

fn normalize_optional_string(value: Option<&str>) -> Option<String> {
    let cleaned = value.map(str::trim).filter(|value| !value.is_empty())?;
    let lowered = cleaned.to_ascii_lowercase();
    if matches!(lowered.as_str(), "none" | "null" | "nil" | "undefined") {
        return None;
    }
    Some(cleaned.to_owned())
}

/// Resolve a secret reference from the environment while keeping the
/// reference itself safe to place in a mounted configuration file.
fn normalize_secret_string(value: Option<&str>) -> Option<String> {
    let cleaned = normalize_optional_string(value)?;
    let variable = cleaned
        .strip_prefix("${")
        .and_then(|value| value.strip_suffix('}'))
        .or_else(|| cleaned.strip_prefix('$'))
        .filter(|value| {
            !value.is_empty()
                && value.chars().enumerate().all(|(index, ch)| {
                    ch == '_'
                        || ch.is_ascii_alphanumeric() && (index > 0 || ch.is_ascii_alphabetic())
                })
        });
    if let Some(variable) = variable {
        return std::env::var(variable)
            .ok()
            .and_then(|resolved| normalize_optional_string(Some(resolved.as_str())));
    }
    Some(cleaned)
}

fn normalize_optional_url(value: Option<&str>) -> Option<String> {
    let value = normalize_optional_string(value)?;
    if value.contains("://") {
        Some(value.trim_end_matches('/').to_string())
    } else {
        Some(format!("http://{}", value.trim_end_matches('/')))
    }
}

fn normalize_nmc_policy(value: Option<&str>) -> Option<String> {
    let value = normalize_optional_string(value)?;
    let normalized = value.to_ascii_lowercase();
    if matches!(
        normalized.as_str(),
        "balanced" | "throughput" | "risk" | "energy"
    ) {
        Some(normalized)
    } else {
        None
    }
}

fn interpolate_env(raw: &str) -> String {
    let regex = Regex::new(r"\$\{([A-Z0-9_]+)\}").expect("env interpolation regex");
    regex
        .replace_all(raw, |captures: &regex::Captures<'_>| {
            std::env::var(&captures[1]).unwrap_or_default()
        })
        .to_string()
}

#[cfg(test)]
mod tests {
    use reqwest::Client;

    use super::{GailConfig, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS, ProviderProfile, TeacherMode};
    use crate::{aarnn_bridge::AarnnMirrorClient, nmc_telemetry::NmcTelemetryClient};

    #[test]
    fn optional_workflow_components_default_to_enabled() {
        let config = GailConfig::default();
        assert!(config.llm_ledger.enabled);
        assert!(config.aarnn_bridge.enabled);
        assert!(config.nmc_telemetry.enabled);
        assert!(config.trainer.register_with_ollama);
        assert!(config.trading.backtesting_enabled);
    }

    #[test]
    fn prompt_budget_default_is_conservative_for_structured_qwen_requests() {
        let config = GailConfig::default();
        assert_eq!(config.orchestration.prompt_chars_per_token, 3);
        assert_eq!(config.orchestration.prompt_safety_margin_tokens, 1_024);
    }

    #[test]
    fn default_enabled_optional_clients_remain_safe_without_endpoints() {
        let config = GailConfig::default();
        let client = Client::builder().build().expect("http client");
        let aarnn_bridge = AarnnMirrorClient::from_config(&config, client.clone(), &[]);
        let nmc_client = NmcTelemetryClient::from_config(&config, client);
        assert!(
            aarnn_bridge.is_none(),
            "bridge should stay disabled at runtime when no endpoint is configured"
        );
        assert!(
            nmc_client.is_none(),
            "NMC telemetry should stay disabled at runtime when base_url is unset"
        );
    }

    #[test]
    fn workload_pool_wait_timeout_allows_twenty_minutes() {
        let mut config = GailConfig::default();
        config.orchestration.workload_pool_wait_timeout_ms = 1_200_000;
        config.normalize().expect("config normalize");
        assert_eq!(
            config.orchestration.workload_pool_wait_timeout_ms,
            1_200_000
        );
    }

    #[test]
    fn trainer_teacher_is_off_by_default_and_targets_qwen_latest() {
        let config = GailConfig::default();
        let teacher = &config.trainer.teacher;
        assert!(!teacher.enabled);
        assert_eq!(teacher.model, "qwen-latest");
        assert_eq!(teacher.mode, TeacherMode::Relabel);
        assert_eq!(teacher.concurrency, 1);
        assert_eq!(teacher.gail_token_env, "GAIL_TEACHER_TOKEN");
        assert_eq!(teacher.require_resolved_model, vec!["qwen4".to_string()]);

        // A file without a `teacher` section (every existing deployment)
        // keeps the stage off.
        let parsed: GailConfig =
            serde_yaml::from_str("trainer:\n  enabled: true\n  min_samples: 8\n").expect("yaml");
        assert!(parsed.trainer.enabled);
        assert!(!parsed.trainer.teacher.enabled);
        assert_eq!(parsed.trainer.teacher.max_examples_per_snapshot, 32);
    }

    #[test]
    fn trainer_teacher_section_parses_and_normalizes() {
        let mut config: GailConfig = serde_yaml::from_str(
            r#"
trainer:
  teacher:
    enabled: true
    model: " qwen-latest "
    mode: augment
    gail_base_url: "gail.gail.svc.cluster.local:8080/"
    concurrency: 9
    max_examples_per_snapshot: 0
    quality_floor: 0.0
    busy_backoff_initial_ms: 10000
    busy_backoff_max_ms: 50
    require_resolved_model: [" Qwen4 ", ""]
"#,
        )
        .expect("yaml");
        config.normalize().expect("normalize");
        let teacher = &config.trainer.teacher;
        assert!(teacher.enabled);
        assert_eq!(teacher.model, "qwen-latest");
        assert_eq!(teacher.mode, TeacherMode::Augment);
        assert_eq!(
            teacher.gail_base_url.as_deref(),
            Some("http://gail.gail.svc.cluster.local:8080")
        );
        assert_eq!(teacher.concurrency, 4, "concurrency is capped at 4");
        assert_eq!(teacher.max_examples_per_snapshot, 1);
        assert!(
            teacher.quality_floor >= 0.05,
            "a zero floor would admit refused or empty answers"
        );
        assert_eq!(teacher.busy_backoff_max_ms, 10_000);
        assert_eq!(teacher.require_resolved_model, vec!["qwen4".to_string()]);
    }

    #[test]
    fn enabled_teacher_with_a_fan_out_model_turns_off_without_failing_the_config() {
        let mut config = GailConfig::default();
        config.trainer.teacher.enabled = true;
        config.trainer.teacher.model = "gail-auto".to_string();
        config
            .normalize()
            .expect("an invalid teacher section never fails the configuration");
        let teacher = &config.trainer.teacher;
        assert!(
            !teacher.enabled,
            "an invalid teacher is treated as disabled"
        );
        assert!(
            teacher
                .config_error
                .as_deref()
                .is_some_and(|error| error.contains("gail-auto") && error.contains("fans out")),
            "{:?}",
            teacher.config_error
        );
        // The same name is harmless while the stage is off.
        let mut config = GailConfig::default();
        config.trainer.teacher.model = "gail-auto".to_string();
        config
            .normalize()
            .expect("disabled teacher is not validated");
        assert!(config.trainer.teacher.config_error.is_none());
    }

    #[test]
    fn unparseable_teacher_section_does_not_fail_loading() {
        let temp = tempfile::tempdir().expect("tempdir");
        let load = |teacher_yaml: &str| {
            let path = temp.path().join("gail.yaml");
            std::fs::write(
                &path,
                format!(
                    "server:\n  bind_addr: \"127.0.0.1:18080\"\ntrainer:\n  min_samples: 7\n{teacher_yaml}"
                ),
            )
            .expect("write config");
            GailConfig::load(&path).expect("a teacher typo never fails loading")
        };

        for broken in [
            "  teacher:\n    enabled: true\n    mode: relable\n",
            "  teacher:\n    enabled: true\n    concurrency: many\n",
            "  teacher: true\n",
        ] {
            let config = load(broken);
            // The rest of the file is loaded as written.
            assert_eq!(config.server.bind_addr, "127.0.0.1:18080", "{broken}");
            assert_eq!(config.trainer.min_samples, 7, "{broken}");
            let teacher = &config.trainer.teacher;
            assert!(!teacher.enabled, "{broken}");
            assert!(
                teacher
                    .config_error
                    .as_deref()
                    .is_some_and(|error| error.starts_with("trainer.teacher could not be parsed")),
                "{broken}: {:?}",
                teacher.config_error
            );
        }

        // An empty section is the default teacher, and `config_error` is
        // never read from the file.
        for clean in [
            "  teacher:\n",
            "  teacher:\n    config_error: \"from the file\"\n",
        ] {
            let config = load(clean);
            assert!(!config.trainer.teacher.enabled, "{clean}");
            assert!(config.trainer.teacher.config_error.is_none(), "{clean}");
        }
    }

    #[test]
    fn workload_pool_wait_timeout_clamps_to_maximum() {
        let mut config = GailConfig::default();
        config.orchestration.workload_pool_wait_timeout_ms = 9_999_999;
        config.normalize().expect("config normalize");
        assert_eq!(
            config.orchestration.workload_pool_wait_timeout_ms,
            MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS
        );
    }

    fn yaml_provider(workloads: &str) -> String {
        format!(
            "providers:\n  - name: LlamaCppN1SDP\n    provider: openai\n    model: qwen3.5:27b\n    base_url: http://n1sdp.local:8080/v1\n{workloads}"
        )
    }

    #[test]
    fn provider_workloads_are_optional_and_normalized() {
        let mut absent: GailConfig =
            serde_yaml::from_str(&yaml_provider("")).expect("config without workloads");
        absent.normalize().expect("normalize");
        assert_eq!(absent.providers[0].workloads, None);
        assert!(absent.providers[0].allows_workload("solver"));
        let serialized = serde_json::to_value(&absent.providers[0]).expect("serialize");
        assert!(serialized.get("workloads").is_none());

        let mut restricted: GailConfig = serde_yaml::from_str(&yaml_provider(
            "    workloads: [Trading, ' interactive ', trading]\n",
        ))
        .expect("config with workloads");
        restricted.normalize().expect("normalize");
        let profile = &restricted.providers[0];
        assert_eq!(
            profile.workloads.as_deref(),
            Some(&["trading".to_string(), "interactive".to_string()][..])
        );
        assert!(profile.allows_workload("trading"));
        assert!(profile.allows_workload("interactive"));
        assert!(!profile.allows_workload("solver"));

        let mut empty: GailConfig =
            serde_yaml::from_str(&yaml_provider("    workloads: []\n")).expect("empty list");
        empty.normalize().expect("normalize");
        assert_eq!(empty.providers[0].workloads, None);
    }

    #[test]
    fn provider_workloads_reject_unknown_classes() {
        let mut config: GailConfig =
            serde_yaml::from_str(&yaml_provider("    workloads: [trading, solvr]\n"))
                .expect("config");
        let error = config.normalize().expect_err("unknown workload must fail");
        let message = error.to_string();
        assert!(message.contains("LlamaCppN1SDP"), "{message}");
        assert!(message.contains("solvr"), "{message}");
    }

    #[test]
    fn provider_profile_allows_every_workload_by_default() {
        let profile = ProviderProfile::default();
        for workload in super::PROVIDER_WORKLOAD_CLASSES {
            assert!(profile.allows_workload(workload));
        }
    }

    #[test]
    fn native_tools_workloads_default_to_everything_but_trading() {
        let mut config = GailConfig::default();
        config.normalize().expect("normalize");
        assert_eq!(
            config.orchestration.native_tools_workloads,
            vec!["interactive".to_string(), "solver".to_string()]
        );

        let mut configured: GailConfig = serde_yaml::from_str(
            "orchestration:\n  native_tools_workloads: [Solver, trading, solver]\nproviders:\n  - name: LlamaCppSM00\n    provider: openai\n    native_tools_workloads: []\n",
        )
        .expect("config");
        configured.normalize().expect("normalize");
        assert_eq!(
            configured.orchestration.native_tools_workloads,
            vec!["solver".to_string(), "trading".to_string()]
        );
        // An empty provider list means no native tools on that provider.
        assert_eq!(
            configured.providers[0].native_tools_workloads,
            Some(Vec::new())
        );

        let mut invalid: GailConfig =
            serde_yaml::from_str("orchestration:\n  native_tools_workloads: [tradng]\n")
                .expect("config");
        let error = invalid.normalize().expect_err("unknown class must fail");
        assert!(error.to_string().contains("tradng"), "{error}");
    }

    #[test]
    fn unknown_provider_fields_are_ignored_by_the_parser() {
        // Deploy-order guarantee: a build that predates a provider field
        // parses a config that sets it and ignores the field.
        let mut config: GailConfig = serde_yaml::from_str(
            "providers:\n  - name: LlamaCppSM00\n    provider: openai\n    a_future_field: [1, 2]\n",
        )
        .expect("unknown provider fields parse");
        config.normalize().expect("normalize");
        assert_eq!(config.providers[0].name, "LlamaCppSM00");
    }
}
