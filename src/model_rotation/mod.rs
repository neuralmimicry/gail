//! Automatic model rotation: keep every local LLM endpoint on the newest
//! release of its model family that fits the host.
//!
//! Gail's `serve` role discovers releases on the Hugging Face Hub
//! ([`catalog`]), plans one desired model per endpoint from the host's memory
//! and disk budget ([`planner`]) and publishes that plan as a versioned JSON
//! contract ([`runtime`]). A host-side oneshot role, `gail --role
//! model-rotator` ([`executor`]), reads its entry, downloads and verifies the
//! GGUF files, runs a canary `llama-server` and, only in `rotate` mode and
//! behind the shared service-hook lock plus Gail's quiet/failover gate,
//! switches the host's `llama-cpp` unit to the new model with rollback.
//!
//! Everything is off by default (`model_rotation.enabled: false`) and the
//! default mode is `plan_only`: merging this code changes nothing live.
//! See `docs/model-rotation.md`.

pub mod catalog;
pub mod executor;
pub(crate) mod gguf;
pub mod planner;
pub mod runtime;

use std::{cmp::Ordering, fmt};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::errors::{GailError, Result};

/// Schema identifier written into every published plan.
pub const PLAN_SCHEMA: &str = "gail.model-rotation.plan/v1";
/// Schema identifier written into every host status file.
pub const STATUS_SCHEMA: &str = "gail.model-rotation.status/v1";

/// How far rotation may act. Plans and executors each carry a mode; an
/// executor acts on the lower of the two, so either side can hold back.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RotationMode {
    /// Plan and report only. No downloads, no processes, no restarts.
    #[default]
    PlanOnly,
    /// Download, verify and run a side-by-side canary. Never restarts the
    /// production unit.
    Canary,
    /// Canary, then switch the production unit behind the lock and gate.
    Rotate,
}

impl RotationMode {
    fn rank(self) -> u8 {
        match self {
            Self::PlanOnly => 0,
            Self::Canary => 1,
            Self::Rotate => 2,
        }
    }

    /// The more restrictive of two modes.
    pub fn min(self, other: Self) -> Self {
        if self.rank() <= other.rank() {
            self
        } else {
            other
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PlanOnly => "plan_only",
            Self::Canary => "canary",
            Self::Rotate => "rotate",
        }
    }
}

/// A model generation parsed from a family name, e.g. `Qwen4` → 4.0 and
/// `qwen3.5:9b` → 3.5. Ordered numerically (3.10 > 3.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Generation {
    pub major: u32,
    pub minor: u32,
}

impl Generation {
    pub fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    pub fn as_f64(self) -> f64 {
        let digits = if self.minor == 0 {
            1
        } else {
            self.minor.to_string().len() as i32
        };
        self.major as f64 + self.minor as f64 / 10f64.powi(digits)
    }
}

impl Ord for Generation {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then(self.minor.cmp(&other.minor))
    }
}

impl PartialOrd for Generation {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Generation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.minor == 0 {
            write!(f, "{}", self.major)
        } else {
            write!(f, "{}.{}", self.major, self.minor)
        }
    }
}

/// Parse the generation that follows `family` in a model name. Accepts Hub
/// ids (`Qwen/Qwen4-35B-A3B`), GGUF file names and Ollama-style aliases
/// (`qwen3.5:9b`). Returns `None` when the family is not followed by a
/// version number (`Qwen-AgentWorld-35B-A3B`).
pub fn parse_generation(family: &str, name: &str) -> Option<Generation> {
    let family = family.trim();
    if family.is_empty() {
        return None;
    }
    let pattern = format!(
        r"(?i)(?:^|[/_\-:\s]){}(\d+)(?:\.(\d+))?",
        regex::escape(family)
    );
    let regex = Regex::new(&pattern).ok()?;
    let captures = regex.captures(name.trim())?;
    let major = captures.get(1)?.as_str().parse().ok()?;
    let minor = captures
        .get(2)
        .and_then(|value| value.as_str().parse().ok())
        .unwrap_or(0);
    Some(Generation::new(major, minor))
}

static SIZE_TOKEN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)(?:^|[\-_:])(a)?(\d+(?:\.\d+)?)([bt])(?:$|[\-_.:])").unwrap());

/// Total and active parameter counts (billions) from a model name:
/// `Qwen4-35B-A3B` → (35, 3), `Qwen3.8-2.4T-A95B` → (2400, 95).
pub fn parse_parameter_counts(name: &str) -> (Option<f64>, Option<f64>) {
    let tail = name.rsplit('/').next().unwrap_or(name);
    let mut total = None;
    let mut active = None;
    let mut position = 0;
    while let Some(captures) = SIZE_TOKEN.captures_at(tail, position) {
        let whole = captures.get(0).expect("match");
        let value: f64 = captures
            .get(2)
            .and_then(|value| value.as_str().parse().ok())
            .unwrap_or(0.0);
        let scale = match captures.get(3).map(|unit| unit.as_str()) {
            Some("t" | "T") => 1000.0,
            _ => 1.0,
        };
        if captures.get(1).is_some() {
            active.get_or_insert(value * scale);
        } else {
            total.get_or_insert(value * scale);
        }
        // Step back one byte so a shared separator can start the next token.
        position = whole.end().saturating_sub(1).max(whole.start() + 1);
    }
    (total, active)
}

/// The alias an endpoint serves a catalog model under, matching the estate's
/// Ollama-style names: `Qwen/Qwen4-35B-A3B` → `qwen4:35b-a3b`,
/// `Qwen/Qwen3.8-27B` → `qwen3.8:27b`.
pub fn alias_for_model(model_id: &str) -> String {
    let tail = model_id.rsplit('/').next().unwrap_or(model_id).trim();
    match tail.split_once('-') {
        Some((head, rest)) if !rest.is_empty() => {
            format!(
                "{}:{}",
                head.to_ascii_lowercase(),
                rest.to_ascii_lowercase()
            )
        }
        _ => tail.to_ascii_lowercase(),
    }
}

/// One model family to keep current, e.g. Qwen.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RotationFamilyConfig {
    /// Family prefix in model names (`qwen`); also the generation anchor.
    pub name: String,
    /// Hub organisations that publish the original checkpoints.
    pub authors: Vec<String>,
    /// Trusted GGUF publishers, in order of preference.
    pub gguf_publishers: Vec<String>,
    /// Request model names that route to the newest healthy generation.
    pub aliases: Vec<String>,
    /// Quantisations an endpoint may run, best first.
    pub preferred_quants: Vec<String>,
    /// Hub pipeline tags accepted as chat-capable LLMs.
    pub allowed_pipeline_tags: Vec<String>,
    /// Case-insensitive regexes; a matching model id is not a candidate.
    pub exclude_name_patterns: Vec<String>,
    /// When the newest generation fits nowhere on a host, consider older
    /// generations that are still newer than the incumbent. Off by default:
    /// the operator sees "does not fit" rather than a surprise model.
    pub generation_fallback: bool,
}

impl Default for RotationFamilyConfig {
    fn default() -> Self {
        Self {
            name: "qwen".to_string(),
            authors: vec!["Qwen".to_string()],
            gguf_publishers: vec!["ggml-org".to_string(), "Qwen".to_string()],
            aliases: vec!["qwen-latest".to_string(), "qwen".to_string()],
            preferred_quants: ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K", "Q3_K_M", "Q2_K"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            allowed_pipeline_tags: vec![
                "text-generation".to_string(),
                "image-text-to-text".to_string(),
            ],
            exclude_name_patterns: [
                r"-(fp8|awq|gptq|int4|int8|gguf|mlx|onnx|bnb)\b",
                r"-base$",
                r"\b(asr|tts|aligner|sae-|image|drive|embedding|reranker|guard|math|coder|omni|audio|vl)\b",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            generation_fallback: false,
        }
    }
}

/// A measured resident footprint for one model + quant, which replaces the
/// conservative whole-file estimate. Canary results supply these
/// automatically through host status files; configuration can pin them.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MeasuredResident {
    pub repo: String,
    pub quant: String,
    pub resident_gib: f64,
}

/// One local LLM endpoint (one host's `llama-cpp` unit) under rotation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RotationEndpointConfig {
    /// Host id; executors match their `executor.host_id` against it.
    pub host: String,
    /// Gail provider profile name. Defaults to the profile whose
    /// `host_group` is `native-<host>`.
    pub profile: Option<String>,
    pub family: String,
    /// Capacity tier for failover (`gpu`, `cpu-overflow`, `deep-advisor`).
    pub tier: String,
    /// The only endpoint of its tier (the n1sdp 27B-class advisor). Such an
    /// endpoint rotates only after a side-by-side canary and only when
    /// `allow_unique_tier_swap` is set.
    pub unique_tier: bool,
    pub allow_unique_tier_swap: bool,
    pub arch: String,
    pub ram_total_gib: f64,
    pub ram_available_gib: f64,
    /// Memory the incumbent model holds now, released by the swap.
    pub current_resident_gib: f64,
    /// Explicit RAM budget for the model. Default: available + incumbent −
    /// headroom.
    pub ram_budget_gib: Option<f64>,
    pub gpu: bool,
    pub vram_gib: f64,
    /// Explicit VRAM budget. Default: `vram_gib` minus 0.5 GiB.
    pub vram_budget_gib: Option<f64>,
    pub disk_free_gib: f64,
    /// The alias the endpoint serves today (`qwen3.5:9b`).
    pub current_model: Option<String>,
    pub notes: Option<String>,
}

/// Host-side settings for `gail --role model-rotator`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RotationExecutorConfig {
    pub host_id: String,
    /// Local cap on the plan's mode.
    pub mode: RotationMode,
    /// Read the plan from Gail's API (preferred when set) ...
    pub plan_url: Option<String>,
    /// ... or from this file (default: `model_rotation.plan_path`).
    pub plan_path: Option<String>,
    /// Gail base URL for the quiet/failover gate.
    pub gail_base_url: Option<String>,
    /// Environment variable holding the bearer token for plan/gate reads.
    pub gail_token_env: String,
    pub models_dir: String,
    /// LAN mirror directories checked before the Hub (`<dir>/<repo>/<file>`).
    pub mirror_dirs: Vec<String>,
    pub llama_server_bin: String,
    pub llama_service: String,
    /// Drop-in written for the unit; default
    /// `/etc/systemd/system/<service>.service.d/60-gail-model-rotation.conf`.
    pub dropin_path: Option<String>,
    /// Production `llama-server` arguments other than model and alias
    /// (`--host`, `--port`, `-c`, `--threads`, `--parallel`, ...).
    pub serve_args: Vec<String>,
    /// Port of the production unit on 127.0.0.1.
    pub service_port: u16,
    pub canary_port: u16,
    pub canary_ctx_size: u32,
    pub canary_threads: Option<u32>,
    pub canary_start_timeout_seconds: u64,
    pub min_tokens_per_second: f64,
    pub smoke_max_tokens: u32,
    pub lock_path: String,
    pub download_timeout_seconds: u64,
    pub status_dir: Option<String>,
    /// Hub base URL for downloads (tests point this at a mock).
    pub hf_base: Option<String>,
}

impl Default for RotationExecutorConfig {
    fn default() -> Self {
        Self {
            host_id: String::new(),
            mode: RotationMode::PlanOnly,
            plan_url: None,
            plan_path: None,
            gail_base_url: None,
            gail_token_env: "GAIL_MODEL_ROTATION_TOKEN".to_string(),
            models_dir: "/var/lib/gail-models".to_string(),
            mirror_dirs: Vec::new(),
            llama_server_bin: "/opt/llama.cpp/build/bin/llama-server".to_string(),
            llama_service: "llama-cpp".to_string(),
            dropin_path: None,
            serve_args: Vec::new(),
            service_port: 18080,
            canary_port: 18089,
            canary_ctx_size: 4096,
            canary_threads: None,
            canary_start_timeout_seconds: 1800,
            min_tokens_per_second: 2.0,
            smoke_max_tokens: 64,
            lock_path: "/run/lock/swarmhpc-service-hook.lock".to_string(),
            download_timeout_seconds: 6 * 3600,
            status_dir: None,
            hf_base: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelRotationConfig {
    /// Serve role: run discovery, planning, probes and the API.
    pub enabled: bool,
    /// Mode written into published plans.
    pub mode: RotationMode,
    pub hf_api_base: String,
    pub poll_interval_seconds: u64,
    pub probe_interval_seconds: u64,
    pub request_timeout_seconds: u64,
    /// Newest Hub models examined per family and poll.
    pub max_catalog_models: usize,
    pub families: Vec<RotationFamilyConfig>,
    pub plan_path: String,
    pub status_dir: String,
    pub catalog_cache_path: String,
    pub memory_headroom_gib: f64,
    pub kv_cache_gib: f64,
    pub disk_margin_gib: f64,
    pub measured_resident: Vec<MeasuredResident>,
    pub endpoints: Vec<RotationEndpointConfig>,
    pub executor: RotationExecutorConfig,
}

impl Default for ModelRotationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: RotationMode::PlanOnly,
            hf_api_base: "https://huggingface.co".to_string(),
            poll_interval_seconds: 6 * 3600,
            probe_interval_seconds: 60,
            request_timeout_seconds: 30,
            max_catalog_models: 60,
            families: vec![RotationFamilyConfig::default()],
            plan_path: "/srv/gail-training/model-rotation/plan.json".to_string(),
            status_dir: "/srv/gail-training/model-rotation/status".to_string(),
            catalog_cache_path: "/srv/gail-training/model-rotation/catalog.json".to_string(),
            memory_headroom_gib: 4.0,
            kv_cache_gib: 2.0,
            disk_margin_gib: 10.0,
            measured_resident: Vec::new(),
            endpoints: Vec::new(),
            executor: RotationExecutorConfig::default(),
        }
    }
}

impl ModelRotationConfig {
    pub fn normalize(&mut self) -> Result<()> {
        self.hf_api_base = self.hf_api_base.trim().trim_end_matches('/').to_string();
        if self.enabled {
            let parsed = url::Url::parse(&self.hf_api_base).map_err(|_| {
                GailError::invalid_config("model_rotation.hf_api_base must be a URL")
            })?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return Err(GailError::invalid_config(
                    "model_rotation.hf_api_base must be http(s)",
                ));
            }
        }
        // Never poll the Hub more often than every 15 minutes.
        self.poll_interval_seconds = self.poll_interval_seconds.clamp(900, 7 * 24 * 3600);
        self.probe_interval_seconds = self.probe_interval_seconds.clamp(10, 3600);
        self.request_timeout_seconds = self.request_timeout_seconds.clamp(5, 300);
        self.max_catalog_models = self.max_catalog_models.clamp(5, 500);
        self.memory_headroom_gib = self.memory_headroom_gib.clamp(0.0, 64.0);
        self.kv_cache_gib = self.kv_cache_gib.clamp(0.0, 64.0);
        self.disk_margin_gib = self.disk_margin_gib.clamp(0.0, 1024.0);
        for family in &mut self.families {
            family.name = family.name.trim().to_ascii_lowercase();
            if family.name.is_empty() {
                return Err(GailError::invalid_config(
                    "model_rotation.families[].name must not be empty",
                ));
            }
            for pattern in &family.exclude_name_patterns {
                Regex::new(&format!("(?i){pattern}")).map_err(|_| {
                    GailError::invalid_config(format!(
                        "invalid model_rotation exclude pattern `{pattern}`"
                    ))
                })?;
            }
            family.aliases = family
                .aliases
                .iter()
                .map(|alias| alias.trim().to_ascii_lowercase())
                .filter(|alias| !alias.is_empty())
                .collect();
        }
        for endpoint in &mut self.endpoints {
            endpoint.host = endpoint.host.trim().to_string();
            if endpoint.host.is_empty() {
                return Err(GailError::invalid_config(
                    "model_rotation.endpoints[].host must not be empty",
                ));
            }
            endpoint.family = endpoint.family.trim().to_ascii_lowercase();
            if endpoint.family.is_empty() {
                endpoint.family = "qwen".to_string();
            }
            if !self
                .families
                .iter()
                .any(|family| family.name == endpoint.family)
            {
                return Err(GailError::invalid_config(format!(
                    "model_rotation endpoint `{}` names unknown family `{}`",
                    endpoint.host, endpoint.family
                )));
            }
        }
        let executor = &mut self.executor;
        executor.host_id = executor.host_id.trim().to_string();
        executor.canary_start_timeout_seconds =
            executor.canary_start_timeout_seconds.clamp(30, 6 * 3600);
        executor.min_tokens_per_second = executor.min_tokens_per_second.max(0.0);
        executor.smoke_max_tokens = executor.smoke_max_tokens.clamp(8, 1024);
        if executor.canary_port == executor.service_port {
            return Err(GailError::invalid_config(
                "model_rotation.executor.canary_port must differ from service_port",
            ));
        }
        Ok(())
    }

    pub fn family(&self, name: &str) -> Option<&RotationFamilyConfig> {
        self.families
            .iter()
            .find(|family| family.name.eq_ignore_ascii_case(name))
    }

    /// The family a request model alias names, if any.
    pub fn family_for_alias(&self, requested: &str) -> Option<&RotationFamilyConfig> {
        let requested = requested.trim().to_ascii_lowercase();
        self.families
            .iter()
            .find(|family| family.aliases.contains(&requested))
    }

    pub fn measured_resident_gib(&self, repo: &str, quant: &str) -> Option<f64> {
        self.measured_resident
            .iter()
            .find(|item| {
                item.repo.eq_ignore_ascii_case(repo) && item.quant.eq_ignore_ascii_case(quant)
            })
            .map(|item| item.resident_gib)
            .filter(|value| value.is_finite() && *value > 0.0)
    }
}

pub(crate) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub(crate) fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

pub(crate) fn now_rfc3339() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_unix_rfc3339(now.as_secs())
}

/// Format seconds since the epoch as `YYYY-MM-DDTHH:MM:SSZ` (UTC).
pub(crate) fn format_unix_rfc3339(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let remainder = seconds % 86_400;
    let (hour, minute, second) = (remainder / 3600, (remainder % 3600) / 60, remainder % 60);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Write `bytes` to `path` atomically (temp file + rename in the same dir).
pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    let temp = path.with_file_name(format!(".{file_name}.tmp-{}", std::process::id()));
    std::fs::write(&temp, bytes)?;
    std::fs::rename(&temp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_parse_and_order() {
        let qwen4 = parse_generation("qwen", "Qwen/Qwen4-35B-A3B").unwrap();
        let qwen38 = parse_generation("qwen", "Qwen/Qwen3.8-27B").unwrap();
        let qwen35 = parse_generation("qwen", "qwen3.5:9b").unwrap();
        let qwen3 = parse_generation("qwen", "qwen3-32b-centriq2400").unwrap();
        assert_eq!(qwen4, Generation::new(4, 0));
        assert_eq!(qwen38, Generation::new(3, 8));
        assert!(qwen4 > qwen38 && qwen38 > qwen35 && qwen35 > qwen3);
        assert!(Generation::new(3, 10) > Generation::new(3, 8));
        assert_eq!(
            parse_generation("qwen", "Qwen/Qwen-AgentWorld-35B-A3B"),
            None
        );
        assert_eq!(parse_generation("qwen", "gail-inhouse:latest"), None);
        assert_eq!(
            parse_generation("qwen", "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
            Some(Generation::new(4, 0))
        );
        assert_eq!(Generation::new(3, 5).as_f64(), 3.5);
    }

    #[test]
    fn parameter_counts_and_aliases() {
        assert_eq!(
            parse_parameter_counts("Qwen/Qwen4-35B-A3B"),
            (Some(35.0), Some(3.0))
        );
        assert_eq!(
            parse_parameter_counts("Qwen/Qwen3.8-27B"),
            (Some(27.0), None)
        );
        assert_eq!(
            parse_parameter_counts("Qwen/Qwen3.8-2.4T-A95B"),
            (Some(2400.0), Some(95.0))
        );
        assert_eq!(
            parse_parameter_counts("Qwen/Qwen3.8-Flash-Next"),
            (None, None)
        );
        assert_eq!(alias_for_model("Qwen/Qwen4-35B-A3B"), "qwen4:35b-a3b");
        assert_eq!(alias_for_model("Qwen/Qwen3.8-27B"), "qwen3.8:27b");
        assert_eq!(alias_for_model("Qwen/Qwen3.5-9B"), "qwen3.5:9b");
    }

    #[test]
    fn modes_take_the_lower_bound() {
        assert_eq!(
            RotationMode::Rotate.min(RotationMode::Canary),
            RotationMode::Canary
        );
        assert_eq!(
            RotationMode::PlanOnly.min(RotationMode::Rotate),
            RotationMode::PlanOnly
        );
        assert_eq!(
            RotationMode::Rotate.min(RotationMode::Rotate),
            RotationMode::Rotate
        );
    }

    #[test]
    fn rfc3339_formatting() {
        assert_eq!(format_unix_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_rfc3339(1_796_860_800), "2026-12-10T00:00:00Z");
    }

    #[test]
    fn default_config_is_inert_and_valid() {
        let mut config = ModelRotationConfig::default();
        config.normalize().unwrap();
        assert!(!config.enabled);
        assert_eq!(config.mode, RotationMode::PlanOnly);
        assert_eq!(config.executor.mode, RotationMode::PlanOnly);
        assert!(config.family_for_alias("Qwen-Latest").is_some());
        assert!(config.family_for_alias("gail-auto").is_none());
    }
}
