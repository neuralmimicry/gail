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
//! Policy: within a family the newest generation that fits a host is the
//! desired state. Speed never holds an upgrade back; it only shapes routing
//! ([`planner::RoutingHint`]) and the `llama-server` arguments. Executors
//! report measured host facts ([`facts`]) so plans follow the hosts as they
//! are, and the fit is modelled per memory tier from the GGUF tensor classes
//! ([`tiering`]), so a mixture-of-experts model is placed and timed by what it
//! touches per token, not by its file size. A fixed eval set ([`eval`]) gives
//! every canary an intelligence score, which also feeds the (off by default)
//! cross-family comparison.
//!
//! Everything is off by default (`model_rotation.enabled: false`) and the
//! default mode is `plan_only`: merging this code changes nothing live.
//! See `docs/model-rotation.md`.

pub mod catalog;
pub mod eval;
pub mod executor;
pub mod facts;
pub mod gguf;
pub mod planner;
pub mod runtime;
pub mod tiering;
pub mod vendors;

use std::{
    cmp::Ordering,
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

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
/// ids (`Qwen/Qwen4-35B-A3B`, `google/gemma-3-27b-it`,
/// `meta-llama/Llama-3.3-70B-Instruct`, `deepseek-ai/DeepSeek-V3.2`), GGUF
/// file names and Ollama-style aliases (`qwen3.5:9b`). One `-`/`_` and a `v`
/// may sit between the family and the number. Returns `None` when the family
/// is not followed by a version number (`Qwen-AgentWorld-35B-A3B`).
pub fn parse_generation(family: &str, name: &str) -> Option<Generation> {
    let family = family.trim();
    if family.is_empty() {
        return None;
    }
    let pattern = format!(
        r"(?i)(?:^|[/_\-:\s]){}[-_]?v?(\d+)(?:\.(\d+))?",
        regex::escape(family)
    );
    let regex = Regex::new(&pattern).ok()?;
    generation_from_captures(&regex, name)
}

fn generation_from_captures(regex: &Regex, name: &str) -> Option<Generation> {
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
    /// When the newest generation fits nowhere on a host, take the newest
    /// older generation that fits and is still newer than the incumbent. On
    /// by default: a newer generation is a necessity, so the newest one that
    /// fits is the desired state. Off: only the newest generation is
    /// planned, and a host where it does not fit keeps its incumbent.
    pub generation_fallback: bool,
    /// Optional case-insensitive regex for families whose names do not put
    /// the version right after the family name (`mistral-(?:small|large)-(\d+)(?:\.(\d+))?`).
    /// Group 1 is the major version, group 2 the optional minor.
    pub generation_pattern: Option<String>,
    /// Only quants whose every file has a sha256 on the Hub.
    pub require_sha256: bool,
    /// Added by vendor discovery as a challenger (not configured).
    pub discovered: bool,
    /// Licences a release must carry (Hub `license:` tag) to be a
    /// candidate; empty = no check. Discovered challengers get the
    /// discovery's eligible licences, checked per release.
    pub eligible_licences: Vec<String>,
}

impl RotationFamilyConfig {
    /// The generation of `name` in this family.
    pub fn generation_of(&self, name: &str) -> Option<Generation> {
        match self
            .generation_pattern
            .as_deref()
            .filter(|pattern| !pattern.trim().is_empty())
        {
            Some(pattern) => Regex::new(&format!("(?i){pattern}"))
                .ok()
                .and_then(|regex| {
                    if !self.discovered {
                        return generation_from_captures(&regex, name);
                    }
                    // Discovered families: the model name, not the
                    // organisation (`deepseek-ai/`), and an unversioned
                    // first release (`gpt-oss-20b`) is generation 1.
                    let tail = name.trim().rsplit('/').next().unwrap_or_default();
                    generation_from_captures(&regex, tail)
                        .or_else(|| regex.is_match(tail).then(|| Generation::new(1, 0)))
                }),
            None => parse_generation(&self.name, name),
        }
    }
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
            generation_fallback: true,
            generation_pattern: None,
            require_sha256: false,
            discovered: false,
            eligible_licences: Vec::new(),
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

/// What kind of device holds a host's models directory. Only
/// non-rotational storage may serve weights by paging (lazy tables, cold
/// experts); on an HDD, or when unknown, everything a model touches must
/// stay resident in RAM or page cache.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum StorageClass {
    Nvme,
    Ssd,
    Hdd,
    /// NFS, CIFS and other network filesystems.
    Network,
    /// tmpfs/ramfs.
    Ram,
    #[default]
    Unknown,
}

impl StorageClass {
    /// Can weights page from this device at an acceptable cost?
    pub fn pages_well(self) -> bool {
        matches!(self, Self::Nvme | Self::Ssd | Self::Ram)
    }

    /// Typical sequential read speed, GB/s (estimates only).
    pub fn read_gbps(self) -> f64 {
        match self {
            Self::Nvme => 2.0,
            Self::Ssd => 0.45,
            Self::Hdd => 0.12,
            Self::Network => 0.1,
            Self::Ram => 10.0,
            Self::Unknown => 0.12,
        }
    }

    /// Typical latency of one random 4 KiB read, seconds (estimates only).
    pub fn random_read_seconds(self) -> f64 {
        match self {
            Self::Nvme => 0.000_08,
            Self::Ssd => 0.000_2,
            Self::Hdd | Self::Unknown => 0.008,
            Self::Network => 0.002,
            Self::Ram => 0.000_001,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Ssd => "ssd",
            Self::Hdd => "hdd",
            Self::Network => "network",
            Self::Ram => "ram",
            Self::Unknown => "unknown",
        }
    }
}

/// The rotation policy (owner directive, 23 December 2026): a newer
/// generation of a model is a necessity, speed only steers routing, and only
/// functional failures roll back.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RotationPolicyConfig {
    /// Never plan a candidate with fewer total parameters than the incumbent
    /// unless Gail's own eval scores it at least as well (keeps "newer"
    /// from meaning "a newer 2B replaces a 9B").
    pub prevent_downsize: bool,
    /// Measured generation speed (with the tuned arguments) below which an
    /// endpoint is marked unusable for routing. Never a rollback reason.
    pub unusable_below_tokens_per_second: f64,
    /// Prompt speed below which prefill-heavy requests avoid an endpoint.
    pub slow_prompt_tokens_per_second: f64,
    /// Requests with more prompt tokens than this are prefill-heavy
    /// (estimated at four characters per token).
    pub prefill_heavy_prompt_tokens: u64,
    /// A canary (or post-swap check) fails when its eval score is more than
    /// this far below the incumbent's on the same host.
    pub max_quality_regression: f64,
    /// A canary fails below this absolute eval score.
    pub min_quality_score: f64,
    /// Executor-reported host facts older than this fall back to the
    /// configured capacities.
    pub facts_max_age_seconds: u64,
    /// Weight of performance (vs intelligence) in candidate ranking, 0..1.
    pub performance_weight: f64,
    /// Generation speed that earns full performance marks.
    pub target_tokens_per_second: f64,
    pub cross_family: CrossFamilyPolicy,
    /// Public benchmark names (case-insensitive substrings) that count
    /// towards a model's public score.
    pub public_benchmarks: Vec<String>,
    /// Count self-reported (unverified) model-card results. Off: only
    /// results the Hub marks `verified` count.
    pub trust_unverified_public_evals: bool,
    /// A candidate that failed functionally on a host (would not load,
    /// failed the chat/JSON check or the eval) is not planned there again
    /// at the same revision until this long has passed.
    pub retry_failed_after_seconds: u64,
    /// Upper bound on any endpoint's RAM budget when no `ram_budget_gib` is
    /// configured (reported facts can never raise a budget past it).
    pub max_ram_budget_gib: f64,
    /// Who may be mid-canary, mid-swap or mid-eval at the same time.
    pub lease: LeasePolicy,
}

/// Rotation work (side-by-side canaries, swaps and incumbent evals) runs
/// under a lease from Gail. At most `max_concurrent` hosts hold one, never
/// two hosts of the same tier, and never the primary advisor's host together
/// with another advisor host, so the trading advisor pool keeps its quorum.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LeasePolicy {
    pub max_concurrent: u32,
    /// A lease expires unless renewed: the executor renews it every third
    /// of this while a canary, swap or eval runs, so one that crashed or
    /// rebooted frees it within this long. A status report from the host
    /// (the end of its run) frees it at once.
    pub ttl_seconds: u64,
}

impl Default for LeasePolicy {
    fn default() -> Self {
        Self {
            max_concurrent: 1,
            ttl_seconds: 20 * 60,
        }
    }
}

impl Default for RotationPolicyConfig {
    fn default() -> Self {
        Self {
            prevent_downsize: true,
            unusable_below_tokens_per_second: 0.5,
            slow_prompt_tokens_per_second: 50.0,
            prefill_heavy_prompt_tokens: 3000,
            max_quality_regression: 0.15,
            min_quality_score: 0.5,
            facts_max_age_seconds: 6 * 3600,
            performance_weight: 0.25,
            target_tokens_per_second: 10.0,
            cross_family: CrossFamilyPolicy::default(),
            public_benchmarks: ["mmlu-pro", "gpqa", "livecodebench", "ifeval", "bbh", "math"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            trust_unverified_public_evals: false,
            retry_failed_after_seconds: 7 * 24 * 3600,
            max_ram_budget_gib: 384.0,
            lease: LeasePolicy::default(),
        }
    }
}

/// Comparing model vendors. The comparison is always computed when more than
/// one family is configured; switching an endpoint to another family is off
/// by default.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CrossFamilyPolicy {
    /// Let the plan move an endpoint to another family's model.
    pub switch: bool,
    /// The challenger's combined score must beat the endpoint family's pick
    /// by at least this much, on Gail's own (measured) eval.
    pub min_score_margin: f64,
    /// Families compared for every endpoint (empty: all configured).
    pub families: Vec<String>,
}

impl Default for CrossFamilyPolicy {
    fn default() -> Self {
        Self {
            switch: false,
            min_score_margin: 0.05,
            families: Vec::new(),
        }
    }
}

/// The per-tier fit and speed model (see [`tiering`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TieringConfig {
    /// Read each candidate quant's GGUF headers (HTTP range requests on the
    /// shard starts) to classify tensors. Off: whole-file estimate only.
    pub fetch_tensor_headers: bool,
    /// Tensor-name regexes for routed expert banks.
    pub expert_patterns: Vec<String>,
    /// Tensor-name regexes for lazily read tables (per-layer n-gram
    /// embeddings, engrams): a few rows per token, read from disk.
    pub lazy_table_patterns: Vec<String>,
    /// On non-rotational storage, this share of the CPU-side expert bytes
    /// may stay on disk and page in when routed to.
    pub cold_expert_fraction: f64,
    /// On non-rotational storage, this share of each lazy table is assumed
    /// hot in page cache; the rest pages from disk.
    pub lazy_hot_fraction: f64,
    /// VRAM for compute buffers at the default micro-batch, GiB.
    pub gpu_overhead_gib: f64,
    /// RAM for compute buffers, the process and the tokenizer, GiB.
    pub cpu_overhead_gib: f64,
    /// Share of the bandwidth bound a mixture-of-experts model reaches.
    pub moe_efficiency: f64,
    /// Share of the bandwidth bound a dense model reaches.
    pub dense_efficiency: f64,
    /// Production context (`-c`) assumed for the KV cache when neither the
    /// executor's report nor the endpoint says.
    pub default_ctx_size: u32,
    /// Production sequences (`--parallel`) assumed likewise (recurrent
    /// state is per sequence).
    pub default_parallel: u32,
}

impl Default for TieringConfig {
    fn default() -> Self {
        Self {
            fetch_tensor_headers: true,
            expert_patterns: vec![r"_exps\.".to_string()],
            lazy_table_patterns: vec![
                r"^per_layer_token_embd\.".to_string(),
                r"engram".to_string(),
            ],
            cold_expert_fraction: 0.15,
            lazy_hot_fraction: 0.1,
            gpu_overhead_gib: 1.0,
            cpu_overhead_gib: 0.5,
            moe_efficiency: 0.6,
            dense_efficiency: 0.8,
            default_ctx_size: 16384,
            default_parallel: 4,
        }
    }
}

/// llama.cpp build requirements. The executor never builds llama.cpp: a
/// host below a candidate's minimum build gets an action item in the plan
/// and a clean refusal from the executor.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaCppPolicy {
    /// Minimum build per architecture (GGUF `general.architecture`, or the
    /// Hub architecture tag).
    pub min_builds: BTreeMap<String, u32>,
    /// Builds at or above this get `--fit on --fit-target <reserve>`
    /// placement; older builds get explicit `-ngl` / `--n-cpu-moe`.
    pub fit_min_build: u32,
    /// Estimated cost of a CPU-only build, for the build scheduler.
    pub build_cpu: BuildCost,
    /// Estimated cost of a CUDA build (nvcc on the ggml-cuda kernel
    /// instances needs several times the memory of a CPU-only build).
    pub build_cuda: BuildCost,
    /// Hosts that never build (`qc*`: heavy aarch64 builds crashed qc01 and
    /// qc00). A trailing `*` matches a prefix.
    pub never_build_on: Vec<String>,
    /// An advisor host builds on at most this share of its cores, however
    /// idle its load average looks: the advisor needs them the moment a
    /// request arrives.
    pub advisor_build_core_fraction: f64,
}

impl Default for LlamaCppPolicy {
    fn default() -> Self {
        Self {
            min_builds: [("qwen4exp", 13141), ("qwen4_moe", 13141)]
                .into_iter()
                .map(|(arch, build)| (arch.to_string(), build))
                .collect(),
            fit_min_build: 13141,
            build_cpu: BuildCost {
                jobs: 4,
                base_ram_gib: 1.0,
                ram_per_job_gib: 1.0,
            },
            build_cuda: BuildCost {
                jobs: 4,
                base_ram_gib: 2.0,
                ram_per_job_gib: 3.0,
            },
            never_build_on: vec!["qc*".to_string()],
            advisor_build_core_fraction: 0.5,
        }
    }
}

/// What one llama.cpp build costs: peak RAM is `base_ram_gib +
/// ram_per_job_gib × jobs`, one job per core.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BuildCost {
    /// Parallel compile jobs (and cores) the estimate is for.
    pub jobs: u32,
    pub base_ram_gib: f64,
    pub ram_per_job_gib: f64,
}

impl Default for BuildCost {
    fn default() -> Self {
        Self {
            jobs: 4,
            base_ram_gib: 1.0,
            ram_per_job_gib: 1.0,
        }
    }
}

impl BuildCost {
    pub fn peak_ram_gib(&self, jobs: u32) -> f64 {
        self.base_ram_gib + self.ram_per_job_gib * f64::from(jobs.max(1))
    }

    /// The most jobs that fit in `spare_gib` and `spare_cores`, at most
    /// `jobs`; 0 if not even one does. Never more jobs than spare cores.
    pub fn jobs_within(&self, spare_gib: f64, spare_cores: u32) -> u32 {
        let by_ram = if self.ram_per_job_gib <= 0.0 {
            self.jobs
        } else {
            let fit = ((spare_gib - self.base_ram_gib) / self.ram_per_job_gib).floor();
            if !fit.is_finite() || fit < 1.0 {
                return 0;
            }
            fit.min(f64::from(u32::MAX)) as u32
        };
        by_ram.min(self.jobs).min(spare_cores)
    }
}

impl LlamaCppPolicy {
    /// Whether `host` may never build (`never_build_on`).
    pub fn never_builds_on(&self, host: &str) -> bool {
        self.never_build_on.iter().any(|pattern| {
            let pattern = pattern.trim();
            match pattern.strip_suffix('*') {
                Some(prefix) => host.starts_with(prefix),
                None => host == pattern,
            }
        })
    }

    /// The minimum build any of `architectures` needs.
    pub fn min_build_for<'a>(
        &self,
        architectures: impl IntoIterator<Item = &'a str>,
    ) -> Option<u32> {
        architectures
            .into_iter()
            .filter_map(|arch| {
                self.min_builds
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case(arch))
                    .map(|(_, build)| *build)
            })
            .max()
    }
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
    /// Explicit VRAM cap. Default: total VRAM minus `vram_reserve_gib`.
    pub vram_budget_gib: Option<f64>,
    /// VRAM kept free for other GPU work (rendering), GiB. Default 0.5.
    pub vram_reserve_gib: Option<f64>,
    pub disk_free_gib: f64,
    /// Storage class of the models directory when no fresh executor report
    /// says otherwise. Unknown is treated like an HDD.
    pub storage: StorageClass,
    /// llama.cpp build number when no fresh executor report says otherwise.
    pub llama_cpp_build: Option<u32>,
    /// Effective RAM bandwidth, GB/s (speed estimates only).
    pub memory_bandwidth_gbps: Option<f64>,
    /// Effective VRAM bandwidth, GB/s (speed estimates only).
    pub vram_bandwidth_gbps: Option<f64>,
    /// Host-GPU link bandwidth, GB/s (default: from the measured PCIe link).
    pub pcie_gbps: Option<f64>,
    /// Effective CPU matmul throughput, GFLOP/s (speed estimates only).
    pub cpu_gflops: Option<f64>,
    /// Effective GPU matmul throughput, TFLOP/s (speed estimates only).
    pub gpu_tflops: Option<f64>,
    /// The alias the endpoint serves today (`qwen3.5:9b`).
    pub current_model: Option<String>,
    /// Production context and sequences, when no executor report says
    /// (they size the KV cache).
    pub ctx_size: Option<u32>,
    pub parallel: Option<u32>,
    /// Role in the trading advisor pool, for the lease rules. Unset fails
    /// closed: no lease (so no canary, swap or incumbent eval) is granted
    /// while any endpoint lacks one.
    pub advisor: Option<AdvisorRole>,
    pub notes: Option<String>,
}

/// An endpoint's place in the trading advisor pool.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorRole {
    /// Not in the advisor pool (`none` in configuration).
    #[default]
    #[serde(rename = "none")]
    NotAdvisor,
    Member,
    /// The big advisor (quorum must never lose it together with another).
    Primary,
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
    /// Deprecated and ignored: speed never fails a canary or triggers a
    /// rollback. See `model_rotation.policy.unusable_below_tokens_per_second`.
    pub min_tokens_per_second: f64,
    pub smoke_max_tokens: u32,
    /// Run Gail's fixed eval set (JSON, reasoning, code, trading-advisory
    /// format) on every canary and on the incumbent, for the intelligence
    /// score and the quality-regression check. Off: JSON smoke test only.
    pub quality_eval: bool,
    pub eval_max_tokens: u32,
    /// Re-measure the incumbent's eval score after this long.
    pub incumbent_eval_max_age_seconds: u64,
    /// Collect host facts (memory, cgroup, disk, storage class, GPU, CPU,
    /// llama.cpp build, incumbent footprint and speed) on every run.
    pub collect_facts: bool,
    /// POST every status to Gail's `/v1/model-rotation/status` (needs a
    /// token with the `model_rotation` scope). The status file is written
    /// either way.
    pub report_to_gail: bool,
    pub nvidia_smi_bin: String,
    pub lock_path: String,
    /// Held (flock) for the whole executor run: a second run on the host
    /// exits at once as busy, touching and reporting nothing.
    pub run_lock_path: String,
    pub download_timeout_seconds: u64,
    pub status_dir: Option<String>,
    /// Hub base URL for downloads (tests point this at a mock).
    pub hf_base: Option<String>,
    /// Per-request timeout of the eval set (the same for the incumbent and
    /// the candidate). A timeout is inconclusive, never a failure.
    pub eval_request_timeout_seconds: u64,
    /// Remove downloaded candidates the plan no longer wants.
    pub cleanup_stranded: bool,
    /// ... once they have not been wanted for this long (sooner when disk
    /// is below the margin).
    pub stranded_grace_seconds: u64,
    /// An unanswered (inconclusive) canary or in-place check is retried
    /// after this long, doubling with each consecutive one ...
    pub inconclusive_retry_base_seconds: u64,
    /// ... up to this.
    pub inconclusive_retry_max_seconds: u64,
    /// An in-place check that answered less than this share of its tasks
    /// is rolled back (not recorded as a failure) and retried later: the
    /// unit is not serving, and the advisor pool calls it directly.
    pub in_place_min_answered_fraction: f64,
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
            min_tokens_per_second: 0.0,
            smoke_max_tokens: 64,
            quality_eval: true,
            eval_max_tokens: 192,
            incumbent_eval_max_age_seconds: 7 * 24 * 3600,
            collect_facts: true,
            report_to_gail: true,
            nvidia_smi_bin: "nvidia-smi".to_string(),
            lock_path: "/run/lock/swarmhpc-service-hook.lock".to_string(),
            run_lock_path: "/run/gail-model-rotator.lock".to_string(),
            download_timeout_seconds: 6 * 3600,
            status_dir: None,
            hf_base: None,
            eval_request_timeout_seconds: 900,
            cleanup_stranded: true,
            stranded_grace_seconds: 2 * 24 * 3600,
            inconclusive_retry_base_seconds: 6 * 3600,
            inconclusive_retry_max_seconds: 7 * 24 * 3600,
            in_place_min_answered_fraction: 0.5,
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
    /// Active rotation leases: the source of truth, read and written under
    /// a file lock on every grant and release. Empty (the default): next to
    /// `status_dir` (`<status_dir>/../leases.json`), which must be
    /// persistent anyway.
    pub lease_path: String,
    pub memory_headroom_gib: f64,
    pub kv_cache_gib: f64,
    pub disk_margin_gib: f64,
    pub measured_resident: Vec<MeasuredResident>,
    pub policy: RotationPolicyConfig,
    pub tiering: TieringConfig,
    pub llama_cpp: LlamaCppPolicy,
    pub endpoints: Vec<RotationEndpointConfig>,
    pub executor: RotationExecutorConfig,
    /// Challenger families from ollama.com and Hub downloads.
    pub vendor_discovery: vendors::VendorDiscoveryConfig,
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
            lease_path: String::new(),
            memory_headroom_gib: 4.0,
            kv_cache_gib: 2.0,
            disk_margin_gib: 10.0,
            measured_resident: Vec::new(),
            policy: RotationPolicyConfig::default(),
            tiering: TieringConfig::default(),
            llama_cpp: LlamaCppPolicy::default(),
            endpoints: Vec::new(),
            executor: RotationExecutorConfig::default(),
            vendor_discovery: vendors::VendorDiscoveryConfig::default(),
        }
    }
}

impl ModelRotationConfig {
    pub fn normalize(&mut self) -> Result<()> {
        self.hf_api_base = self.hf_api_base.trim().trim_end_matches('/').to_string();
        self.vendor_discovery.normalize();
        // Leases and the vendor ranking live with the statuses unless set:
        // the live deployment mounts only that tree persistently.
        let state_dir = Path::new(self.status_dir.trim())
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        if self.lease_path.trim().is_empty() {
            self.lease_path = state_dir.join("leases.json").display().to_string();
        }
        if self.vendor_discovery.cache_path.trim().is_empty() {
            self.vendor_discovery.cache_path = state_dir.join("vendors.json").display().to_string();
        }
        for cost in [
            &mut self.llama_cpp.build_cpu,
            &mut self.llama_cpp.build_cuda,
        ] {
            cost.jobs = cost.jobs.clamp(1, 256);
            cost.base_ram_gib = cost.base_ram_gib.clamp(0.0, 1024.0);
            cost.ram_per_job_gib = cost.ram_per_job_gib.clamp(0.0, 64.0);
        }
        self.llama_cpp.advisor_build_core_fraction =
            finite_or(self.llama_cpp.advisor_build_core_fraction, 0.5).clamp(0.0, 1.0);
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
        let policy = &mut self.policy;
        policy.unusable_below_tokens_per_second =
            finite_or(policy.unusable_below_tokens_per_second, 0.5).clamp(0.0, 1000.0);
        policy.slow_prompt_tokens_per_second =
            finite_or(policy.slow_prompt_tokens_per_second, 50.0).clamp(0.0, 1e6);
        policy.max_quality_regression =
            finite_or(policy.max_quality_regression, 0.15).clamp(0.0, 1.0);
        policy.min_quality_score = finite_or(policy.min_quality_score, 0.5).clamp(0.0, 1.0);
        policy.facts_max_age_seconds = policy.facts_max_age_seconds.clamp(60, 30 * 24 * 3600);
        policy.retry_failed_after_seconds = policy
            .retry_failed_after_seconds
            .clamp(3600, 365 * 24 * 3600);
        policy.performance_weight = finite_or(policy.performance_weight, 0.25).clamp(0.0, 1.0);
        policy.max_ram_budget_gib = finite_or(policy.max_ram_budget_gib, 384.0).clamp(1.0, 16384.0);
        policy.lease.max_concurrent = policy.lease.max_concurrent.clamp(1, 64);
        policy.lease.ttl_seconds = policy.lease.ttl_seconds.clamp(120, 4 * 3600);
        policy.target_tokens_per_second =
            finite_or(policy.target_tokens_per_second, 10.0).clamp(0.1, 1e4);
        policy.cross_family.min_score_margin =
            finite_or(policy.cross_family.min_score_margin, 0.05).clamp(0.0, 1.0);
        policy.cross_family.families = policy
            .cross_family
            .families
            .iter()
            .map(|family| family.trim().to_ascii_lowercase())
            .filter(|family| !family.is_empty())
            .collect();
        let tiering = &mut self.tiering;
        tiering.cold_expert_fraction =
            finite_or(tiering.cold_expert_fraction, 0.15).clamp(0.0, 0.9);
        tiering.lazy_hot_fraction = finite_or(tiering.lazy_hot_fraction, 0.1).clamp(0.0, 1.0);
        tiering.gpu_overhead_gib = finite_or(tiering.gpu_overhead_gib, 1.0).clamp(0.0, 16.0);
        tiering.cpu_overhead_gib = finite_or(tiering.cpu_overhead_gib, 0.5).clamp(0.0, 16.0);
        tiering.moe_efficiency = finite_or(tiering.moe_efficiency, 0.6).clamp(0.05, 1.0);
        tiering.dense_efficiency = finite_or(tiering.dense_efficiency, 0.8).clamp(0.05, 1.0);
        tiering.default_ctx_size = tiering.default_ctx_size.clamp(512, 1 << 21);
        tiering.default_parallel = tiering.default_parallel.clamp(1, 256);
        for pattern in tiering
            .expert_patterns
            .iter()
            .chain(&tiering.lazy_table_patterns)
        {
            Regex::new(pattern).map_err(|_| {
                GailError::invalid_config(format!(
                    "invalid model_rotation.tiering tensor pattern `{pattern}`"
                ))
            })?;
        }
        for family in &mut self.families {
            family.name = family.name.trim().to_ascii_lowercase();
            if family.name.is_empty() {
                return Err(GailError::invalid_config(
                    "model_rotation.families[].name must not be empty",
                ));
            }
            if let Some(pattern) = family
                .generation_pattern
                .as_deref()
                .filter(|pattern| !pattern.trim().is_empty())
            {
                let regex = Regex::new(&format!("(?i){pattern}")).map_err(|_| {
                    GailError::invalid_config(format!(
                        "invalid model_rotation generation_pattern `{pattern}`"
                    ))
                })?;
                if regex.captures_len() < 2 {
                    return Err(GailError::invalid_config(format!(
                        "model_rotation generation_pattern `{pattern}` needs a capture group for the major version"
                    )));
                }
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
        executor.min_tokens_per_second = finite_or(executor.min_tokens_per_second, 0.0).max(0.0);
        executor.smoke_max_tokens = executor.smoke_max_tokens.clamp(8, 1024);
        executor.eval_max_tokens = executor.eval_max_tokens.clamp(16, 2048);
        executor.incumbent_eval_max_age_seconds = executor
            .incumbent_eval_max_age_seconds
            .clamp(3600, 90 * 24 * 3600);
        executor.eval_request_timeout_seconds =
            executor.eval_request_timeout_seconds.clamp(30, 3600);
        executor.stranded_grace_seconds = executor.stranded_grace_seconds.clamp(0, 90 * 24 * 3600);
        executor.inconclusive_retry_base_seconds = executor
            .inconclusive_retry_base_seconds
            .clamp(600, 7 * 24 * 3600);
        executor.inconclusive_retry_max_seconds = executor
            .inconclusive_retry_max_seconds
            .clamp(executor.inconclusive_retry_base_seconds, 30 * 24 * 3600);
        executor.in_place_min_answered_fraction =
            finite_or(executor.in_place_min_answered_fraction, 0.5).clamp(0.0, 1.0);
        if executor.canary_port == executor.service_port {
            return Err(GailError::invalid_config(
                "model_rotation.executor.canary_port must differ from service_port",
            ));
        }
        Ok(())
    }

    /// This configuration plus the challenger families vendor discovery
    /// nominated (configured families always win on a name clash).
    pub fn with_challengers(&self, report: Option<&vendors::VendorReport>) -> Self {
        let mut config = self.clone();
        if let Some(report) = report.filter(|_| self.vendor_discovery.enabled) {
            // Re-checked under this configuration, whatever the report's
            // origin (a cache written under another configuration).
            let mut report = report.clone();
            report.renominate(self, now_unix());
            for family in report.challenger_families(&self.vendor_discovery) {
                if config.family(&family.name).is_none() {
                    config.families.push(family);
                }
            }
        }
        config
    }

    /// Endpoints without an explicit `advisor` role. While any exists, no
    /// rotation lease is granted (the advisor rule cannot be checked).
    pub fn advisor_roles_missing(&self) -> Vec<String> {
        self.endpoints
            .iter()
            .filter(|endpoint| endpoint.advisor.is_none())
            .map(|endpoint| endpoint.host.clone())
            .collect()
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

fn finite_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() { value } else { fallback }
}

pub(crate) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub(crate) fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

pub(crate) fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(crate) fn now_rfc3339() -> String {
    format_unix_rfc3339(now_unix())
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

/// Write `bytes` to `path` atomically and durably: a temp file in the same
/// directory, fsynced, renamed over `path`, then the directory fsynced so
/// the rename survives a crash. Without the syncs a node crash can leave a
/// zero-filled file, and an unreadable lease file stops every rotation.
pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    // Unique per writer, so two threads never share a temp file.
    let temp = path.with_file_name(format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp, path)?;
        std::fs::File::open(parent)?.sync_all()
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Final round, item 1: concurrent atomic writes never share a temp file
    /// or leave one behind, and the result is always a whole value.
    #[test]
    fn atomic_writes_are_whole_and_leave_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("leases.json");
        std::thread::scope(|scope| {
            for writer in 0..4u8 {
                let path = path.clone();
                scope.spawn(move || {
                    for _ in 0..25 {
                        write_atomic(&path, &[b'a' + writer; 4096]).unwrap();
                    }
                });
            }
        });
        let written = std::fs::read(&path).unwrap();
        assert_eq!(written.len(), 4096);
        assert!(written.iter().all(|byte| *byte == written[0]));
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["leases.json".to_string()]);
    }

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
