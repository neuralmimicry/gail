//! Planning: one desired model per endpoint, from the catalog, the host's
//! capacities and what the executors have measured.
//!
//! Policy (owner directive, 23 December 2026):
//!
//! * **Newer is a necessity.** Within a family the newest generation that
//!   fits a host is the desired state (with `generation_fallback`, an older
//!   generation that is still newer than the incumbent when the newest does
//!   not fit). A slow host is never a reason to keep an old model: speed
//!   only shapes routing ([`RoutingHint`]) and the `llama-server` arguments.
//! * **Measured capacities.** Executor reports ([`HostFacts`]) replace the
//!   configured capacities while they are fresh; every figure in the plan
//!   says whether it was measured or configured.
//! * **Tiered fit.** With tensor classes from the GGUF headers, the fit is
//!   planned per memory tier ([`tiering`]); otherwise it falls back to a
//!   measured footprint or the conservative whole-file estimate.
//! * **Builds are an action item.** A host whose llama.cpp is too old for
//!   the desired model gets an action item; the executor refuses cleanly.
//! * **Vendors are compared.** With more than one family configured, each
//!   endpoint's plan carries a comparison by intelligence (Gail's own eval,
//!   else trusted public results) and performance. Switching families is
//!   off by default (`policy.cross_family.switch`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    AdvisorRole, Generation, ModelRotationConfig, PLAN_SCHEMA, RotationEndpointConfig,
    RotationFamilyConfig, RotationMode, StorageClass, bytes_to_gib,
    catalog::{Catalog, CatalogModel, FamilyCatalog, GgufFile, GgufQuant},
    eval::EvalSummary,
    executor::{FailedCandidate, HostStatus},
    facts::{HostFacts, StoredModel},
    gguf::{KvGeometry, TensorClasses, cache_type_bytes},
    now_rfc3339, parse_parameter_counts,
    tiering::{self, HostResources, Placement, SpeedBasis, SpeedEstimate, round1},
    vendors::{VendorFamily, VendorReport},
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanAction {
    Keep,
    Rotate,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EstimateBasis {
    /// Whole files + KV allowance.
    Conservative,
    /// A canary or operator measured the resident set.
    Measured,
    /// Per-tier model from the GGUF tensor classes.
    TensorModel,
}

/// Where a capacity figure came from.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// A fresh executor report from the host.
    Measured,
    /// `model_rotation.endpoints[]` in Gail's configuration.
    Config,
    /// Not known; the safe assumption was used.
    #[default]
    Conservative,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ResidentEstimate {
    pub basis: EstimateBasis,
    /// Weights resident in memory (RAM + VRAM), GiB.
    pub weights_gib: f64,
    pub kv_cache_gib: f64,
    /// Planned RAM use, GiB.
    pub ram_gib: f64,
    /// Planned VRAM use, GiB.
    pub vram_gib: f64,
    /// Bytes left on (non-rotational) disk and paged in on demand, GiB.
    #[serde(default)]
    pub paged_from_disk_gib: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IntelligenceSource {
    /// Gail's fixed eval set, run by executor canaries.
    OwnEval,
    /// Trusted (verified) public model-card results.
    Public,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Intelligence {
    /// 0..1.
    pub score: f64,
    pub source: IntelligenceSource,
    pub samples: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DesiredModel {
    pub model_id: String,
    pub alias: String,
    pub generation: Option<Generation>,
    pub repo: String,
    pub revision: Option<String>,
    pub quant: String,
    pub files: Vec<GgufFile>,
    pub total_bytes: u64,
    /// Hub architecture tag (`qwen4_moe`).
    pub architecture: Option<String>,
    pub llama_cpp_pull: Option<u32>,
    pub estimate: ResidentEstimate,
    /// Extra `llama-server` arguments (placement, micro-batch, op offload).
    pub extra_args: Vec<String>,
    /// `general.architecture` of the GGUF (`qwen4exp`): the name the host's
    /// llama.cpp must know. The executor checks it before downloading.
    #[serde(default)]
    pub gguf_architecture: Option<String>,
    #[serde(default)]
    pub min_llama_cpp_build: Option<u32>,
    #[serde(default)]
    pub params_b: Option<f64>,
    #[serde(default)]
    pub active_params_b: Option<f64>,
    #[serde(default)]
    pub placement: Option<Placement>,
    #[serde(default)]
    pub speed: Option<SpeedEstimate>,
    #[serde(default)]
    pub intelligence: Option<Intelligence>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BudgetBasis {
    pub ram: Basis,
    pub vram: Basis,
    pub disk: Basis,
    pub storage: Basis,
    pub llama_cpp: Basis,
    /// Production context and sequences (they size the KV cache).
    pub kv: Basis,
    /// Age of the executor report used, if any.
    pub facts_age_seconds: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Budget {
    pub ram_gib: f64,
    pub vram_gib: f64,
    pub disk_free_gib: f64,
    #[serde(default)]
    pub basis: BudgetBasis,
}

/// The host as the planner saw it.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Capacity {
    pub ram_total_gib: Option<f64>,
    pub ram_available_gib: f64,
    /// RAM the incumbent frees when it stops (anonymous memory; its page
    /// cache already counts as available).
    pub current_resident_gib: f64,
    pub cgroup_cap_gib: Option<f64>,
    pub disk_free_gib: f64,
    pub storage: StorageClass,
    pub gpu: bool,
    pub vram_total_gib: f64,
    /// Free VRAM plus what the incumbent holds.
    pub vram_available_gib: Option<f64>,
    pub vram_reserve_gib: f64,
    pub pcie_gbps: Option<f64>,
    pub cpu_model: Option<String>,
    pub cpu_threads: Option<u32>,
    /// 5-minute load average (1-minute when that is all there is).
    pub cpu_load: Option<f64>,
    /// CPU architecture (`aarch64`, `x86_64`).
    pub arch: String,
    /// The incumbent's file-backed resident set (its mmap'd weights in page
    /// cache): counted in MemAvailable, but evicting it slows the server.
    pub current_file_gib: f64,
    pub llama_cpp_build: Option<u32>,
    pub known_architectures: BTreeMap<String, bool>,
    pub served_generation_tps: Option<f64>,
    pub served_prompt_tps: Option<f64>,
    /// What the unit reported serving (overrides a stale `current_model`).
    pub served_models: Vec<String>,
    /// Production context, sequences and KV cache types.
    pub ctx_size: u32,
    pub parallel: u32,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    /// Model files already on the host (from the executor's report).
    #[serde(skip)]
    pub stored: Vec<StoredModel>,
    pub basis: BudgetBasis,
}

/// How Gail should route to this endpoint as it serves now. Speed affects
/// routing only, never the desired model.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RoutingHint {
    /// False only when the *measured* generation speed (with the tuned
    /// arguments) is below `policy.unusable_below_tokens_per_second`.
    pub usable: bool,
    /// Relative share for family-alias routing, 0..1.
    pub weight_hint: f64,
    /// Long prompts may go here (prompt speed at or above
    /// `policy.slow_prompt_tokens_per_second`, or unknown).
    pub prefill_heavy_ok: bool,
    pub generation_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub basis: SpeedBasis,
    pub reason: String,
}

/// One row of the cross-family comparison.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CandidateScore {
    /// `current`, `pick` (this endpoint's family) or `challenger`.
    pub role: String,
    pub family: String,
    pub model_id: String,
    pub alias: String,
    pub quant: Option<String>,
    pub fits: bool,
    pub intelligence: Option<Intelligence>,
    pub generation_tps: Option<f64>,
    /// Generation speed against `policy.target_tokens_per_second`, 0..1.
    pub performance: Option<f64>,
    /// `(1 - w) * intelligence + w * performance`; unknown without an
    /// intelligence score.
    pub combined: Option<f64>,
    /// How much the world uses the row's family, summed over all its
    /// versions and sizes (a new release is never judged by its own count).
    pub family_downloads: Option<FamilyDownloads>,
    pub note: String,
}

/// A family's download totals in a comparison row.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FamilyDownloads {
    pub rank: u32,
    pub hf_downloads_30d: u64,
    pub ollama_pulls: u64,
    pub licence: Option<String>,
    pub eligible: bool,
}

impl From<&VendorFamily> for FamilyDownloads {
    fn from(family: &VendorFamily) -> Self {
        Self {
            rank: family.rank,
            hf_downloads_30d: family.hf_downloads_30d,
            ollama_pulls: family.ollama_pulls,
            licence: family.licence.clone(),
            eligible: family.eligible,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ActionItem {
    /// `llama_cpp_upgrade`, `llama_cpp_unknown`, `facts_missing` or
    /// `current_model_unknown`.
    pub kind: String,
    pub detail: String,
    /// `llama_cpp_upgrade`: what the build scheduler needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildRequest>,
}

/// A llama.cpp artefact a host needs, for the build scheduler (swarmhpc).
/// The rotator never builds. The rule: build natively on an estate host only
/// where the build fits beside the host's running server (`native_builders`,
/// `fits_now`), otherwise schedule it elsewhere by spare capacity (an x86_64
/// to aarch64 cross-compile for aarch64 targets); never on `never_on`; never
/// pinned to one builder.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BuildRequest {
    /// `centriq2400`, `neoverse-n1-cuda`, `broadwell-cuda`, ...
    pub target: String,
    /// CPU architecture the artefact runs on (`aarch64`, `x86_64`).
    pub arch: String,
    pub cuda: bool,
    /// Minimum llama.cpp build (`13141` = b13141).
    pub min_build: Option<u32>,
    /// GGUF architecture that needs it (`qwen4exp`).
    pub architecture: Option<String>,
    /// Estimated cores (parallel compile jobs) and the peak RAM at that
    /// many jobs.
    pub est_cores: u32,
    pub est_peak_ram_gib: f64,
    /// Peak RAM at one job (the least any builder needs), and per extra job.
    pub min_ram_gib: f64,
    pub ram_per_job_gib: f64,
    /// Hosts waiting for this artefact (the plan-level list merges them).
    pub hosts: Vec<String>,
    /// How to build it on a builder of another architecture, if possible.
    pub cross_compile: Option<String>,
    /// Estate hosts of the same architecture that may build it natively,
    /// with whether it fits beside their running server now. Candidates, not
    /// a pin: the scheduler picks by spare capacity.
    pub native_builders: Vec<NativeBuilder>,
    /// Hosts that must never build it.
    pub never_on: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct NativeBuilder {
    pub host: String,
    /// MemAvailable minus the running server's page cache and the headroom.
    pub spare_ram_gib: f64,
    pub cores: Option<u32>,
    /// Cores minus the 5-minute load average (unknown without fresh facts).
    pub spare_cores: Option<u32>,
    /// In the trading advisor pool (or its role is unset).
    pub advisor: bool,
    /// Parallel jobs that fit in both the spare RAM and the spare cores (0:
    /// does not fit now). Never all cores by default.
    pub jobs: u32,
    pub fits_now: bool,
    pub basis: Basis,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HostPlan {
    pub host: String,
    pub profile: Option<String>,
    pub family: String,
    pub tier: String,
    pub unique_tier: bool,
    pub allow_unique_tier_swap: bool,
    pub action: PlanAction,
    pub reason: String,
    pub current_model: Option<String>,
    pub current_generation: Option<Generation>,
    pub desired: Option<DesiredModel>,
    pub budget: Budget,
    /// Short notes on what was considered and rejected.
    pub considered: Vec<String>,
    #[serde(default)]
    pub capacity: Option<Capacity>,
    /// Work an operator must do before the plan can complete.
    #[serde(default)]
    pub action_items: Vec<ActionItem>,
    /// Set when the desired model cannot run on the host yet
    /// (`llama_cpp`); the executor refuses until it is resolved.
    #[serde(default)]
    pub blocked_by: Option<String>,
    #[serde(default)]
    pub routing: Option<RoutingHint>,
    #[serde(default)]
    pub comparison: Vec<CandidateScore>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RotationPlan {
    pub schema: String,
    /// Content hash of the desired state (stable across re-plans that
    /// change nothing).
    pub plan_id: String,
    pub generated_at: String,
    pub mode: RotationMode,
    pub catalog_fetched_at: Option<String>,
    /// Newest runnable release per family.
    pub latest: BTreeMap<String, String>,
    pub hosts: Vec<HostPlan>,
    #[serde(default)]
    pub notes: Vec<String>,
    /// The most used families on ollama.com and the Hub (challenger
    /// nomination, licence flags for the owner).
    #[serde(default)]
    pub vendors: Vec<VendorFamily>,
    #[serde(default)]
    pub vendors_fetched_at: Option<String>,
    /// The ranking is older than `vendor_discovery.stale_after_days` (the
    /// daily refresh keeps failing): its nominations are still re-checked
    /// against the configuration, but the counts are old.
    #[serde(default)]
    pub vendors_stale: bool,
    /// llama.cpp artefacts hosts are waiting for, one per target, for the
    /// build scheduler.
    #[serde(default)]
    pub builds: Vec<BuildRequest>,
}

impl RotationPlan {
    pub fn host(&self, host: &str) -> Option<&HostPlan> {
        self.hosts
            .iter()
            .find(|entry| entry.host.eq_ignore_ascii_case(host))
    }
}

/// A measured resident set and the KV shape it ran with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredFootprint {
    pub ram_gib: f64,
    pub vram_gib: f64,
    /// `(ctx, parallel)` of a canary (f16 KV); `None` for the production
    /// unit, whose footprint already holds the production KV cache.
    pub canary_shape: Option<(u32, u32)>,
}

/// What the executors have measured, gathered from their status reports.
#[derive(Clone, Debug, Default)]
pub struct Observations {
    pub now_unix: u64,
    /// Latest host facts per host (lower-case).
    pub facts: BTreeMap<String, HostFacts>,
    /// Largest measured resident total (RAM + VRAM) per (repo, quant).
    pub measured: BTreeMap<(String, String), f64>,
    /// Measured footprint per (host, repo, quant) on that host.
    pub measured_on_host: BTreeMap<(String, String, String), MeasuredFootprint>,
    /// Own-eval score sum and sample count per model alias (lower-case).
    pub evals: BTreeMap<String, (f64, u32)>,
    pub failures: BTreeMap<String, Vec<FailedCandidate>>,
    /// Which families the world uses (ollama.com and Hub downloads).
    pub vendors: Option<VendorReport>,
}

fn key(repo: &str, quant: &str) -> (String, String) {
    (repo.to_ascii_lowercase(), quant.to_ascii_uppercase())
}

impl Observations {
    pub fn new(now_unix: u64) -> Self {
        Self {
            now_unix,
            ..Self::default()
        }
    }

    /// Record a measured resident total for (repo, quant): the largest wins.
    pub fn add_measured(&mut self, repo: &str, quant: &str, resident_gib: f64) {
        if resident_gib.is_finite() && resident_gib > 0.0 {
            let slot = self.measured.entry(key(repo, quant)).or_insert(0.0);
            *slot = slot.max(resident_gib);
        }
    }

    pub fn add_eval(&mut self, eval: &EvalSummary) {
        if eval.comparable() && !eval.alias.is_empty() {
            let slot = self
                .evals
                .entry(eval.alias.to_ascii_lowercase())
                .or_insert((0.0, 0));
            slot.0 += eval.score;
            slot.1 += 1;
        }
    }

    /// Build from host status reports.
    pub fn from_statuses<'a>(
        statuses: impl IntoIterator<Item = &'a HostStatus>,
        now_unix: u64,
    ) -> Self {
        let mut observations = Self::new(now_unix);
        for status in statuses {
            let host = status.host.to_ascii_lowercase();
            if let Some(facts) = &status.facts {
                observations.facts.insert(host.clone(), facts.clone());
            }
            if let Some(eval) = &status.incumbent_eval {
                observations.add_eval(eval);
            }
            if !status.failed_candidates.is_empty() {
                observations
                    .failures
                    .insert(host.clone(), status.failed_candidates.clone());
            }
            let (Some(repo), Some(quant)) = (&status.desired_repo, &status.desired_quant) else {
                continue;
            };
            if let Some(canary) = &status.canary {
                if let Some(eval) = &canary.eval {
                    observations.add_eval(eval);
                }
                // A CPU-only canary (VRAM held by production) says nothing
                // about the planned placement.
                if canary.passed && !canary.cpu_only {
                    let ram = canary.resident_gib.unwrap_or(0.0);
                    let vram = canary.vram_gib.unwrap_or(0.0);
                    // With --no-mmap the canary holds every weight: valid on
                    // any host. With mmap it shows only what was touched, so
                    // it stands for this host alone.
                    if !canary.mmap {
                        observations.add_measured(repo, quant, ram + vram);
                    }
                    if ram > 0.0 {
                        observations.measured_on_host.insert(
                            (
                                host.clone(),
                                repo.to_ascii_lowercase(),
                                quant.to_ascii_uppercase(),
                            ),
                            MeasuredFootprint {
                                ram_gib: ram,
                                vram_gib: vram,
                                canary_shape: Some((
                                    canary.ctx_size.unwrap_or(4096),
                                    canary.parallel.unwrap_or(1),
                                )),
                            },
                        );
                    }
                }
            }
            // The production unit serving the desired model: its live
            // footprint on this host.
            let serving_desired = status.desired_alias.as_ref().is_some_and(|alias| {
                status
                    .served_models
                    .iter()
                    .any(|served| served.eq_ignore_ascii_case(alias))
            });
            if serving_desired
                && let Some(current) = status
                    .facts
                    .as_ref()
                    .and_then(|facts| facts.current.as_ref())
                && let Some(ram) = current.rss_gib.filter(|ram| *ram > 0.0)
            {
                let vram = current.vram_gib.unwrap_or(0.0);
                observations.measured_on_host.insert(
                    (host, repo.to_ascii_lowercase(), quant.to_ascii_uppercase()),
                    MeasuredFootprint {
                        ram_gib: ram,
                        vram_gib: vram,
                        canary_shape: None,
                    },
                );
            }
        }
        observations
    }

    fn fresh_facts(&self, host: &str, max_age: u64) -> Option<&HostFacts> {
        self.facts
            .get(&host.to_ascii_lowercase())
            .filter(|facts| facts.age_seconds(self.now_unix) <= max_age)
    }

    fn eval_for(&self, alias: &str) -> Option<Intelligence> {
        self.evals
            .get(&alias.to_ascii_lowercase())
            .filter(|(_, samples)| *samples > 0)
            .map(|(sum, samples)| Intelligence {
                score: (sum / *samples as f64 * 1000.0).round() / 1000.0,
                source: IntelligenceSource::OwnEval,
                samples: *samples,
            })
    }
}

/// Round down to half a GiB, so small fluctuations in measured free memory
/// do not churn the plan.
fn floor_half(value: f64) -> f64 {
    ((value * 2.0).floor() / 2.0).max(0.0)
}

/// The host's capacities: fresh executor facts where available, the
/// configuration otherwise, each labelled.
pub fn capacity_for(
    config: &ModelRotationConfig,
    endpoint: &RotationEndpointConfig,
    observations: &Observations,
) -> Capacity {
    let facts = observations.fresh_facts(&endpoint.host, config.policy.facts_max_age_seconds);
    let mut basis = BudgetBasis {
        facts_age_seconds: facts.map(|facts| facts.age_seconds(observations.now_unix)),
        ..BudgetBasis::default()
    };
    let current = facts.and_then(|facts| facts.current.as_ref());
    let (ram_available, current_resident) = match facts.and_then(|facts| facts.mem_available_gib) {
        Some(available) => {
            basis.ram = Basis::Measured;
            // Only a running unit releases memory. With no unit (no MainPID
            // at gathering) MemAvailable already holds everything, and the
            // configured figure would be counted twice.
            let released = current
                .and_then(|current| current.rss_anon_gib.or(current.rss_gib))
                .unwrap_or(0.0);
            (available, released)
        }
        None => {
            basis.ram = Basis::Config;
            (endpoint.ram_available_gib, endpoint.current_resident_gib)
        }
    };
    let disk_free = match facts.and_then(|facts| facts.disk_free_gib) {
        Some(free) => {
            basis.disk = Basis::Measured;
            free
        }
        None => {
            basis.disk = Basis::Config;
            endpoint.disk_free_gib
        }
    };
    let measured_storage = facts
        .map(|facts| facts.storage.class)
        .filter(|class| *class != StorageClass::Unknown);
    let storage = match measured_storage {
        Some(class) => {
            basis.storage = Basis::Measured;
            class
        }
        None if endpoint.storage != StorageClass::Unknown => {
            basis.storage = Basis::Config;
            endpoint.storage
        }
        None => StorageClass::Unknown,
    };
    let gpu_facts = facts.filter(|facts| !facts.gpus.is_empty());
    let gpu = endpoint.gpu || gpu_facts.is_some();
    let (vram_total, vram_available) = match gpu_facts {
        Some(facts) => {
            basis.vram = Basis::Measured;
            let held = current.and_then(|current| current.vram_gib).unwrap_or(0.0);
            (
                facts.vram_total_gib().unwrap_or(0.0),
                facts.vram_free_gib().map(|free| free + held),
            )
        }
        None => {
            basis.vram = if gpu {
                Basis::Config
            } else {
                Basis::Conservative
            };
            (endpoint.vram_gib, None)
        }
    };
    let llama_build = match facts.and_then(|facts| facts.llama_cpp.build) {
        Some(build) => {
            basis.llama_cpp = Basis::Measured;
            Some(build)
        }
        None => endpoint
            .llama_cpp_build
            .inspect(|_| basis.llama_cpp = Basis::Config),
    };
    let serve = facts
        .and_then(|facts| facts.serve.clone())
        .unwrap_or_default();
    basis.kv = if serve.ctx_size.is_some() {
        Basis::Measured
    } else if endpoint.ctx_size.is_some() {
        Basis::Config
    } else {
        Basis::Conservative
    };
    Capacity {
        ram_total_gib: facts
            .and_then(|facts| facts.mem_total_gib)
            .or((endpoint.ram_total_gib > 0.0).then_some(endpoint.ram_total_gib)),
        ram_available_gib: ram_available,
        current_resident_gib: current_resident,
        cgroup_cap_gib: facts
            .and_then(|facts| facts.cgroup.as_ref())
            .and_then(|cgroup| cgroup.cap_gib()),
        disk_free_gib: disk_free,
        storage,
        gpu,
        vram_total_gib: vram_total,
        vram_available_gib: vram_available,
        vram_reserve_gib: endpoint.vram_reserve_gib.unwrap_or(0.5).max(0.0),
        pcie_gbps: facts.and_then(HostFacts::pcie_gbps).or(endpoint.pcie_gbps),
        cpu_model: facts.and_then(|facts| facts.cpu.model.clone()),
        cpu_threads: facts.and_then(|facts| facts.cpu.logical_cpus),
        cpu_load: facts
            .and_then(|facts| facts.cpu.load_5m.or(facts.cpu.load_1m))
            .filter(|load| load.is_finite() && *load >= 0.0),
        arch: facts
            .map(|facts| facts.cpu.arch.clone())
            .filter(|arch| !arch.is_empty())
            .unwrap_or_else(|| endpoint.arch.clone()),
        current_file_gib: current
            .and_then(|current| current.rss_file_gib)
            .unwrap_or(0.0)
            .max(0.0),
        llama_cpp_build: llama_build,
        known_architectures: facts
            .map(|facts| facts.llama_cpp.architectures.clone())
            .unwrap_or_default(),
        served_generation_tps: current.and_then(|current| current.generation_tps),
        served_prompt_tps: current.and_then(|current| current.prompt_tps),
        served_models: current
            .map(|current| current.models.clone())
            .unwrap_or_default(),
        ctx_size: serve
            .ctx_size
            .or(endpoint.ctx_size)
            .unwrap_or(config.tiering.default_ctx_size)
            .max(1),
        parallel: serve
            .parallel
            .or(endpoint.parallel)
            .unwrap_or(config.tiering.default_parallel)
            .max(1),
        cache_type_k: serve.cache_type_k,
        cache_type_v: serve.cache_type_v,
        stored: facts.map(|facts| facts.stored.clone()).unwrap_or_default(),
        basis,
    }
}

/// The budget a model must fit: measured or configured availability, capped
/// by explicit budgets and by the unit's cgroup limit.
pub fn budget_from(
    config: &ModelRotationConfig,
    endpoint: &RotationEndpointConfig,
    capacity: &Capacity,
) -> Budget {
    let derived =
        capacity.ram_available_gib + capacity.current_resident_gib - config.memory_headroom_gib;
    // Without a configured cap, never more than installed memory less the
    // headroom, nor than the policy's ceiling (reports cannot raise it).
    let sane = capacity
        .ram_total_gib
        .map(|total| total - config.memory_headroom_gib)
        .unwrap_or(f64::MAX)
        .min(config.policy.max_ram_budget_gib);
    let mut ram = match endpoint.ram_budget_gib {
        // A configured budget is a cap; measured availability may tighten it.
        Some(cap) if capacity.basis.ram == Basis::Measured => cap.min(derived),
        Some(cap) => cap,
        None => derived.min(sane),
    };
    if let Some(cgroup) = capacity.cgroup_cap_gib {
        ram = ram.min(cgroup - 0.25);
    }
    let vram = if capacity.gpu {
        let available = capacity
            .vram_available_gib
            .unwrap_or(capacity.vram_total_gib)
            - capacity.vram_reserve_gib;
        match endpoint.vram_budget_gib {
            Some(cap) => cap.min(available),
            None => available,
        }
    } else {
        0.0
    };
    Budget {
        ram_gib: floor_half(ram),
        vram_gib: floor_half(vram),
        disk_free_gib: floor_half(capacity.disk_free_gib),
        basis: capacity.basis.clone(),
    }
}

/// Configured-capacity budget (no executor facts).
pub fn budget_for(config: &ModelRotationConfig, endpoint: &RotationEndpointConfig) -> Budget {
    let capacity = capacity_for(config, endpoint, &Observations::default());
    budget_from(config, endpoint, &capacity)
}

fn arch_of(endpoint: &RotationEndpointConfig, capacity: &Capacity) -> String {
    if !endpoint.arch.trim().is_empty() {
        return endpoint.arch.clone();
    }
    let model = capacity
        .cpu_model
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if model.contains("xeon") || model.contains("intel") || model.contains("amd") {
        "x86_64".to_string()
    } else {
        "aarch64".to_string()
    }
}

/// Bandwidths, throughputs and calibration for the speed model.
pub fn resources_for(
    config: &ModelRotationConfig,
    endpoint: &RotationEndpointConfig,
    capacity: &Capacity,
    budget: &Budget,
    observations: &Observations,
) -> HostResources {
    let arch = arch_of(endpoint, capacity);
    let facts = observations.fresh_facts(&endpoint.host, config.policy.facts_max_age_seconds);
    let gpu_name = facts
        .and_then(|facts| facts.gpus.first())
        .map(|gpu| gpu.name.clone())
        .unwrap_or_default();
    let mut resources = HostResources {
        ram_budget_gib: budget.ram_gib,
        vram_budget_gib: budget.vram_gib,
        vram_reserve_gib: capacity.vram_reserve_gib,
        gpu: capacity.gpu,
        storage: capacity.storage,
        kv_cache_gib: config.kv_cache_gib,
        cpu_bandwidth_gbps: endpoint
            .memory_bandwidth_gbps
            .unwrap_or_else(|| tiering::cpu_bandwidth_for(&arch)),
        vram_bandwidth_gbps: endpoint
            .vram_bandwidth_gbps
            .unwrap_or_else(|| tiering::vram_bandwidth_for(&gpu_name)),
        pcie_gbps: capacity.pcie_gbps.unwrap_or(12.0),
        cpu_gflops: endpoint
            .cpu_gflops
            .unwrap_or_else(|| tiering::cpu_gflops_for(&arch, capacity.cpu_threads)),
        gpu_tflops: endpoint
            .gpu_tflops
            .unwrap_or_else(|| tiering::gpu_tflops_for(&gpu_name)),
        fit_args: capacity
            .llama_cpp_build
            .is_some_and(|build| build >= config.llama_cpp.fit_min_build),
        generation_calibration: 1.0,
        prompt_calibration: 1.0,
    };
    // Calibrate against the incumbent's measured speed only when it is a
    // dense model running from RAM (what the CPU-side estimates are least
    // sure of). A GPU-offloaded incumbent keeps host copies and buffers
    // resident that it never reads per token, and a MoE incumbent reads
    // only its active share: either would inflate the calibration.
    if let Some(current) = facts.and_then(|facts| facts.current.as_ref()) {
        let ram = current.rss_gib.unwrap_or(0.0);
        let vram = current.vram_gib.unwrap_or(0.0);
        let (params, active) = endpoint
            .current_model
            .as_deref()
            .map(parse_parameter_counts)
            .unwrap_or((None, None));
        if ram > 0.5 && vram < 0.5 && active.is_none() {
            let (generation, prompt) =
                tiering::dense_speed(ram, vram, params, &resources, &config.tiering);
            if let Some(measured) = current.generation_tps.filter(|_| generation > 0.0) {
                resources.generation_calibration = (measured / generation).clamp(0.05, 3.0);
            }
            if let Some(measured) = current.prompt_tps.filter(|_| prompt > 0.0) {
                resources.prompt_calibration = (measured / prompt).clamp(0.05, 3.0);
            }
        }
    }
    resources
}

/// How a quant would sit on this endpoint.
struct QuantFit {
    estimate: ResidentEstimate,
    args: Vec<String>,
    placement: Option<Placement>,
    speed: SpeedEstimate,
    notes: Vec<String>,
}

/// Everything the fit of one quant depends on.
struct FitContext<'a> {
    config: &'a ModelRotationConfig,
    observations: &'a Observations,
    host: &'a str,
    budget: &'a Budget,
    resources: &'a HostResources,
    capacity: &'a Capacity,
}

/// Bytes of `quant` already on the host (complete or partial downloads), so
/// a deferred candidate does not count against itself.
pub fn stored_bytes(
    stored: &[StoredModel],
    repo: &str,
    revision: Option<&str>,
    quant: &GgufQuant,
) -> u64 {
    let revision = revision.unwrap_or("main");
    stored
        .iter()
        .filter(|model| model.repo.eq_ignore_ascii_case(repo) && model.revision == revision)
        .map(|model| {
            quant
                .files
                .iter()
                .map(|file| {
                    model
                        .files
                        .get(&file.name)
                        .copied()
                        .unwrap_or(0)
                        .min(file.size)
                })
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0)
}

/// KV cache (and recurrent state) for the production shape, GiB: from the
/// GGUF geometry when known, else the configured allowance.
fn kv_gib(config: &ModelRotationConfig, capacity: &Capacity, geometry: Option<&KvGeometry>) -> f64 {
    match geometry {
        Some(geometry) => round_up1(
            geometry.bytes(
                capacity.ctx_size,
                capacity.parallel,
                cache_type_bytes(capacity.cache_type_k.as_deref()),
                cache_type_bytes(capacity.cache_type_v.as_deref()),
            ) / super::GIB,
        ),
        None => config.kv_cache_gib,
    }
}

fn round_up1(value: f64) -> f64 {
    (value * 10.0).ceil() / 10.0
}

fn fit_quant(
    context: &FitContext<'_>,
    model: &CatalogModel,
    repo: &str,
    revision: Option<&str>,
    quant: &GgufQuant,
) -> std::result::Result<QuantFit, String> {
    let FitContext {
        config,
        observations,
        host,
        budget,
        resources,
        capacity,
    } = context;
    let already = stored_bytes(&capacity.stored, repo, revision, quant);
    let disk_need =
        bytes_to_gib(quant.total_bytes.saturating_sub(already)) + config.disk_margin_gib;
    if disk_need > budget.disk_free_gib {
        return Err(format!(
            "{} needs {disk_need:.1} GiB disk incl. margin{}, {:.1} GiB free",
            quant.quant,
            if already > 0 {
                format!(" ({:.1} GiB already downloaded)", bytes_to_gib(already))
            } else {
                String::new()
            },
            budget.disk_free_gib
        ));
    }
    let geometry = quant
        .tensors
        .as_ref()
        .and_then(|classes: &TensorClasses| classes.kv.as_ref());
    let kv = kv_gib(config, capacity, geometry);
    let with_kv = HostResources {
        kv_cache_gib: kv,
        ..(*resources).clone()
    };
    let resources = &with_kv;
    let on_host = observations
        .measured_on_host
        .get(&(
            host.to_ascii_lowercase(),
            repo.to_ascii_lowercase(),
            quant.quant.to_ascii_uppercase(),
        ))
        .copied();
    if let Some(classes) = &quant.tensors {
        if let Some(measured) = on_host {
            // Measured here: the fit decision is the measurement; the tier
            // model still chooses the arguments and estimates speed.
            let relaxed = HostResources {
                ram_budget_gib: f64::MAX,
                ..(*resources).clone()
            };
            let tier = tiering::fit(
                classes,
                quant.total_bytes,
                model.params_b,
                &relaxed,
                &config.tiering,
            )?;
            // A canary ran with a small context and f16 KV: add what the
            // production context needs beyond it, where the KV lives.
            let kv_extra = match (measured.canary_shape, geometry) {
                (Some((ctx, parallel)), Some(geometry)) => {
                    (kv - geometry.bytes(ctx, parallel, 2.0, 2.0) / super::GIB).max(0.0)
                }
                (Some(_), None) => kv,
                (None, _) => 0.0,
            };
            let (measured_ram, vram) = if tier.placement.gpu_dense {
                (measured.ram_gib, measured.vram_gib + kv_extra)
            } else {
                (measured.ram_gib + kv_extra, measured.vram_gib)
            };
            // Storage that does not page well must eventually hold every
            // byte the model touches, more than a short run shows.
            let ram = if resources.storage.pages_well() {
                measured_ram
            } else {
                measured_ram.max(tier.placement.ram_resident_gib)
            };
            if ram > budget.ram_gib || vram > budget.vram_gib + 0.5 {
                return Err(format!(
                    "{} measured {ram:.1} GiB RAM + {vram:.1} GiB VRAM here, budget {:.1} + {:.1} GiB",
                    quant.quant, budget.ram_gib, budget.vram_gib
                ));
            }
            return Ok(QuantFit {
                estimate: ResidentEstimate {
                    basis: EstimateBasis::Measured,
                    weights_gib: round1(bytes_to_gib(classes.total_bytes())),
                    kv_cache_gib: kv,
                    ram_gib: round1(ram),
                    vram_gib: round1(vram),
                    paged_from_disk_gib: tier.placement.paged_from_disk_gib,
                },
                args: tier.args,
                placement: Some(tier.placement),
                speed: tier.speed,
                notes: tier.notes,
            });
        }
        let tier = tiering::fit(
            classes,
            quant.total_bytes,
            model.params_b,
            resources,
            &config.tiering,
        )
        .map_err(|reason| format!("{} {reason}", quant.quant))?;
        return Ok(QuantFit {
            estimate: ResidentEstimate {
                basis: EstimateBasis::TensorModel,
                weights_gib: round1(bytes_to_gib(classes.total_bytes())),
                kv_cache_gib: kv,
                ram_gib: tier.placement.ram_resident_gib,
                vram_gib: tier.placement.vram_gib,
                paged_from_disk_gib: tier.placement.paged_from_disk_gib,
            },
            args: tier.args,
            placement: Some(tier.placement),
            speed: tier.speed,
            notes: tier.notes,
        });
    }
    // No tensor classes: a measured total, else the whole file.
    let (basis, weights) = match observations
        .measured
        .get(&key(repo, &quant.quant))
        .copied()
        .or_else(|| config.measured_resident_gib(repo, &quant.quant))
    {
        Some(value) => (EstimateBasis::Measured, value),
        None => (EstimateBasis::Conservative, bytes_to_gib(quant.total_bytes)),
    };
    let speed_of = |ram: f64, vram: f64| {
        tiering::whole_file_speed(
            weights,
            model.params_b,
            model.active_params_b,
            ram,
            vram,
            resources,
            &config.tiering,
        )
    };
    if !resources.gpu || budget.vram_gib <= 1.0 {
        let need = weights + kv;
        if need > budget.ram_gib {
            return Err(format!(
                "{} needs {need:.1} GiB RAM ({basis:?}), budget {:.1} GiB",
                quant.quant, budget.ram_gib
            ));
        }
        return Ok(QuantFit {
            estimate: ResidentEstimate {
                basis,
                weights_gib: round1(weights),
                kv_cache_gib: kv,
                ram_gib: round1(need),
                vram_gib: 0.0,
                paged_from_disk_gib: 0.0,
            },
            args: Vec::new(),
            placement: None,
            speed: speed_of(weights, 0.0),
            notes: Vec::new(),
        });
    }
    // GPU host: attention, shared tensors and KV on the GPU; the experts of
    // the first N layers on the CPU (`--n-cpu-moe N`). Without tensor
    // classes the estimate assumes weight is spread evenly over the layers.
    let vram_for_weights = (budget.vram_gib - kv - 0.5).max(0.0);
    let total = weights + kv;
    if total > budget.ram_gib + budget.vram_gib {
        return Err(format!(
            "{} needs {total:.1} GiB RAM+VRAM ({basis:?}), budget {:.1}+{:.1} GiB",
            quant.quant, budget.ram_gib, budget.vram_gib
        ));
    }
    let ram_need = (weights - vram_for_weights).max(0.0);
    if ram_need > budget.ram_gib {
        return Err(format!(
            "{} leaves {ram_need:.1} GiB of weights for RAM, budget {:.1} GiB",
            quant.quant, budget.ram_gib
        ));
    }
    let args = match model.num_layers {
        Some(layers) if layers > 0 && weights > 0.0 => {
            let fraction = (ram_need / weights).clamp(0.0, 1.0);
            let cpu_layers = (fraction * layers as f64).ceil() as u32;
            let mut args = vec!["-ngl".to_string(), "999".to_string()];
            if cpu_layers > 0 {
                args.extend([
                    "--n-cpu-moe".to_string(),
                    cpu_layers.min(layers).to_string(),
                ]);
            }
            args
        }
        _ => vec![
            "-ngl".to_string(),
            "999".to_string(),
            "--cpu-moe".to_string(),
        ],
    };
    let vram = (weights - ram_need) + kv;
    Ok(QuantFit {
        estimate: ResidentEstimate {
            basis,
            weights_gib: round1(weights),
            kv_cache_gib: kv,
            ram_gib: round1(ram_need),
            vram_gib: round1(vram),
            paged_from_disk_gib: 0.0,
        },
        args,
        placement: None,
        speed: speed_of(ram_need, vram),
        notes: Vec::new(),
    })
}

/// The newest-generation pick of one family for one endpoint.
struct FamilyPick {
    desired: Option<DesiredModel>,
    considered: Vec<String>,
    reason: String,
    /// The endpoint already serves this family's newest runnable generation.
    up_to_date: bool,
}

fn intelligence_of(
    config: &ModelRotationConfig,
    observations: &Observations,
    model: &CatalogModel,
) -> Option<Intelligence> {
    observations.eval_for(&model.alias).or_else(|| {
        model
            .public_score(&config.policy)
            .map(|score| Intelligence {
                score,
                source: IntelligenceSource::Public,
                samples: 1,
            })
    })
}

fn pick_in_family(
    context: &FitContext<'_>,
    family: &RotationFamilyConfig,
    family_catalog: &FamilyCatalog,
    endpoint: &RotationEndpointConfig,
    current_generation: Option<Generation>,
) -> FamilyPick {
    let config = context.config;
    let observations = context.observations;
    let mut pick = FamilyPick {
        desired: None,
        considered: Vec::new(),
        reason: String::new(),
        up_to_date: false,
    };
    let runnable: Vec<&CatalogModel> = family_catalog
        .models
        .iter()
        .filter(|model| model.gguf.is_some() && model.generation.is_some())
        .collect();
    let Some(newest_generation) = runnable.first().and_then(|model| model.generation) else {
        pick.reason = format!("catalog has no runnable {} release", family.name);
        return pick;
    };
    if let (Some(current), Some(current_alias)) =
        (current_generation, endpoint.current_model.as_deref())
        && current >= newest_generation
    {
        pick.up_to_date = true;
        pick.reason = format!(
            "already on generation {current} ({current_alias}); newest runnable is {newest_generation}"
        );
        return pick;
    }
    let mut generations: Vec<Generation> = Vec::new();
    for model in &runnable {
        if let Some(generation) = model.generation
            && !generations.contains(&generation)
        {
            generations.push(generation);
        }
    }
    if !family.generation_fallback {
        generations.truncate(1);
    }
    let current_params = endpoint
        .current_model
        .as_deref()
        .and_then(|model| parse_parameter_counts(model).0);
    let current_eval = endpoint
        .current_model
        .as_deref()
        .and_then(|model| observations.eval_for(model));
    let failures = observations
        .failures
        .get(&endpoint.host.to_ascii_lowercase())
        .cloned()
        .unwrap_or_default();
    for generation in generations {
        if current_generation.is_some_and(|current| current >= generation) {
            break;
        }
        // Largest model of the generation first: a bigger model at a
        // smaller quant beats a smaller model, within the quant list.
        for model in runnable
            .iter()
            .filter(|model| model.generation == Some(generation))
        {
            let gguf = model.gguf.as_ref().expect("runnable has gguf");
            let intelligence = intelligence_of(config, observations, model);
            if config.policy.prevent_downsize
                && let (Some(current), Some(candidate)) = (current_params, model.params_b)
                && candidate < current
            {
                let proven = matches!(
                    (&intelligence, &current_eval),
                    (Some(new), Some(old))
                        if new.source == IntelligenceSource::OwnEval && new.score >= old.score
                );
                if !proven {
                    pick.considered.push(format!(
                        "{}: {candidate}B is smaller than the incumbent's {current}B (no eval shows it at least as good)",
                        model.id
                    ));
                    continue;
                }
            }
            for preferred in &family.preferred_quants {
                let Some(quant) = gguf
                    .quants
                    .iter()
                    .find(|quant| quant.quant.eq_ignore_ascii_case(preferred))
                else {
                    continue;
                };
                if let Some(failure) = failures.iter().find(|failure| {
                    failure.repo.eq_ignore_ascii_case(&gguf.repo)
                        && failure.quant.eq_ignore_ascii_case(&quant.quant)
                        && failure.revision == gguf.revision
                        && observations.now_unix.saturating_sub(failure.at_unix)
                            < config.policy.retry_failed_after_seconds
                }) {
                    pick.considered.push(format!(
                        "{} {}: failed here at this revision ({}: {}); waiting for a new revision or the retry interval",
                        model.id, quant.quant, failure.kind, failure.detail
                    ));
                    continue;
                }
                match fit_quant(context, model, &gguf.repo, gguf.revision.as_deref(), quant) {
                    Ok(fit) => {
                        pick.reason = format!(
                            "{} {} fits ({:.1} GiB RAM, {:.1} GiB VRAM{}, {:?} estimate); newer than {}",
                            model.id,
                            quant.quant,
                            fit.estimate.ram_gib,
                            fit.estimate.vram_gib,
                            if fit.estimate.paged_from_disk_gib > 0.0 {
                                format!(
                                    ", {:.1} GiB paged from disk",
                                    fit.estimate.paged_from_disk_gib
                                )
                            } else {
                                String::new()
                            },
                            fit.estimate.basis,
                            endpoint.current_model.as_deref().unwrap_or("nothing"),
                        );
                        pick.considered.extend(
                            fit.notes
                                .iter()
                                .map(|note| format!("{} {}: {note}", model.id, quant.quant)),
                        );
                        let gguf_architecture = gguf.gguf_architecture.clone().or_else(|| {
                            quant
                                .tensors
                                .as_ref()
                                .and_then(|tensors| tensors.architecture.clone())
                        });
                        let min_build = config.llama_cpp.min_build_for(
                            gguf_architecture
                                .as_deref()
                                .into_iter()
                                .chain(model.architecture.as_deref()),
                        );
                        pick.desired = Some(DesiredModel {
                            model_id: model.id.clone(),
                            alias: model.alias.clone(),
                            generation: model.generation,
                            repo: gguf.repo.clone(),
                            revision: gguf.revision.clone(),
                            quant: quant.quant.clone(),
                            files: quant.files.clone(),
                            total_bytes: quant.total_bytes,
                            architecture: model.architecture.clone(),
                            llama_cpp_pull: gguf.llama_cpp_pull,
                            estimate: fit.estimate,
                            extra_args: fit.args,
                            gguf_architecture,
                            min_llama_cpp_build: min_build,
                            params_b: model.params_b,
                            active_params_b: model.active_params_b,
                            placement: fit.placement,
                            speed: Some(fit.speed),
                            intelligence,
                        });
                        return pick;
                    }
                    Err(reason) => pick.considered.push(format!("{}: {reason}", model.id)),
                }
            }
        }
    }
    pick.reason = if family.generation_fallback {
        format!(
            "no {} release newer than {} fits this host; keeping it",
            family.name,
            endpoint.current_model.as_deref().unwrap_or("the incumbent")
        )
    } else {
        format!(
            "no release of generation {newest_generation} fits this host; keeping {}",
            endpoint.current_model.as_deref().unwrap_or("the incumbent")
        )
    };
    pick
}

fn performance_of(config: &ModelRotationConfig, generation_tps: Option<f64>) -> Option<f64> {
    generation_tps.map(|tps| (tps / config.policy.target_tokens_per_second).clamp(0.0, 1.0))
}

fn combined(
    config: &ModelRotationConfig,
    intelligence: Option<&Intelligence>,
    performance: Option<f64>,
) -> Option<f64> {
    let weight = config.policy.performance_weight;
    intelligence.map(|intelligence| {
        let value = (1.0 - weight) * intelligence.score + weight * performance.unwrap_or(0.0);
        (value * 1000.0).round() / 1000.0
    })
}

fn score_desired(
    config: &ModelRotationConfig,
    role: &str,
    family: &str,
    desired: &DesiredModel,
) -> CandidateScore {
    let generation_tps = desired.speed.as_ref().map(|speed| speed.generation_tps);
    let performance = performance_of(config, generation_tps);
    CandidateScore {
        role: role.to_string(),
        family: family.to_string(),
        model_id: desired.model_id.clone(),
        alias: desired.alias.clone(),
        quant: Some(desired.quant.clone()),
        fits: true,
        intelligence: desired.intelligence.clone(),
        generation_tps,
        performance,
        combined: combined(config, desired.intelligence.as_ref(), performance),
        family_downloads: None,
        note: String::new(),
    }
}

/// Routing for the endpoint as it serves now.
fn routing_hint(
    config: &ModelRotationConfig,
    capacity: &Capacity,
    serving_desired: Option<&DesiredModel>,
) -> RoutingHint {
    let policy = &config.policy;
    let (generation, prompt, basis) = match (capacity.served_generation_tps, serving_desired) {
        (Some(generation), _) => (
            Some(generation),
            capacity.served_prompt_tps,
            SpeedBasis::Measured,
        ),
        (None, Some(desired)) => (
            desired.speed.as_ref().map(|speed| speed.generation_tps),
            desired.speed.as_ref().map(|speed| speed.prompt_tps),
            desired
                .speed
                .as_ref()
                .map(|speed| speed.basis)
                .unwrap_or_default(),
        ),
        (None, None) => (None, capacity.served_prompt_tps, SpeedBasis::Estimated),
    };
    // Only a measurement marks an endpoint unusable; estimates never do.
    let usable = !(basis == SpeedBasis::Measured
        && generation.is_some_and(|tps| tps < policy.unusable_below_tokens_per_second));
    let prefill_heavy_ok = prompt.is_none_or(|tps| tps >= policy.slow_prompt_tokens_per_second);
    let weight_hint = if usable {
        generation
            .map(|tps| (tps / policy.target_tokens_per_second).clamp(0.1, 1.0))
            .unwrap_or(1.0)
    } else {
        0.0
    };
    let reason = match (usable, prefill_heavy_ok) {
        (false, _) => format!(
            "measured {:.2} tok/s is below the {:.2} tok/s routing floor: unusable for routing (not a rollback)",
            generation.unwrap_or(0.0),
            policy.unusable_below_tokens_per_second
        ),
        (true, false) => format!(
            "prompts at {:.0} tok/s: keep prefill-heavy work elsewhere",
            prompt.unwrap_or(0.0)
        ),
        (true, true) => "routable".to_string(),
    };
    RoutingHint {
        usable,
        weight_hint: (weight_hint * 100.0).round() / 100.0,
        prefill_heavy_ok,
        generation_tps: generation,
        prompt_tps: prompt,
        basis,
        reason,
    }
}

/// Plan every configured endpoint against the catalog.
pub fn plan(
    config: &ModelRotationConfig,
    catalog: Option<&Catalog>,
    observations: &Observations,
) -> RotationPlan {
    let mut latest = BTreeMap::new();
    if let Some(catalog) = catalog {
        for family in &catalog.families {
            if let Some(newest) = family.models.iter().find(|model| model.gguf.is_some()) {
                latest.insert(family.family.clone(), newest.id.clone());
            }
        }
    }
    let mut hosts = config
        .endpoints
        .iter()
        .map(|endpoint| plan_endpoint(config, catalog, observations, endpoint))
        .collect::<Vec<_>>();
    let builds = survey_builders(config, &mut hosts);
    // Fail closed: without every advisor role, no lease is granted.
    let missing_roles = config.advisor_roles_missing();
    for host in &mut hosts {
        if missing_roles
            .iter()
            .any(|missing| missing.eq_ignore_ascii_case(&host.host))
        {
            host.action_items.push(ActionItem {
                kind: "advisor_role_unset".to_string(),
                detail: format!(
                    "set model_rotation.endpoints[].advisor for {} (none, member or primary): until every endpoint has one, Gail grants no rotation lease, so no canary, swap or incumbent eval runs anywhere",
                    host.host
                ),
                build: None,
            });
        }
    }
    let mut hasher = Sha256::new();
    for host in &hosts {
        hasher.update(host.host.as_bytes());
        hasher.update([0]);
        if let Some(desired) = &host.desired {
            hasher.update(desired.repo.as_bytes());
            hasher.update(desired.revision.as_deref().unwrap_or("").as_bytes());
            hasher.update(desired.quant.as_bytes());
            hasher.update(desired.extra_args.join(" ").as_bytes());
        }
        hasher.update(host.blocked_by.as_deref().unwrap_or("").as_bytes());
        hasher.update([1]);
    }
    hasher.update(config.mode.as_str().as_bytes());
    let plan_id = hex::encode(&hasher.finalize()[..8]);
    let mut notes = vec![
        "policy: within a family the newest generation that fits is the desired state; speed shapes routing and arguments only; only functional failures (load, chat/JSON, eval regression) roll back".to_string(),
    ];
    if !missing_roles.is_empty() {
        notes.push(format!(
            "advisor roles unset for {}: no rotation lease is granted until every endpoint has one (fail closed)",
            missing_roles.join(", ")
        ));
    }
    if config.mode == RotationMode::PlanOnly
        && hosts.iter().any(|host| host.action == PlanAction::Rotate)
    {
        notes.push(
            "mode is plan_only: promote hosts to canary, then rotate, one at a time (docs/model-rotation.md, runbook)".to_string(),
        );
    }
    if config.families.len() > 1 && !config.policy.cross_family.switch {
        notes.push(
            "cross-family comparison is reported; switching families is off (policy.cross_family.switch)"
                .to_string(),
        );
    }
    let flagged: Vec<String> = observations
        .vendors
        .iter()
        .flat_map(|report| report.families.iter())
        .take(config.vendor_discovery.show_top)
        .filter(|family| family.flag.is_some())
        .map(|family| {
            format!(
                "{} ({})",
                family.family,
                family.licence.as_deref().unwrap_or("unknown")
            )
        })
        .collect();
    if !flagged.is_empty() {
        notes.push(format!(
            "widely used families flagged for the owner's review, never nominated: {}",
            flagged.join(", ")
        ));
    }
    let vendors_stale = observations
        .vendors
        .as_ref()
        .is_some_and(|report| report.is_stale(&config.vendor_discovery, observations.now_unix));
    if vendors_stale {
        notes.push(format!(
            "the vendor ranking is stale (fetched {}, older than {} days): check vendor discovery's Hub/ollama access",
            observations
                .vendors
                .as_ref()
                .map(|report| report.fetched_at.as_str())
                .unwrap_or("never"),
            config.vendor_discovery.stale_after_days
        ));
    }
    RotationPlan {
        schema: PLAN_SCHEMA.to_string(),
        plan_id,
        generated_at: now_rfc3339(),
        mode: config.mode,
        catalog_fetched_at: catalog.map(|catalog| catalog.fetched_at.clone()),
        latest,
        hosts,
        notes,
        vendors: observations
            .vendors
            .iter()
            .flat_map(|report| report.families.iter())
            .take(config.vendor_discovery.show_top)
            .cloned()
            .collect(),
        vendors_fetched_at: observations
            .vendors
            .as_ref()
            .map(|report| report.fetched_at.clone()),
        vendors_stale,
        builds,
    }
}

/// The prebuilt llama.cpp artefact name for a host.
/// The artefact `endpoint` needs, before the estate-wide builder survey
/// (`survey_builders`) adds the native builders.
fn build_request(
    config: &ModelRotationConfig,
    endpoint: &RotationEndpointConfig,
    capacity: &Capacity,
    min_build: Option<u32>,
    architecture: Option<String>,
) -> BuildRequest {
    let target = cpu_target(endpoint, capacity);
    let cuda = capacity.gpu;
    let arch = if target.starts_with("centriq2400") || target.starts_with("neoverse-n1") {
        "aarch64".to_string()
    } else if target.starts_with("broadwell") {
        "x86_64".to_string()
    } else if capacity.arch.is_empty() {
        "unknown".to_string()
    } else {
        capacity.arch.clone()
    };
    let cost = if cuda {
        config.llama_cpp.build_cuda
    } else {
        config.llama_cpp.build_cpu
    };
    let tune = if target.starts_with("centriq2400") {
        " -mcpu=falkor"
    } else if target.starts_with("neoverse-n1") {
        " -mcpu=neoverse-n1"
    } else {
        ""
    };
    BuildRequest {
        cross_compile: (arch == "aarch64").then(|| {
            format!(
                "on an x86_64 builder: aarch64-linux-gnu toolchain{tune}{}",
                if cuda {
                    ", plus the CUDA cross-compilation toolkit for aarch64 (sbsa)"
                } else {
                    ""
                }
            )
        }),
        target,
        arch,
        cuda,
        min_build,
        architecture,
        est_cores: cost.jobs,
        est_peak_ram_gib: round1(cost.peak_ram_gib(cost.jobs)),
        min_ram_gib: round1(cost.peak_ram_gib(1)),
        ram_per_job_gib: round1(cost.ram_per_job_gib),
        hosts: vec![endpoint.host.clone()],
        native_builders: Vec::new(),
        never_on: config.llama_cpp.never_build_on.clone(),
    }
}

/// Fill each build request's native builders from every planned host, and
/// merge the requests into one per target for the plan.
fn survey_builders(config: &ModelRotationConfig, hosts: &mut [HostPlan]) -> Vec<BuildRequest> {
    struct Candidate {
        host: String,
        arch: String,
        spare_ram: f64,
        cores: Option<u32>,
        spare_cores: Option<u32>,
        advisor: bool,
        basis: Basis,
    }
    let headroom = config.memory_headroom_gib;
    let candidates: Vec<Candidate> = hosts
        .iter()
        .filter(|host| !config.llama_cpp.never_builds_on(&host.host))
        .filter_map(|host| {
            let capacity = host.capacity.as_ref()?;
            // The running server keeps its page cache: a build that evicts
            // the weights slows production, so it is not spare.
            let spare_ram =
                (capacity.ram_available_gib - capacity.current_file_gib - headroom).max(0.0);
            let measured = capacity.basis.facts_age_seconds.is_some();
            // An unset role may be an advisor: treat it as one.
            let advisor = config
                .endpoints
                .iter()
                .find(|endpoint| endpoint.host.eq_ignore_ascii_case(&host.host))
                .is_none_or(|endpoint| endpoint.advisor != Some(AdvisorRole::NotAdvisor));
            let spare_cores = match (capacity.cpu_threads, capacity.cpu_load) {
                (Some(cores), Some(load)) if measured => {
                    let spare = (f64::from(cores) - load).floor().max(0.0) as u32;
                    // A quiet 5-minute load says little about the next
                    // advisor request: an advisor host lends at most a
                    // share of its cores.
                    Some(if advisor {
                        spare.min(
                            (f64::from(cores) * config.llama_cpp.advisor_build_core_fraction)
                                .floor() as u32,
                        )
                    } else {
                        spare
                    })
                }
                _ => None,
            };
            // An advisor host builds only on CPU it measurably has spare.
            if advisor && spare_cores.is_none_or(|spare| spare == 0) {
                return None;
            }
            Some(Candidate {
                host: host.host.clone(),
                arch: capacity.arch.clone(),
                spare_ram: round1(spare_ram),
                cores: capacity.cpu_threads,
                spare_cores,
                advisor,
                basis: capacity.basis.ram,
            })
        })
        .collect();
    let mut builds: Vec<BuildRequest> = Vec::new();
    for host in hosts.iter_mut() {
        for build in host
            .action_items
            .iter_mut()
            .filter_map(|item| item.build.as_mut())
        {
            let cost = if build.cuda {
                config.llama_cpp.build_cuda
            } else {
                config.llama_cpp.build_cpu
            };
            build.native_builders = candidates
                .iter()
                .filter(|candidate| candidate.arch == build.arch)
                .map(|candidate| {
                    let jobs = candidate
                        .spare_cores
                        .map(|spare| cost.jobs_within(candidate.spare_ram, spare))
                        .unwrap_or(0);
                    let note = match candidate.spare_cores {
                        None => "spare CPU unknown (no fresh load average): not a builder until measured".to_string(),
                        Some(_) if jobs == 0 => format!(
                            "needs {:.1} GiB and a free core; {:.1} GiB and {} core(s) spare",
                            cost.peak_ram_gib(1),
                            candidate.spare_ram,
                            candidate.spare_cores.unwrap_or(0)
                        ),
                        Some(_) => format!("fits {jobs} job(s) beside the running server"),
                    };
                    NativeBuilder {
                        host: candidate.host.clone(),
                        spare_ram_gib: candidate.spare_ram,
                        cores: candidate.cores,
                        spare_cores: candidate.spare_cores,
                        advisor: candidate.advisor,
                        jobs,
                        fits_now: jobs > 0,
                        basis: candidate.basis,
                        note,
                    }
                })
                .collect();
            match builds
                .iter_mut()
                .find(|merged| merged.target == build.target)
            {
                Some(merged) => {
                    merged.min_build = merged.min_build.max(build.min_build);
                    if merged.architecture.is_none() {
                        merged.architecture = build.architecture.clone();
                    }
                    for waiting in &build.hosts {
                        if !merged.hosts.contains(waiting) {
                            merged.hosts.push(waiting.clone());
                        }
                    }
                }
                None => builds.push(build.clone()),
            }
        }
    }
    builds
}

fn cpu_target(endpoint: &RotationEndpointConfig, capacity: &Capacity) -> String {
    let model = capacity
        .cpu_model
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let gpu = if capacity.gpu { "-cuda" } else { "" };
    if model.contains("falkor") || model.contains("centriq") || endpoint.host.starts_with("qc") {
        format!("centriq2400{gpu}")
    } else if model.contains("neoverse") || endpoint.host.starts_with("n1sdp") {
        format!("neoverse-n1{gpu}")
    } else if model.contains("e5-2620 v4") || endpoint.host.starts_with("sm") {
        format!("broadwell{gpu}")
    } else if endpoint.arch.is_empty() {
        format!("native{gpu}")
    } else {
        format!("{}{gpu}", endpoint.arch)
    }
}

/// Another family's pick that beats this family's best by the margin.
struct FamilyWinner {
    desired: DesiredModel,
    family: String,
    challenger: f64,
    baseline: f64,
}

/// The cross-family comparison for one endpoint, and the challenger that
/// beats this family's best by the margin (if any, and if it has Gail's own
/// eval behind it).
fn compare_families(
    context: &FitContext<'_>,
    catalog: &Catalog,
    endpoint: &RotationEndpointConfig,
    capacity: &Capacity,
    own: &FamilyPick,
) -> (Vec<CandidateScore>, Option<FamilyWinner>) {
    let config = context.config;
    let observations = context.observations;
    let compared: Vec<&RotationFamilyConfig> = config
        .families
        .iter()
        .filter(|family| {
            config.policy.cross_family.families.is_empty()
                || config.policy.cross_family.families.contains(&family.name)
                || family.name == endpoint.family
        })
        .collect();
    if compared.len() < 2 {
        return (Vec::new(), None);
    }
    let mut rows = Vec::new();
    let current_alias = endpoint.current_model.clone().unwrap_or_default();
    let current_intelligence = observations.eval_for(&current_alias);
    let current_performance = performance_of(config, capacity.served_generation_tps);
    rows.push(CandidateScore {
        role: "current".to_string(),
        family: endpoint.family.clone(),
        model_id: current_alias.clone(),
        alias: current_alias,
        fits: true,
        combined: combined(config, current_intelligence.as_ref(), current_performance),
        intelligence: current_intelligence,
        generation_tps: capacity.served_generation_tps,
        performance: current_performance,
        ..CandidateScore::default()
    });
    if let Some(desired) = &own.desired {
        rows.push(score_desired(config, "pick", &endpoint.family, desired));
    }
    let mut challengers = Vec::new();
    for family in compared
        .iter()
        .filter(|family| family.name != endpoint.family)
    {
        let Some(family_catalog) = catalog.family(&family.name) else {
            rows.push(CandidateScore {
                role: "challenger".to_string(),
                family: family.name.clone(),
                note: "no catalog for this family yet".to_string(),
                ..CandidateScore::default()
            });
            continue;
        };
        let pick = pick_in_family(context, family, family_catalog, endpoint, None);
        match pick.desired {
            Some(desired) => {
                let row = score_desired(config, "challenger", &family.name, &desired);
                challengers.push((row.clone(), desired, family.name.clone()));
                rows.push(row);
            }
            None => rows.push(CandidateScore {
                role: "challenger".to_string(),
                family: family.name.clone(),
                note: pick.reason,
                ..CandidateScore::default()
            }),
        }
    }
    if let Some(vendors) = observations.vendors.as_ref() {
        for row in &mut rows {
            row.family_downloads = vendors.family(&row.family).map(FamilyDownloads::from);
        }
    }
    rows.sort_by(|left, right| {
        right
            .combined
            .unwrap_or(-1.0)
            .total_cmp(&left.combined.unwrap_or(-1.0))
    });
    // The challenger must beat this family's pick, else the incumbent.
    let baseline = rows
        .iter()
        .find(|row| row.role == "pick")
        .or_else(|| rows.iter().find(|row| row.role == "current"))
        .and_then(|row| row.combined);
    let margin = config.policy.cross_family.min_score_margin;
    let winner = challengers
        .into_iter()
        .filter(|(row, _, _)| {
            row.intelligence
                .as_ref()
                .is_some_and(|intelligence| intelligence.source == IntelligenceSource::OwnEval)
        })
        .filter_map(|(row, desired, family)| {
            let challenger = row.combined?;
            let baseline = baseline?;
            (challenger >= baseline + margin).then_some(FamilyWinner {
                desired,
                family,
                challenger,
                baseline,
            })
        })
        .max_by(|left, right| left.challenger.total_cmp(&right.challenger));
    (rows, winner)
}

fn plan_endpoint(
    config: &ModelRotationConfig,
    catalog: Option<&Catalog>,
    observations: &Observations,
    endpoint: &RotationEndpointConfig,
) -> HostPlan {
    let capacity = capacity_for(config, endpoint, observations);
    let family_config = config.family(&endpoint.family).cloned().unwrap_or_default();
    // The unit's own report of what it serves beats a stale configured
    // `current_model` (the newest generation of the family, if several).
    let mut endpoint = endpoint.clone();
    if let Some(served) = capacity
        .served_models
        .iter()
        .filter_map(|model| family_config.generation_of(model).map(|g| (g, model)))
        .max_by(|left, right| left.0.cmp(&right.0))
        .map(|(_, model)| model.clone())
    {
        endpoint.current_model = Some(served);
    }
    let endpoint = &endpoint;
    let budget = budget_from(config, endpoint, &capacity);
    let resources = resources_for(config, endpoint, &capacity, &budget, observations);
    let current_generation = endpoint
        .current_model
        .as_deref()
        .and_then(|model| family_config.generation_of(model));
    let mut host = HostPlan {
        host: endpoint.host.clone(),
        profile: endpoint.profile.clone(),
        family: endpoint.family.clone(),
        tier: endpoint.tier.clone(),
        unique_tier: endpoint.unique_tier,
        allow_unique_tier_swap: endpoint.allow_unique_tier_swap,
        action: PlanAction::Keep,
        reason: String::new(),
        current_model: endpoint.current_model.clone(),
        current_generation,
        desired: None,
        budget: budget.clone(),
        considered: Vec::new(),
        capacity: None,
        action_items: Vec::new(),
        blocked_by: None,
        routing: None,
        comparison: Vec::new(),
    };
    if capacity.basis.facts_age_seconds.is_none() {
        host.action_items.push(ActionItem {
            kind: "facts_missing".to_string(),
            detail: format!(
                "no executor report fresher than {} s: planned from configured capacities (install the model-rotator timer on {})",
                config.policy.facts_max_age_seconds, endpoint.host
            ),
            build: None,
        });
    }
    let Some(catalog) = catalog else {
        host.reason = "no catalog yet; keeping the incumbent".to_string();
        host.routing = Some(routing_hint(config, &capacity, None));
        host.capacity = Some(capacity);
        return host;
    };
    // An incumbent of unknown generation (unparsable alias, no
    // current_model and nothing reported) may be newer, bigger or a
    // fine-tune: never replace it, only report.
    if current_generation.is_none() {
        host.reason = format!(
            "cannot tell which {} generation the unit serves ({}); nothing is planned until it is known",
            endpoint.family,
            endpoint
                .current_model
                .as_deref()
                .unwrap_or("no current_model and no served model reported")
        );
        host.action_items.push(ActionItem {
            kind: "current_model_unknown".to_string(),
            detail: format!(
                "set model_rotation.endpoints[].current_model for {}, or let the executor report what the unit serves",
                endpoint.host
            ),
            build: None,
        });
        host.routing = Some(routing_hint(config, &capacity, None));
        host.capacity = Some(capacity);
        return host;
    }
    let context = FitContext {
        config,
        observations,
        host: &endpoint.host,
        budget: &budget,
        resources: &resources,
        capacity: &capacity,
    };
    let own = match catalog.family(&endpoint.family) {
        Some(family_catalog) => pick_in_family(
            &context,
            &family_config,
            family_catalog,
            endpoint,
            current_generation,
        ),
        None => FamilyPick {
            desired: None,
            considered: Vec::new(),
            reason: "no catalog for this family yet; keeping the incumbent".to_string(),
            up_to_date: false,
        },
    };
    host.reason = own.reason.clone();
    host.considered = own.considered.clone();
    let mut chosen = own.desired.clone();
    let mut chosen_family = endpoint.family.clone();
    let (comparison, winner) = compare_families(&context, catalog, endpoint, &capacity, &own);
    host.comparison = comparison;
    if let Some(FamilyWinner {
        desired,
        family,
        challenger,
        baseline,
    }) = winner
    {
        let margin = config.policy.cross_family.min_score_margin;
        if config.policy.cross_family.switch {
            host.reason = format!(
                "{} ({family}) scores {challenger:.3} vs {baseline:.3}, beating this family's best by at least {margin:.2} on Gail's eval; switching families",
                desired.model_id
            );
            chosen = Some(desired);
            chosen_family = family;
        } else {
            host.considered.push(format!(
                "{} ({family}) would beat this family's best ({challenger:.3} vs {baseline:.3}); cross-family switching is off",
                desired.model_id
            ));
        }
    }
    let serving_desired = chosen.as_ref().filter(|desired| {
        endpoint
            .current_model
            .as_deref()
            .is_some_and(|current| current.eq_ignore_ascii_case(&desired.alias))
    });
    host.routing = Some(routing_hint(config, &capacity, serving_desired));
    if let Some(desired) = chosen {
        host.action = PlanAction::Rotate;
        host.family = chosen_family;
        // llama.cpp build requirement: an action item, never a build.
        let required = desired.min_llama_cpp_build;
        let known = desired
            .gguf_architecture
            .as_deref()
            .and_then(|arch| capacity.known_architectures.get(arch).copied());
        // A known build number decides: an architecture name can predate
        // the implementation a release needs (b11670 already contains an
        // early `qwen4exp`). Without one, the architecture check decides.
        let too_old = match (required, capacity.llama_cpp_build) {
            (Some(required), Some(build)) => build < required,
            _ => known == Some(false),
        };
        if too_old {
            host.blocked_by = Some("llama_cpp".to_string());
            let have = capacity
                .llama_cpp_build
                .map(|build| format!("b{build}"))
                .unwrap_or_else(|| "its build".to_string());
            let need = required
                .map(|build| format!("llama.cpp >= b{build}"))
                .unwrap_or_else(|| "a newer llama.cpp".to_string());
            let arch = desired
                .gguf_architecture
                .clone()
                .or(desired.architecture.clone())
                .unwrap_or_default();
            let build = build_request(
                config,
                endpoint,
                &capacity,
                required,
                (!arch.is_empty()).then(|| arch.clone()),
            );
            host.action_items.push(ActionItem {
                kind: "llama_cpp_upgrade".to_string(),
                detail: format!(
                    "needs {need} for `{arch}` (host has {have}{}): install the prebuilt {} artefact, built where it fits (about {} GiB RAM at {} jobs; never on {}; docs/model-rotation.md, llama.cpp builds); the executor refuses until then",
                    if known == Some(false) {
                        ", which does not know the architecture"
                    } else {
                        ""
                    },
                    build.target,
                    build.est_peak_ram_gib,
                    build.est_cores,
                    config.llama_cpp.never_build_on.join(", "),
                ),
                build: Some(build),
            });
            host.reason = format!("{}; blocked: {need} needed", host.reason);
        } else if let (Some(required), None, None) = (required, capacity.llama_cpp_build, known) {
            host.action_items.push(ActionItem {
                kind: "llama_cpp_unknown".to_string(),
                detail: format!(
                    "needs llama.cpp >= b{required}; the host's build is not reported yet (the executor checks before downloading)"
                ),
                build: None,
            });
        }
        host.desired = Some(desired);
    }
    host.capacity = Some(capacity);
    host
}

#[cfg(test)]
pub(crate) mod tests;
