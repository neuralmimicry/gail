//! Fit planning: one desired model per endpoint, from the catalog and the
//! host's memory and disk budget.
//!
//! The resident estimate is conservative (every byte of every shard plus a
//! KV allowance) unless a measured figure exists for that repo + quant, from
//! configuration or from a canary's status file. A model that does not fit is
//! never planned: the endpoint keeps its incumbent and the plan says why.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    Generation, ModelRotationConfig, PLAN_SCHEMA, RotationEndpointConfig, RotationMode,
    bytes_to_gib,
    catalog::{Catalog, CatalogModel, GgufFile, GgufQuant},
    now_rfc3339, parse_generation,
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
    pub architecture: Option<String>,
    pub llama_cpp_pull: Option<u32>,
    pub estimate: ResidentEstimate,
    /// Extra `llama-server` arguments (GPU placement).
    pub extra_args: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Budget {
    pub ram_gib: f64,
    pub vram_gib: f64,
    pub disk_free_gib: f64,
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
}

impl RotationPlan {
    pub fn host(&self, host: &str) -> Option<&HostPlan> {
        self.hosts
            .iter()
            .find(|entry| entry.host.eq_ignore_ascii_case(host))
    }
}

pub fn budget_for(config: &ModelRotationConfig, endpoint: &RotationEndpointConfig) -> Budget {
    let ram = endpoint.ram_budget_gib.unwrap_or(
        endpoint.ram_available_gib + endpoint.current_resident_gib - config.memory_headroom_gib,
    );
    let vram = if endpoint.gpu {
        endpoint
            .vram_budget_gib
            .unwrap_or((endpoint.vram_gib - 0.5).max(0.0))
    } else {
        0.0
    };
    Budget {
        ram_gib: ram.max(0.0),
        vram_gib: vram.max(0.0),
        disk_free_gib: endpoint.disk_free_gib.max(0.0),
    }
}

/// How a quant would sit on this endpoint, or why it cannot.
fn fit_quant(
    config: &ModelRotationConfig,
    measured: &BTreeMap<(String, String), f64>,
    model: &CatalogModel,
    repo: &str,
    quant: &GgufQuant,
    budget: &Budget,
    gpu: bool,
) -> std::result::Result<(ResidentEstimate, Vec<String>), String> {
    let key = (repo.to_ascii_lowercase(), quant.quant.to_ascii_uppercase());
    let (basis, weights) = match measured
        .get(&key)
        .copied()
        .or_else(|| config.measured_resident_gib(repo, &quant.quant))
    {
        Some(value) => (EstimateBasis::Measured, value),
        None => (EstimateBasis::Conservative, bytes_to_gib(quant.total_bytes)),
    };
    let kv = config.kv_cache_gib;
    let disk_need = bytes_to_gib(quant.total_bytes) + config.disk_margin_gib;
    if disk_need > budget.disk_free_gib {
        return Err(format!(
            "{} needs {disk_need:.1} GiB disk incl. margin, {:.1} GiB free",
            quant.quant, budget.disk_free_gib
        ));
    }
    if !gpu || budget.vram_gib <= 1.0 {
        let need = weights + kv;
        if need > budget.ram_gib {
            return Err(format!(
                "{} needs {need:.1} GiB RAM ({basis:?}), budget {:.1} GiB",
                quant.quant, budget.ram_gib
            ));
        }
        return Ok((
            ResidentEstimate {
                basis,
                weights_gib: round1(weights),
                kv_cache_gib: kv,
                ram_gib: round1(need),
                vram_gib: 0.0,
            },
            Vec::new(),
        ));
    }
    // GPU host: attention, shared tensors and KV on the GPU; the experts of
    // the first N layers on the CPU (`--n-cpu-moe N`). Without per-tensor
    // sizes the estimate assumes weight is spread evenly over the layers;
    // the canary measures the real placement.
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
    Ok((
        ResidentEstimate {
            basis,
            weights_gib: round1(weights),
            kv_cache_gib: kv,
            ram_gib: round1(ram_need),
            vram_gib: round1((weights - ram_need) + kv),
        },
        args,
    ))
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Plan every configured endpoint against the catalog.
///
/// `measured` maps (repo, quant) to a measured resident GiB, typically from
/// canary status files; it overrides the conservative estimate.
pub fn plan(
    config: &ModelRotationConfig,
    catalog: Option<&Catalog>,
    measured: &BTreeMap<(String, String), f64>,
) -> RotationPlan {
    let mut latest = BTreeMap::new();
    if let Some(catalog) = catalog {
        for family in &catalog.families {
            if let Some(newest) = family.models.iter().find(|model| model.gguf.is_some()) {
                latest.insert(family.family.clone(), newest.id.clone());
            }
        }
    }
    let hosts = config
        .endpoints
        .iter()
        .map(|endpoint| plan_endpoint(config, catalog, measured, endpoint))
        .collect::<Vec<_>>();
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
        hasher.update([1]);
    }
    hasher.update(config.mode.as_str().as_bytes());
    let plan_id = hex::encode(&hasher.finalize()[..8]);
    RotationPlan {
        schema: PLAN_SCHEMA.to_string(),
        plan_id,
        generated_at: now_rfc3339(),
        mode: config.mode,
        catalog_fetched_at: catalog.map(|catalog| catalog.fetched_at.clone()),
        latest,
        hosts,
    }
}

fn plan_endpoint(
    config: &ModelRotationConfig,
    catalog: Option<&Catalog>,
    measured: &BTreeMap<(String, String), f64>,
    endpoint: &RotationEndpointConfig,
) -> HostPlan {
    let budget = budget_for(config, endpoint);
    let current_generation = endpoint
        .current_model
        .as_deref()
        .and_then(|model| parse_generation(&endpoint.family, model));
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
    };
    let Some(family_catalog) = catalog.and_then(|catalog| catalog.family(&endpoint.family)) else {
        host.reason = "no catalog yet; keeping the incumbent".to_string();
        return host;
    };
    let family_config = config.family(&endpoint.family).cloned().unwrap_or_default();
    let runnable: Vec<&CatalogModel> = family_catalog
        .models
        .iter()
        .filter(|model| model.gguf.is_some() && model.generation.is_some())
        .collect();
    let Some(newest_generation) = runnable.first().and_then(|model| model.generation) else {
        host.reason = "catalog has no runnable release".to_string();
        return host;
    };
    if let (Some(current), Some(current_alias)) =
        (current_generation, endpoint.current_model.as_deref())
        && current >= newest_generation
    {
        host.reason = format!(
            "already on generation {current} ({current_alias}); newest runnable is {newest_generation}"
        );
        return host;
    }
    let mut generations: Vec<Generation> = Vec::new();
    for model in &runnable {
        if let Some(generation) = model.generation
            && !generations.contains(&generation)
        {
            generations.push(generation);
        }
    }
    if !family_config.generation_fallback {
        generations.truncate(1);
    }
    let measured_lower: BTreeMap<(String, String), f64> = measured
        .iter()
        .map(|((repo, quant), value)| {
            (
                (repo.to_ascii_lowercase(), quant.to_ascii_uppercase()),
                *value,
            )
        })
        .collect();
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
            for preferred in &family_config.preferred_quants {
                let Some(quant) = gguf
                    .quants
                    .iter()
                    .find(|quant| quant.quant.eq_ignore_ascii_case(preferred))
                else {
                    continue;
                };
                match fit_quant(
                    config,
                    &measured_lower,
                    model,
                    &gguf.repo,
                    quant,
                    &budget,
                    endpoint.gpu,
                ) {
                    Ok((estimate, extra_args)) => {
                        host.action = PlanAction::Rotate;
                        host.reason = format!(
                            "{} {} fits ({:.1} GiB RAM, {:.1} GiB VRAM, {:?} estimate); newer than {}",
                            model.id,
                            quant.quant,
                            estimate.ram_gib,
                            estimate.vram_gib,
                            estimate.basis,
                            endpoint.current_model.as_deref().unwrap_or("nothing"),
                        );
                        host.desired = Some(DesiredModel {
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
                            estimate,
                            extra_args,
                        });
                        return host;
                    }
                    Err(reason) => host.considered.push(format!("{}: {reason}", model.id)),
                }
            }
        }
    }
    host.reason = format!(
        "no release of generation {newest_generation} fits this host; keeping {}",
        endpoint.current_model.as_deref().unwrap_or("the incumbent")
    );
    host
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model_rotation::catalog::{FamilyCatalog, GgufRepo};

    const GIB: u64 = 1024 * 1024 * 1024;

    fn quant(name: &str, gib: f64) -> GgufQuant {
        let bytes = (gib * GIB as f64) as u64;
        GgufQuant {
            quant: name.to_string(),
            files: vec![GgufFile {
                name: format!("M-{name}.gguf"),
                size: bytes,
                sha256: Some("0".repeat(64)),
            }],
            total_bytes: bytes,
        }
    }

    fn model(id: &str, generation: (u32, u32), quants: Vec<GgufQuant>) -> CatalogModel {
        let (params_b, active_params_b) = crate::model_rotation::parse_parameter_counts(id);
        CatalogModel {
            id: id.to_string(),
            family: "qwen".to_string(),
            alias: crate::model_rotation::alias_for_model(id),
            generation: Some(Generation::new(generation.0, generation.1)),
            params_b,
            active_params_b,
            created_at: "2026-12-03T00:00:00Z".to_string(),
            pipeline_tag: Some("text-generation".to_string()),
            architecture: None,
            num_layers: Some(40),
            gguf: Some(GgufRepo {
                repo: format!("ggml-org/{}-GGUF", id.rsplit('/').next().unwrap()),
                revision: Some("rev".to_string()),
                quants,
                sidecars: Vec::new(),
                llama_cpp_pull: None,
            }),
        }
    }

    pub(crate) fn qwen4_catalog() -> Catalog {
        Catalog {
            fetched_at: "2026-12-10T00:00:00Z".to_string(),
            source: "mock".to_string(),
            families: vec![FamilyCatalog {
                family: "qwen".to_string(),
                models: vec![
                    model(
                        "Qwen/Qwen4-35B-A3B",
                        (4, 0),
                        vec![
                            quant("Q2_K", 25.9),
                            quant("Q4_K_M", 30.6),
                            quant("Q8_0", 45.6),
                        ],
                    ),
                    model(
                        "Qwen/Qwen3.8-27B",
                        (3, 8),
                        vec![quant("Q4_K_M", 16.0), quant("Q8_0", 29.0)],
                    ),
                ],
                skipped: Vec::new(),
            }],
        }
    }

    fn endpoint(host: &str, ram_budget: f64, current: &str) -> RotationEndpointConfig {
        RotationEndpointConfig {
            host: host.to_string(),
            family: "qwen".to_string(),
            tier: "cpu".to_string(),
            ram_budget_gib: Some(ram_budget),
            disk_free_gib: 200.0,
            current_model: Some(current.to_string()),
            ..RotationEndpointConfig::default()
        }
    }

    fn config_with(endpoints: Vec<RotationEndpointConfig>) -> ModelRotationConfig {
        let mut config = ModelRotationConfig {
            endpoints,
            ..ModelRotationConfig::default()
        };
        config.normalize().unwrap();
        config
    }

    #[test]
    fn picks_best_fitting_quant_of_the_newest_generation() {
        let config = config_with(vec![
            endpoint("big", 60.0, "qwen3.5:4b"),
            endpoint("mid", 33.0, "qwen3.5:9b"),
            endpoint("small", 28.0, "qwen3.5:9b"),
            endpoint("tiny", 19.0, "qwen3.5:9b"),
        ]);
        let plan = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        let quant_of = |host: &str| {
            plan.host(host)
                .and_then(|entry| entry.desired.as_ref())
                .map(|desired| desired.quant.clone())
        };
        assert_eq!(quant_of("big").as_deref(), Some("Q8_0"));
        assert_eq!(quant_of("mid").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_of("small").as_deref(), Some("Q2_K"));
        let tiny = plan.host("tiny").unwrap();
        assert_eq!(tiny.action, PlanAction::Keep);
        assert!(
            tiny.desired.is_none(),
            "never plans a model that does not fit"
        );
        assert!(
            tiny.reason.contains("keeping qwen3.5:9b"),
            "{}",
            tiny.reason
        );
        assert_eq!(
            plan.host("big").unwrap().desired.as_ref().unwrap().model_id,
            "Qwen/Qwen4-35B-A3B",
            "Qwen4 beats Qwen3.8-27B"
        );
        assert_eq!(plan.latest.get("qwen").unwrap(), "Qwen/Qwen4-35B-A3B");
    }

    #[test]
    fn measured_resident_replaces_the_conservative_estimate() {
        let config = config_with(vec![endpoint("tiny", 19.0, "qwen3.5:9b")]);
        let mut measured = BTreeMap::new();
        measured.insert(
            (
                "ggml-org/Qwen4-35B-A3B-GGUF".to_string(),
                "Q4_K_M".to_string(),
            ),
            16.5,
        );
        let plan = plan(&config, Some(&qwen4_catalog()), &measured);
        let desired = plan.host("tiny").unwrap().desired.as_ref().unwrap();
        assert_eq!(desired.quant, "Q4_K_M");
        assert_eq!(desired.estimate.basis, EstimateBasis::Measured);
    }

    #[test]
    fn keeps_endpoints_already_on_the_newest_generation_and_respects_disk() {
        let mut full_disk = endpoint("full", 60.0, "qwen3.5:9b");
        full_disk.disk_free_gib = 20.0;
        let config = config_with(vec![endpoint("done", 60.0, "qwen4:35b-a3b"), full_disk]);
        let plan = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        assert_eq!(plan.host("done").unwrap().action, PlanAction::Keep);
        let full = plan.host("full").unwrap();
        assert_eq!(full.action, PlanAction::Keep);
        assert!(full.considered.iter().any(|note| note.contains("disk")));
    }

    #[test]
    fn generation_fallback_is_opt_in() {
        let mut config = config_with(vec![endpoint("tiny", 19.0, "qwen3.5:9b")]);
        let plan_strict = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        assert_eq!(plan_strict.host("tiny").unwrap().action, PlanAction::Keep);
        config.families[0].generation_fallback = true;
        let plan_fallback = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        let desired = plan_fallback
            .host("tiny")
            .unwrap()
            .desired
            .as_ref()
            .unwrap();
        assert_eq!(desired.model_id, "Qwen/Qwen3.8-27B");
        assert_eq!(desired.quant, "Q4_K_M");
    }

    #[test]
    fn gpu_hosts_split_experts_between_vram_and_ram() {
        let mut gpu = endpoint("gpu", 14.0, "qwen3.8:27b");
        gpu.gpu = true;
        gpu.vram_gib = 16.0;
        let config = config_with(vec![gpu]);
        let plan = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        let desired = plan.host("gpu").unwrap().desired.as_ref().unwrap();
        // 14 GiB RAM + 15.5 GiB VRAM: Q2_K (25.9 + 2 KV) fits split, Q4_K_M does not.
        assert_eq!(desired.quant, "Q2_K");
        assert_eq!(
            desired.extra_args[..2],
            ["-ngl".to_string(), "999".to_string()]
        );
        assert_eq!(desired.extra_args[2], "--n-cpu-moe");
        let cpu_layers: u32 = desired.extra_args[3].parse().unwrap();
        assert!(cpu_layers > 0 && cpu_layers < 40, "{cpu_layers}");
        assert!(desired.estimate.ram_gib <= 14.0);
    }

    #[test]
    fn plan_id_is_stable_and_changes_with_the_desired_state() {
        let config = config_with(vec![endpoint("big", 60.0, "qwen3.5:4b")]);
        let first = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        let second = plan(&config, Some(&qwen4_catalog()), &BTreeMap::new());
        assert_eq!(first.plan_id, second.plan_id);
        let mut newer = qwen4_catalog();
        newer.families[0].models.insert(
            0,
            model("Qwen/Qwen5-14B-A2B", (5, 0), vec![quant("Q8_0", 15.0)]),
        );
        let third = plan(&config, Some(&newer), &BTreeMap::new());
        assert_ne!(first.plan_id, third.plan_id);
        assert_eq!(
            third
                .host("big")
                .unwrap()
                .desired
                .as_ref()
                .unwrap()
                .model_id,
            "Qwen/Qwen5-14B-A2B"
        );
    }
}
