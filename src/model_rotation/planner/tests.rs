use super::*;
use crate::model_rotation::{
    catalog::{FamilyCatalog, GgufRepo},
    eval::{EVAL_SET_ID, EvalSummary},
    executor::CanaryReport,
    facts::{CgroupFacts, CpuFacts, GpuFacts, LlamaCppFacts, ServedFacts, StorageFacts},
    tiering::tests::{QWEN4_Q4KM_BYTES, qwen4_q4km},
};

const GIB: u64 = 1024 * 1024 * 1024;
const NOW: u64 = 1_800_000_000;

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
        tensors: None,
    }
}

fn model_in(
    family: &str,
    id: &str,
    generation: (u32, u32),
    quants: Vec<GgufQuant>,
) -> CatalogModel {
    let (params_b, active_params_b) = crate::model_rotation::parse_parameter_counts(id);
    CatalogModel {
        id: id.to_string(),
        family: family.to_string(),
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
            gguf_architecture: None,
        }),
        public_evals: Vec::new(),
    }
}

fn model(id: &str, generation: (u32, u32), quants: Vec<GgufQuant>) -> CatalogModel {
    model_in("qwen", id, generation, quants)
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

/// As [`qwen4_catalog`], with the real Q4_K_M tensor classes of Qwen4.
pub(crate) fn qwen4_tiered_catalog() -> Catalog {
    let mut catalog = qwen4_catalog();
    let qwen4 = &mut catalog.families[0].models[0];
    qwen4.architecture = Some("qwen4_moe".to_string());
    let gguf = qwen4.gguf.as_mut().unwrap();
    gguf.gguf_architecture = Some("qwen4exp".to_string());
    let q4 = gguf
        .quants
        .iter_mut()
        .find(|quant| quant.quant == "Q4_K_M")
        .unwrap();
    q4.tensors = Some(qwen4_q4km());
    q4.total_bytes = QWEN4_Q4KM_BYTES;
    q4.files[0].size = QWEN4_Q4KM_BYTES;
    catalog
}

fn endpoint(host: &str, ram_budget: f64, current: &str) -> RotationEndpointConfig {
    RotationEndpointConfig {
        host: host.to_string(),
        family: "qwen".to_string(),
        tier: "cpu".to_string(),
        ram_budget_gib: Some(ram_budget),
        disk_free_gib: 200.0,
        current_model: Some(current.to_string()),
        advisor: Some(AdvisorRole::NotAdvisor),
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

fn none() -> Observations {
    Observations::new(NOW)
}

fn facts(age_seconds: u64, total: f64, available: f64) -> HostFacts {
    HostFacts {
        measured_at_unix: NOW - age_seconds,
        mem_total_gib: Some(total),
        mem_available_gib: Some(available),
        disk_free_gib: Some(300.0),
        storage: StorageFacts {
            class: StorageClass::Nvme,
            ..StorageFacts::default()
        },
        current: Some(ServedFacts {
            models: vec!["qwen3.5:9b".to_string()],
            rss_gib: Some(6.5),
            rss_anon_gib: Some(6.0),
            ..ServedFacts::default()
        }),
        ..HostFacts::default()
    }
}

fn with_facts(host: &str, facts: HostFacts) -> Observations {
    let mut observations = none();
    observations.facts.insert(host.to_string(), facts);
    observations
}

fn eval(alias: &str, score: f64) -> EvalSummary {
    EvalSummary {
        eval_set: EVAL_SET_ID.to_string(),
        alias: alias.to_string(),
        score,
        passed: 7,
        total: 7,
        ..EvalSummary::default()
    }
}

fn desired<'a>(plan: &'a RotationPlan, host: &str) -> &'a DesiredModel {
    plan.host(host)
        .and_then(|entry| entry.desired.as_ref())
        .unwrap_or_else(|| panic!("{host} has no desired model: {:?}", plan.host(host)))
}

#[test]
fn picks_best_fitting_quant_of_the_newest_generation() {
    let config = config_with(vec![
        endpoint("big", 60.0, "qwen3.5:4b"),
        endpoint("mid", 33.0, "qwen3.5:9b"),
        endpoint("small", 28.0, "qwen3.5:9b"),
        endpoint("tiny", 19.0, "qwen3.5:9b"),
        endpoint("micro", 10.0, "qwen3.5:9b"),
    ]);
    let plan = plan(&config, Some(&qwen4_catalog()), &none());
    assert_eq!(desired(&plan, "big").quant, "Q8_0");
    assert_eq!(desired(&plan, "mid").quant, "Q4_K_M");
    assert_eq!(desired(&plan, "small").quant, "Q2_K");
    assert_eq!(
        desired(&plan, "big").model_id,
        "Qwen/Qwen4-35B-A3B",
        "Qwen4 beats Qwen3.8-27B"
    );
    // Qwen4 does not fit: the newest generation that does (still newer than
    // the incumbent) is the desired state.
    assert_eq!(desired(&plan, "tiny").model_id, "Qwen/Qwen3.8-27B");
    let micro = plan.host("micro").unwrap();
    assert_eq!(micro.action, PlanAction::Keep);
    assert!(
        micro.desired.is_none(),
        "never plans a model that does not fit"
    );
    assert!(micro.reason.contains("keeping"), "{}", micro.reason);
    assert_eq!(plan.latest.get("qwen").unwrap(), "Qwen/Qwen4-35B-A3B");
    assert!(
        plan.notes.iter().any(|note| note.contains("plan_only")),
        "{:?}",
        plan.notes
    );
}

#[test]
fn measured_resident_replaces_the_conservative_estimate() {
    let config = config_with(vec![endpoint("tiny", 19.0, "qwen3.5:9b")]);
    let mut observations = none();
    observations.add_measured("ggml-org/Qwen4-35B-A3B-GGUF", "Q4_K_M", 16.5);
    let plan = plan(&config, Some(&qwen4_catalog()), &observations);
    let desired = desired(&plan, "tiny");
    assert_eq!(desired.quant, "Q4_K_M");
    assert_eq!(desired.estimate.basis, EstimateBasis::Measured);
}

#[test]
fn measurements_come_from_passed_canaries_and_the_serving_unit() {
    let status = HostStatus {
        host: "qc02".to_string(),
        desired_alias: Some("qwen4:35b-a3b".to_string()),
        desired_repo: Some("ggml-org/Qwen4-35B-A3B-GGUF".to_string()),
        desired_quant: Some("Q4_K_M".to_string()),
        canary: Some(CanaryReport {
            passed: true,
            resident_gib: Some(14.0),
            vram_gib: Some(2.0),
            eval: Some(eval("qwen4:35b-a3b", 0.875)),
            ..CanaryReport::default()
        }),
        incumbent_eval: Some(eval("qwen3.5:9b", 0.75)),
        facts: Some(facts(60, 63.0, 20.0)),
        ..HostStatus::default()
    };
    let observations = Observations::from_statuses([&status], NOW);
    assert_eq!(
        observations.measured.get(&(
            "ggml-org/qwen4-35b-a3b-gguf".to_string(),
            "Q4_K_M".to_string()
        )),
        Some(&16.0)
    );
    assert!(observations.facts.contains_key("qc02"));
    assert_eq!(observations.eval_for("QWEN4:35B-A3B").unwrap().score, 0.875);
    assert_eq!(observations.eval_for("qwen3.5:9b").unwrap().score, 0.75);
}

#[test]
fn keeps_endpoints_already_on_the_newest_generation_and_respects_disk() {
    let mut full_disk = endpoint("full", 60.0, "qwen3.5:9b");
    full_disk.disk_free_gib = 20.0;
    let config = config_with(vec![endpoint("done", 60.0, "qwen4:35b-a3b"), full_disk]);
    let plan = plan(&config, Some(&qwen4_catalog()), &none());
    assert_eq!(plan.host("done").unwrap().action, PlanAction::Keep);
    let full = plan.host("full").unwrap();
    assert_eq!(full.action, PlanAction::Keep);
    assert!(full.considered.iter().any(|note| note.contains("disk")));
}

#[test]
fn generation_fallback_is_on_by_default_and_can_be_disabled() {
    let mut config = config_with(vec![endpoint("tiny", 19.0, "qwen3.5:9b")]);
    let fallback = plan(&config, Some(&qwen4_catalog()), &none());
    let picked = desired(&fallback, "tiny");
    assert_eq!(picked.model_id, "Qwen/Qwen3.8-27B");
    assert_eq!(picked.quant, "Q4_K_M");
    config.families[0].generation_fallback = false;
    let strict = plan(&config, Some(&qwen4_catalog()), &none());
    assert_eq!(strict.host("tiny").unwrap().action, PlanAction::Keep);
}

#[test]
fn gpu_hosts_split_experts_between_vram_and_ram() {
    let mut gpu = endpoint("gpu", 14.0, "qwen3.8:27b");
    gpu.gpu = true;
    gpu.vram_gib = 16.0;
    let config = config_with(vec![gpu]);
    let plan = plan(&config, Some(&qwen4_catalog()), &none());
    let desired = desired(&plan, "gpu");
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
    let first = plan(&config, Some(&qwen4_catalog()), &none());
    let second = plan(&config, Some(&qwen4_catalog()), &none());
    assert_eq!(first.plan_id, second.plan_id);
    let mut newer = qwen4_catalog();
    newer.families[0].models.insert(
        0,
        model("Qwen/Qwen5-14B-A2B", (5, 0), vec![quant("Q8_0", 15.0)]),
    );
    let third = plan(&config, Some(&newer), &none());
    assert_ne!(first.plan_id, third.plan_id);
    assert_eq!(desired(&third, "big").model_id, "Qwen/Qwen5-14B-A2B");
}

#[test]
fn moe_tiering_pages_from_nvme_but_not_from_an_hdd() {
    let mut nvme = endpoint("nvme", 30.0, "qwen3.5:9b");
    nvme.storage = StorageClass::Nvme;
    let mut hdd = endpoint("hdd", 30.0, "qwen3.5:9b");
    hdd.storage = StorageClass::Hdd;
    let config = config_with(vec![nvme, hdd]);
    let plan = plan(&config, Some(&qwen4_tiered_catalog()), &none());
    // NVMe: lazy tables and cold experts page on demand, so the 30.6 GiB
    // Q4_K_M fits a 30 GiB budget.
    let on_nvme = desired(&plan, "nvme");
    assert_eq!(on_nvme.quant, "Q4_K_M");
    assert_eq!(on_nvme.estimate.basis, EstimateBasis::TensorModel);
    assert!(on_nvme.estimate.ram_gib < 24.0, "{:?}", on_nvme.estimate);
    assert!(on_nvme.estimate.paged_from_disk_gib > 9.0);
    assert!(on_nvme.placement.is_some() && on_nvme.speed.is_some());
    assert_eq!(on_nvme.gguf_architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(on_nvme.min_llama_cpp_build, Some(13141));
    // HDD: every touched byte must stay resident; the smaller quant of the
    // same (newest) generation is chosen instead.
    let on_hdd = desired(&plan, "hdd");
    assert_eq!(on_hdd.model_id, "Qwen/Qwen4-35B-A3B");
    assert_eq!(on_hdd.quant, "Q2_K");
    let hdd_plan = plan.host("hdd").unwrap();
    assert!(
        hdd_plan
            .considered
            .iter()
            .any(|note| note.contains("hdd storage")),
        "{:?}",
        hdd_plan.considered
    );
    assert_eq!(hdd_plan.budget.basis.storage, Basis::Config);
}

#[test]
fn live_facts_replace_stale_configured_capacities() {
    // qc04 as configured: 31 GiB, 12 available.
    let mut qc04 = endpoint("qc04", 0.0, "qwen3.5:9b");
    qc04.ram_budget_gib = None;
    qc04.ram_total_gib = 31.0;
    qc04.ram_available_gib = 12.0;
    qc04.current_resident_gib = 6.0;
    qc04.disk_free_gib = 80.0;
    let config = config_with(vec![qc04]);
    let configured = plan(&config, Some(&qwen4_catalog()), &none());
    let host = configured.host("qc04").unwrap();
    assert_eq!(host.action, PlanAction::Keep, "{:?}", host.considered);
    assert_eq!(host.budget.basis.ram, Basis::Config);
    assert!(
        host.action_items
            .iter()
            .any(|item| item.kind == "facts_missing")
    );
    // The executor reports what the host really has: 128 GB.
    let observations = with_facts("qc04", facts(120, 125.7, 100.0));
    let measured = plan(&config, Some(&qwen4_catalog()), &observations);
    let host = measured.host("qc04").unwrap();
    assert_eq!(host.action, PlanAction::Rotate);
    assert_eq!(desired(&measured, "qc04").quant, "Q8_0");
    assert_eq!(host.budget.basis.ram, Basis::Measured);
    assert_eq!(host.budget.basis.disk, Basis::Measured);
    assert_eq!(host.budget.basis.storage, Basis::Measured);
    assert_eq!(host.budget.basis.facts_age_seconds, Some(120));
    // 100 available + 6 released by the incumbent - 4 headroom.
    assert_eq!(host.budget.ram_gib, 102.0);
    let capacity = host.capacity.as_ref().unwrap();
    assert_eq!(capacity.ram_total_gib, Some(125.7));
    assert!(host.action_items.is_empty(), "{:?}", host.action_items);
}

#[test]
fn the_served_model_beats_a_stale_configured_one() {
    // Configured as the 9B, but the unit reports Qwen4.
    let config = config_with(vec![endpoint("sm00", 52.0, "qwen3.5:9b")]);
    let mut measured = facts(60, 92.0, 77.0);
    measured.current.as_mut().unwrap().models = vec!["qwen4:35b-a3b".to_string()];
    let plan = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("sm00", measured),
    );
    let host = plan.host("sm00").unwrap();
    assert_eq!(host.current_model.as_deref(), Some("qwen4:35b-a3b"));
    assert_eq!(host.action, PlanAction::Keep, "{}", host.reason);
}

#[test]
fn stale_facts_fall_back_to_the_configuration() {
    let mut qc04 = endpoint("qc04", 0.0, "qwen3.5:9b");
    qc04.ram_budget_gib = None;
    qc04.ram_available_gib = 12.0;
    qc04.current_resident_gib = 6.0;
    let config = config_with(vec![qc04]);
    let observations = with_facts("qc04", facts(7 * 3600, 125.7, 100.0));
    let plan = plan(&config, Some(&qwen4_catalog()), &observations);
    let host = plan.host("qc04").unwrap();
    assert_eq!(host.budget.basis.ram, Basis::Config);
    assert_eq!(host.budget.ram_gib, 14.0);
    assert_eq!(host.action, PlanAction::Keep);
}

#[test]
fn a_cgroup_limit_caps_the_budget() {
    let mut host = endpoint("sm01", 60.0, "qwen3.5:9b");
    host.ram_budget_gib = None;
    let config = config_with(vec![host]);
    let mut measured = facts(60, 76.0, 54.0);
    measured.cgroup = Some(CgroupFacts {
        memory_max_gib: Some(20.0),
        ..CgroupFacts::default()
    });
    let plan = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("sm01", measured),
    );
    assert_eq!(plan.host("sm01").unwrap().budget.ram_gib, 19.5);
    assert_eq!(desired(&plan, "sm01").model_id, "Qwen/Qwen3.8-27B");
}

#[test]
fn measured_gpu_facts_set_vram_and_pcie() {
    // 30 GiB of RAM: the conservative Q8_0 (40 GiB left for RAM) does not
    // fit, the tiered Q4_K_M does.
    let mut sm00 = endpoint("sm00", 30.0, "qwen3.5:9b");
    sm00.gpu = true;
    sm00.vram_gib = 12.0;
    sm00.vram_reserve_gib = Some(4.0);
    let config = config_with(vec![sm00]);
    let mut measured = facts(60, 92.0, 56.0);
    measured.gpus = vec![GpuFacts {
        name: "NVIDIA GeForce RTX 3060".to_string(),
        vram_total_gib: 12.0,
        vram_free_gib: 5.5,
        vram_used_gib: 6.5,
        pcie_gen_max: Some(3),
        pcie_width_current: Some(1),
        ..GpuFacts::default()
    }];
    if let Some(current) = measured.current.as_mut() {
        current.vram_gib = Some(6.0);
    }
    let plan = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("sm00", measured),
    );
    let host = plan.host("sm00").unwrap();
    // 5.5 free + 6 held by the incumbent - 4 reserved.
    assert_eq!(host.budget.vram_gib, 7.5);
    assert_eq!(host.budget.basis.vram, Basis::Measured);
    let capacity = host.capacity.as_ref().unwrap();
    assert!((capacity.pcie_gbps.unwrap() - 0.985).abs() < 0.01);
    let desired = desired(&plan, "sm00");
    assert_eq!(desired.quant, "Q4_K_M");
    let placement = desired.placement.as_ref().unwrap();
    assert!(placement.gpu_dense && placement.cpu_expert_layers > 0);
    // At x1 the prompt path avoids streaming experts per small micro-batch.
    assert!(
        desired
            .extra_args
            .iter()
            .any(|arg| arg == "--no-op-offload" || arg == "-ub"),
        "{:?}",
        desired.extra_args
    );
}

#[test]
fn only_a_cpu_dense_incumbent_calibrates_the_speed_model() {
    let config = config_with(vec![endpoint("qc05", 40.0, "qwen3.5:9b")]);
    let budget = Budget {
        ram_gib: 40.0,
        vram_gib: 0.0,
        disk_free_gib: 200.0,
        basis: BudgetBasis::default(),
    };
    let resources = |facts: HostFacts, current: &str| {
        let mut endpoint = config.endpoints[0].clone();
        endpoint.current_model = Some(current.to_string());
        let observations = with_facts("qc05", facts);
        let capacity = capacity_for(&config, &endpoint, &observations);
        resources_for(&config, &endpoint, &capacity, &budget, &observations)
    };
    let mut cpu = facts(60, 63.0, 40.0);
    if let Some(current) = cpu.current.as_mut() {
        current.generation_tps = Some(0.4);
        current.prompt_tps = Some(1.0);
    }
    let calibrated = resources(cpu.clone(), "qwen3.5:9b");
    assert!(calibrated.generation_calibration < 1.0, "{calibrated:?}");
    // sm01: the 9B on the GPU with 8 GiB of host buffers, 46 tok/s.
    let mut gpu = cpu.clone();
    if let Some(current) = gpu.current.as_mut() {
        current.rss_gib = Some(8.65);
        current.vram_gib = Some(5.33);
        current.generation_tps = Some(46.0);
        current.prompt_tps = Some(590.0);
    }
    let offloaded = resources(gpu, "qwen3.5:9b");
    assert_eq!(offloaded.generation_calibration, 1.0);
    assert_eq!(offloaded.prompt_calibration, 1.0);
    // A MoE incumbent reads only its active share per token.
    let mut moe = cpu;
    if let Some(current) = moe.current.as_mut() {
        current.rss_gib = Some(21.6);
        current.generation_tps = Some(13.8);
    }
    let sparse = resources(moe, "qwen4:35b-a3b");
    assert_eq!(sparse.generation_calibration, 1.0);
}

#[test]
fn a_slow_host_still_rotates_and_only_a_measurement_marks_it_unusable() {
    // An estimate below the routing floor never blocks the newer model.
    let mut slow = endpoint("slow", 30.0, "qwen3.5:9b");
    slow.storage = StorageClass::Nvme;
    slow.memory_bandwidth_gbps = Some(0.5);
    // A host whose current unit measures 0.3 tok/s and 20 tok/s prompts.
    let measured = endpoint("measured", 60.0, "qwen3.5:9b");
    let config = config_with(vec![slow, measured]);
    let mut facts_measured = facts(60, 63.0, 50.0);
    if let Some(current) = facts_measured.current.as_mut() {
        current.generation_tps = Some(0.3);
        current.prompt_tps = Some(20.0);
    }
    let plan = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("measured", facts_measured),
    );
    let slow = plan.host("slow").unwrap();
    assert_eq!(slow.action, PlanAction::Rotate);
    let speed = slow.desired.as_ref().unwrap().speed.as_ref().unwrap();
    assert!(
        speed.generation_tps < config.policy.unusable_below_tokens_per_second,
        "{speed:?}"
    );
    let routing = slow.routing.as_ref().unwrap();
    assert!(routing.usable, "an estimate never marks unusable");
    let measured = plan.host("measured").unwrap();
    assert_eq!(measured.action, PlanAction::Rotate);
    assert_eq!(desired(&plan, "measured").model_id, "Qwen/Qwen4-35B-A3B");
    let routing = measured.routing.as_ref().unwrap();
    assert!(!routing.usable);
    assert_eq!(routing.weight_hint, 0.0);
    assert!(!routing.prefill_heavy_ok);
    assert_eq!(routing.basis, SpeedBasis::Measured);
    assert!(
        routing.reason.contains("not a rollback"),
        "{}",
        routing.reason
    );
}

#[test]
fn a_smaller_newer_model_needs_an_eval_to_replace_a_bigger_one() {
    let mut catalog = qwen4_catalog();
    catalog.families[0].models.insert(
        0,
        model("Qwen/Qwen5-14B-A2B", (5, 0), vec![quant("Q8_0", 15.0)]),
    );
    let config = config_with(vec![endpoint("n1sdp", 60.0, "qwen4:35b-a3b")]);
    let guarded = plan(&config, Some(&catalog), &none());
    let host = guarded.host("n1sdp").unwrap();
    assert_eq!(host.action, PlanAction::Keep);
    assert!(
        host.considered.iter().any(|note| note.contains("smaller")),
        "{:?}",
        host.considered
    );
    let mut observations = none();
    observations.add_eval(&eval("qwen4:35b-a3b", 0.8));
    observations.add_eval(&eval("qwen5:14b-a2b", 0.9));
    let proven = plan(&config, Some(&catalog), &observations);
    assert_eq!(desired(&proven, "n1sdp").model_id, "Qwen/Qwen5-14B-A2B");
    let mut disabled = config.clone();
    disabled.policy.prevent_downsize = false;
    let unguarded = plan(&disabled, Some(&catalog), &none());
    assert_eq!(desired(&unguarded, "n1sdp").model_id, "Qwen/Qwen5-14B-A2B");
}

#[test]
fn an_old_llama_cpp_is_an_action_item_not_a_keep() {
    let mut qc02 = endpoint("qc02", 30.0, "qwen3.5:9b");
    qc02.storage = StorageClass::Nvme;
    let config = config_with(vec![qc02]);
    let mut old = facts(60, 63.0, 60.0);
    old.llama_cpp = LlamaCppFacts {
        build: Some(11670),
        ..LlamaCppFacts::default()
    };
    let blocked = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("qc02", old.clone()),
    );
    let host = blocked.host("qc02").unwrap();
    assert_eq!(host.action, PlanAction::Rotate, "newer is still the target");
    assert_eq!(host.blocked_by.as_deref(), Some("llama_cpp"));
    let item = host
        .action_items
        .iter()
        .find(|item| item.kind == "llama_cpp_upgrade")
        .unwrap();
    assert!(item.detail.contains(">= b13141"), "{}", item.detail);
    assert!(item.detail.contains("b11670"), "{}", item.detail);
    assert!(item.detail.contains("centriq2400"), "{}", item.detail);
    assert!(item.detail.contains("qwen4exp"), "{}", item.detail);
    // The estate's b11670 already contains an early `qwen4exp`: the name
    // alone does not make a build new enough.
    let mut early = old.clone();
    early
        .llama_cpp
        .architectures
        .insert("qwen4exp".to_string(), true);
    let still = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("qc02", early.clone()),
    );
    assert_eq!(
        still.host("qc02").unwrap().blocked_by.as_deref(),
        Some("llama_cpp")
    );
    // Without a build number, the architecture check decides.
    let mut knows = early;
    knows.llama_cpp.build = None;
    let ok = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("qc02", knows.clone()),
    );
    assert!(ok.host("qc02").unwrap().blocked_by.is_none());
    let mut unknown_arch = knows;
    unknown_arch
        .llama_cpp
        .architectures
        .insert("qwen4exp".to_string(), false);
    let missing = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("qc02", unknown_arch),
    );
    let item = &missing.host("qc02").unwrap().action_items;
    assert!(
        item.iter()
            .any(|item| item.detail.contains("does not know the architecture")),
        "{item:?}"
    );
    // New enough: not blocked.
    let mut new = old;
    new.llama_cpp.build = Some(13141);
    let ok = plan(
        &config,
        Some(&qwen4_tiered_catalog()),
        &with_facts("qc02", new),
    );
    assert!(ok.host("qc02").unwrap().blocked_by.is_none());
    assert_ne!(blocked.plan_id, ok.plan_id);
    // Unknown build: an action item, no block.
    let unknown = plan(&config, Some(&qwen4_tiered_catalog()), &none());
    let host = unknown.host("qc02").unwrap();
    assert!(host.blocked_by.is_none());
    assert!(
        host.action_items
            .iter()
            .any(|item| item.kind == "llama_cpp_unknown")
    );
}

/// The rotator never builds: the action item tells the build scheduler
/// which artefact, from which build, and what it costs; which estate hosts
/// could build it beside their running server; and where never.
#[test]
fn a_llama_cpp_upgrade_tells_the_build_scheduler_what_and_where() {
    let mut endpoints = Vec::new();
    for host in ["qc02", "qc03"] {
        let mut centriq = endpoint(host, 30.0, "qwen3.5:9b");
        centriq.storage = StorageClass::Nvme;
        endpoints.push(centriq);
    }
    endpoints.push(endpoint("n1sdp", 30.0, "qwen3.8:27b"));
    endpoints.push(endpoint("sm00", 30.0, "qwen3.5:9b"));
    // n1sdp serves the big advisor.
    endpoints[2].advisor = Some(AdvisorRole::Primary);
    let config = config_with(endpoints);
    let old = |arch: &str, available: f64, page_cache: f64, cpus: u32| {
        let mut host = facts(60, 63.0, available);
        host.llama_cpp = LlamaCppFacts {
            build: Some(11670),
            ..LlamaCppFacts::default()
        };
        host.cpu = CpuFacts {
            arch: arch.to_string(),
            logical_cpus: Some(cpus),
            load_5m: Some(1.0),
            ..CpuFacts::default()
        };
        host.current.as_mut().unwrap().rss_file_gib = Some(page_cache);
        host
    };
    let mut observations = none();
    observations
        .facts
        .insert("qc02".to_string(), old("aarch64", 60.0, 5.0, 24));
    observations
        .facts
        .insert("qc03".to_string(), old("aarch64", 60.0, 5.0, 24));
    // n1sdp: 12 GiB available, 4 of it the running server's page cache.
    observations
        .facts
        .insert("n1sdp".to_string(), old("aarch64", 12.0, 4.0, 4));
    observations
        .facts
        .insert("sm00".to_string(), old("x86_64", 40.0, 2.0, 32));
    let plan = plan(&config, Some(&qwen4_tiered_catalog()), &observations);
    let item = plan
        .host("qc02")
        .unwrap()
        .action_items
        .iter()
        .find(|item| item.kind == "llama_cpp_upgrade")
        .unwrap();
    let build = item.build.as_ref().expect("a build request");
    assert_eq!(build.target, "centriq2400");
    assert_eq!(build.arch, "aarch64");
    assert!(!build.cuda);
    assert_eq!(build.min_build, Some(13141));
    assert_eq!(build.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(
        (build.est_cores, build.est_peak_ram_gib, build.min_ram_gib),
        (4, 5.0, 2.0)
    );
    assert!(
        build
            .cross_compile
            .as_deref()
            .unwrap()
            .contains("-mcpu=falkor")
    );
    assert_eq!(build.never_on, vec!["qc*".to_string()]);
    assert!(item.detail.contains("never on qc*"), "{}", item.detail);
    // Only n1sdp may build it natively (never a qc host, never x86_64):
    // 12 GiB available - 4 page cache - 4 headroom = 4 GiB spare (3 jobs),
    // but it serves the big advisor: at most half its 4 cores, 2 jobs.
    let builders: Vec<&str> = build
        .native_builders
        .iter()
        .map(|builder| builder.host.as_str())
        .collect();
    assert_eq!(builders, vec!["n1sdp"]);
    let n1sdp = &build.native_builders[0];
    assert_eq!(
        (n1sdp.spare_ram_gib, n1sdp.jobs, n1sdp.fits_now),
        (4.0, 2, true)
    );
    assert_eq!(n1sdp.basis, Basis::Measured);
    // Round 2: spare CPU counts too (4 threads, load 1.0: 3 spare).
    assert_eq!(
        (n1sdp.cores, n1sdp.spare_cores, n1sdp.advisor),
        (Some(4), Some(2), true)
    );
    let builders_with = |load_5m: Option<f64>, role: AdvisorRole| {
        let mut config = config.clone();
        config.endpoints[2].advisor = Some(role);
        let mut observations = observations.clone();
        let n1sdp = observations.facts.get_mut("n1sdp").unwrap();
        n1sdp.cpu.load_5m = load_5m;
        n1sdp.cpu.load_1m = None;
        super::plan(&config, Some(&qwen4_tiered_catalog()), &observations)
            .builds
            .into_iter()
            .find(|build| build.target == "centriq2400")
            .unwrap()
            .native_builders
    };
    // Not an advisor: every measured spare core (4 threads, load 1.0).
    let other = builders_with(Some(1.0), AdvisorRole::NotAdvisor);
    assert_eq!((other[0].spare_cores, other[0].jobs), (Some(3), 3));
    // A busy host gets fewer jobs, never all its cores.
    let busy = builders_with(Some(2.6), AdvisorRole::Primary);
    assert_eq!((busy[0].spare_cores, busy[0].jobs), (Some(1), 1));
    // An advisor host without a free core (or unmeasured) is no builder.
    assert!(builders_with(Some(3.5), AdvisorRole::Primary).is_empty());
    assert!(builders_with(None, AdvisorRole::Member).is_empty());
    // Another host with unknown load is listed but given no jobs.
    let unknown = builders_with(None, AdvisorRole::NotAdvisor);
    assert_eq!((unknown[0].spare_cores, unknown[0].jobs), (None, 0));
    assert!(!unknown[0].fits_now);
    assert!(
        unknown[0].note.contains("spare CPU unknown"),
        "{}",
        unknown[0].note
    );
    // One plan-level request per target, naming every host that waits.
    let centriq: Vec<&BuildRequest> = plan
        .builds
        .iter()
        .filter(|build| build.target == "centriq2400")
        .collect();
    assert_eq!(centriq.len(), 1);
    assert_eq!(centriq[0].hosts, vec!["qc02", "qc03"]);

    // A CUDA build costs several times more: it does not fit in n1sdp's
    // 4 GiB, so it is cross-compiled (or built) elsewhere.
    let gpu = |arch: &str| Capacity {
        gpu: true,
        arch: arch.to_string(),
        ..Capacity::default()
    };
    let cuda = build_request(
        &config,
        &config.endpoints[2],
        &gpu("aarch64"),
        Some(13141),
        None,
    );
    assert_eq!(cuda.target, "neoverse-n1-cuda");
    assert!(cuda.cuda);
    assert_eq!(
        (cuda.est_cores, cuda.est_peak_ram_gib, cuda.min_ram_gib),
        (4, 14.0, 5.0)
    );
    assert!(cuda.cross_compile.as_deref().unwrap().contains("CUDA"));
    assert_eq!(config.llama_cpp.build_cuda.jobs_within(4.0, 4), 0);
    assert_eq!(config.llama_cpp.build_cuda.jobs_within(11.0, 4), 3);
    assert_eq!(config.llama_cpp.build_cpu.jobs_within(40.0, 2), 2);
    // Never more jobs than spare cores, and none without one.
    assert_eq!(config.llama_cpp.build_cpu.jobs_within(40.0, 1), 1);
    assert_eq!(config.llama_cpp.build_cpu.jobs_within(40.0, 0), 0);
    let sm00 = build_request(
        &config,
        &config.endpoints[3],
        &gpu("x86_64"),
        Some(13141),
        None,
    );
    assert_eq!(sm00.target, "broadwell-cuda");
    assert_eq!(sm00.arch, "x86_64");
    assert!(sm00.cross_compile.is_none());
    assert!(config.llama_cpp.never_builds_on("qc05"));
    assert!(!config.llama_cpp.never_builds_on("n1sdp"));
}

fn two_vendor_catalog() -> Catalog {
    let mut catalog = qwen4_catalog();
    catalog.families.push(FamilyCatalog {
        family: "gemma".to_string(),
        models: vec![model_in(
            "gemma",
            "google/gemma-4-31B-it",
            (4, 0),
            vec![quant("Q8_0", 33.0)],
        )],
        skipped: Vec::new(),
    });
    catalog
}

fn two_vendor_config() -> ModelRotationConfig {
    let mut config = ModelRotationConfig {
        endpoints: vec![endpoint("big", 60.0, "qwen3.5:9b")],
        ..ModelRotationConfig::default()
    };
    config.families.push(RotationFamilyConfig {
        name: "gemma".to_string(),
        ..RotationFamilyConfig::default()
    });
    config.normalize().unwrap();
    config
}

#[test]
fn vendors_are_compared_but_not_switched_by_default() {
    let config = two_vendor_config();
    assert!(!config.policy.cross_family.switch);
    let catalog = two_vendor_catalog();
    let reported = plan(&config, Some(&catalog), &none());
    let host = reported.host("big").unwrap();
    assert_eq!(desired(&reported, "big").model_id, "Qwen/Qwen4-35B-A3B");
    let roles: Vec<&str> = host
        .comparison
        .iter()
        .map(|row| row.role.as_str())
        .collect();
    assert!(roles.contains(&"current") && roles.contains(&"pick"));
    let challenger = host
        .comparison
        .iter()
        .find(|row| row.role == "challenger")
        .unwrap();
    assert_eq!(challenger.family, "gemma");
    assert!(challenger.fits && challenger.combined.is_none());
    assert!(
        reported
            .notes
            .iter()
            .any(|note| note.contains("cross_family.switch")),
        "{:?}",
        reported.notes
    );
    // Gail's own eval says Gemma is better: still reported, not switched.
    let gemma_alias = &catalog.families[1].models[0].alias;
    let mut observations = none();
    observations.add_eval(&eval("qwen4:35b-a3b", 0.7));
    observations.add_eval(&eval(gemma_alias, 0.95));
    let better = plan(&config, Some(&catalog), &observations);
    let host = better.host("big").unwrap();
    assert_eq!(host.family, "qwen");
    assert!(
        host.considered
            .iter()
            .any(|note| note.contains("cross-family switching is off")),
        "{:?}",
        host.considered
    );
    let best = &host.comparison[0];
    assert_eq!(best.family, "gemma", "{:?}", host.comparison);
}

#[test]
fn an_enabled_cross_family_switch_needs_a_margin_on_gails_own_eval() {
    let mut config = two_vendor_config();
    config.policy.cross_family.switch = true;
    let catalog = two_vendor_catalog();
    let gemma_alias = catalog.families[1].models[0].alias.clone();
    // Public scores alone never switch.
    let mut public = catalog.clone();
    public.families[1].models[0].public_evals = vec![crate::model_rotation::catalog::PublicEval {
        benchmark: "mmlu-pro".to_string(),
        metric: "accuracy".to_string(),
        value: 95.0,
        verified: true,
    }];
    let plan_public = plan(&config, Some(&public), &none());
    assert_eq!(plan_public.host("big").unwrap().family, "qwen");
    // Within the margin: no switch.
    let mut close = none();
    close.add_eval(&eval("qwen4:35b-a3b", 0.8));
    close.add_eval(&eval(&gemma_alias, 0.8));
    let plan_close = plan(&config, Some(&catalog), &close);
    assert_eq!(plan_close.host("big").unwrap().family, "qwen");
    // Clearly better on Gail's eval: switch.
    let mut clear = none();
    clear.add_eval(&eval("qwen4:35b-a3b", 0.6));
    clear.add_eval(&eval(&gemma_alias, 0.95));
    let plan_clear = plan(&config, Some(&catalog), &clear);
    let host = plan_clear.host("big").unwrap();
    assert_eq!(host.family, "gemma");
    assert_eq!(
        desired(&plan_clear, "big").model_id,
        "google/gemma-4-31B-it"
    );
    assert!(
        host.reason.contains("switching families"),
        "{}",
        host.reason
    );
}

#[test]
fn a_candidate_that_failed_here_waits_for_a_new_revision() {
    let config = config_with(vec![endpoint("big", 60.0, "qwen3.5:4b")]);
    let mut observations = none();
    observations.failures.insert(
        "big".to_string(),
        vec![FailedCandidate {
            repo: "ggml-org/Qwen4-35B-A3B-GGUF".to_string(),
            revision: Some("rev".to_string()),
            quant: "Q8_0".to_string(),
            kind: "canary_failed".to_string(),
            detail: "would not load".to_string(),
            at_unix: NOW - 60,
        }],
    );
    let plan_failed = plan(&config, Some(&qwen4_catalog()), &observations);
    assert_eq!(desired(&plan_failed, "big").quant, "Q4_K_M");
    assert!(
        plan_failed
            .host("big")
            .unwrap()
            .considered
            .iter()
            .any(|note| note.contains("failed here")),
    );
    // A new revision is tried again.
    let mut newer = qwen4_catalog();
    newer.families[0].models[0].gguf.as_mut().unwrap().revision = Some("rev2".to_string());
    let plan_new = plan(&config, Some(&newer), &observations);
    assert_eq!(desired(&plan_new, "big").quant, "Q8_0");
}

/// Qwen4-35B-A3B's KV geometry as read from the real header.
fn qwen4_kv() -> crate::model_rotation::gguf::KvGeometry {
    crate::model_rotation::gguf::KvGeometry {
        attention_layers: 10,
        head_count_kv: 2,
        key_length: 256,
        value_length: 256,
        indexer_key_length: 128,
        recurrent_layers: 30,
        recurrent_state_bytes_per_layer: 2_195_456,
    }
}

fn qwen4_catalog_with_kv() -> Catalog {
    let mut catalog = qwen4_tiered_catalog();
    let q4 = catalog.families[0].models[0]
        .gguf
        .as_mut()
        .unwrap()
        .quants
        .iter_mut()
        .find(|quant| quant.quant == "Q4_K_M")
        .unwrap();
    q4.tensors.as_mut().unwrap().kv = Some(qwen4_kv());
    catalog
}

fn serving(ctx: u32, parallel: u32) -> crate::model_rotation::facts::ServeShape {
    crate::model_rotation::facts::ServeShape {
        ctx_size: Some(ctx),
        parallel: Some(parallel),
        ..Default::default()
    }
}

/// Finding 1: bytes already downloaded for the candidate are allotted to
/// it, so a deferred swap does not flip the plan to Keep and strand them.
#[test]
fn a_partly_downloaded_candidate_does_not_count_against_its_own_disk() {
    let config = config_with(vec![endpoint("qc02", 60.0, "qwen3.5:9b")]);
    let mut host_facts = facts(60, 125.7, 100.0);
    host_facts.disk_free_gib = Some(14.0);
    let without = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", host_facts.clone()),
    );
    assert_eq!(
        without.host("qc02").unwrap().action,
        PlanAction::Keep,
        "14 GiB free holds no candidate from scratch"
    );
    let size = (30.6 * GIB as f64) as u64;
    host_facts.stored = vec![crate::model_rotation::facts::StoredModel {
        repo: "ggml-org/Qwen4-35B-A3B-GGUF".to_string(),
        revision: "rev".to_string(),
        files: [("M-Q4_K_M.gguf".to_string(), size - 3 * GIB)].into(),
        managed: true,
        wanted_unix: Some(NOW),
    }];
    let with = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", host_facts.clone()),
    );
    let desired = desired(&with, "qc02");
    assert_eq!(desired.quant, "Q4_K_M", "3 GiB to go + 10 GiB margin fits");
    // Another revision's bytes are not this candidate's.
    host_facts.stored[0].revision = "old".to_string();
    let other = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", host_facts),
    );
    assert_eq!(other.host("qc02").unwrap().action, PlanAction::Keep);
}

/// Finding 5: with the unit down (no MainPID) MemAvailable already holds
/// its memory; the configured resident figure is not added again.
#[test]
fn a_stopped_unit_releases_nothing_on_top_of_mem_available() {
    let mut config = config_with(vec![RotationEndpointConfig {
        ram_budget_gib: None,
        current_resident_gib: 6.0,
        ..endpoint("qc02", 0.0, "qwen3.5:9b")
    }]);
    config.normalize().unwrap();
    let headroom = config.memory_headroom_gib;
    let mut stopped = facts(60, 125.7, 30.0);
    stopped.current = None;
    let plan_stopped = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", stopped),
    );
    assert_eq!(
        plan_stopped.host("qc02").unwrap().budget.ram_gib,
        round1(30.0 - headroom)
    );
    // A running unit gives back its anonymous memory (6.0 GiB here).
    let running = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", facts(60, 125.7, 30.0)),
    );
    assert_eq!(
        running.host("qc02").unwrap().budget.ram_gib,
        round1(30.0 + 6.0 - headroom)
    );
}

/// Endpoint review: without a configured budget the budget never exceeds
/// installed memory less headroom, nor the policy ceiling.
#[test]
fn unbudgeted_endpoints_are_capped_by_installed_memory_and_policy() {
    let config = config_with(vec![RotationEndpointConfig {
        ram_budget_gib: None,
        ..endpoint("qc02", 0.0, "qwen3.5:9b")
    }]);
    let headroom = config.memory_headroom_gib;
    // available + released (64 + 6) would exceed installed (64).
    let full = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", facts(60, 64.0, 64.0)),
    );
    assert_eq!(
        full.host("qc02").unwrap().budget.ram_gib,
        round1(64.0 - headroom)
    );
    // A report claiming 64 TiB is held to the policy ceiling.
    let huge = plan(
        &config,
        Some(&qwen4_catalog()),
        &with_facts("qc02", facts(60, 65_536.0, 65_536.0)),
    );
    assert_eq!(
        huge.host("qc02").unwrap().budget.ram_gib,
        config.policy.max_ram_budget_gib
    );
}

/// Finding 6: the KV cache comes from the production context, sequences
/// and the model's KV geometry, not a fixed 2 GiB.
#[test]
fn kv_cache_follows_the_production_context_and_geometry() {
    let config = config_with(vec![endpoint("qc02", 40.0, "qwen3.5:9b")]);
    let catalog = qwen4_catalog_with_kv();
    let estimate_at = |ctx: u32, parallel: u32| {
        let mut host_facts = facts(60, 125.7, 100.0);
        host_facts.serve = Some(serving(ctx, parallel));
        let plan = plan(&config, Some(&catalog), &with_facts("qc02", host_facts));
        let desired = desired(&plan, "qc02").clone();
        assert_eq!(desired.quant, "Q4_K_M");
        desired.estimate
    };
    let small = estimate_at(4096, 1);
    let large = estimate_at(262_144, 4);
    // 23 040 B/token at f16 over 262 144 tokens, plus 30 recurrent layers
    // of ~2.1 MiB for each of 4 sequences: ~5.9 GiB.
    assert!(
        (5.7..6.1).contains(&large.kv_cache_gib),
        "{}",
        large.kv_cache_gib
    );
    assert!(small.kv_cache_gib < 0.3, "{}", small.kv_cache_gib);
    assert!(
        large.ram_gib - small.ram_gib > 5.0,
        "{} vs {}",
        large.ram_gib,
        small.ram_gib
    );
    // The shape is reported in the capacity.
    let mut host_facts = facts(60, 125.7, 100.0);
    host_facts.serve = Some(serving(32_768, 2));
    let plan = plan(&config, Some(&catalog), &with_facts("qc02", host_facts));
    let capacity = plan.host("qc02").unwrap().capacity.clone().unwrap();
    assert_eq!((capacity.ctx_size, capacity.parallel), (32_768, 2));
    assert_eq!(capacity.basis.kv, Basis::Measured);
}

/// Finding 6: a canary measured at `-c 4096 --parallel 1` is not the
/// production footprint: the production KV difference is added.
#[test]
fn a_canary_measurement_gets_the_production_kv_added() {
    let config = config_with(vec![endpoint("qc02", 40.0, "qwen3.5:9b")]);
    let catalog = qwen4_catalog_with_kv();
    let status = HostStatus {
        host: "qc02".to_string(),
        desired_alias: Some("qwen4:35b-a3b".to_string()),
        desired_repo: Some("ggml-org/Qwen4-35B-A3B-GGUF".to_string()),
        desired_quant: Some("Q4_K_M".to_string()),
        canary: Some(CanaryReport {
            passed: true,
            mmap: true,
            resident_gib: Some(20.0),
            ctx_size: Some(4096),
            parallel: Some(1),
            ..CanaryReport::default()
        }),
        facts: Some({
            let mut host_facts = facts(60, 125.7, 100.0);
            host_facts.serve = Some(serving(262_144, 4));
            host_facts
        }),
        ..HostStatus::default()
    };
    let mut observations = Observations::from_statuses([&status], NOW);
    observations.now_unix = NOW;
    let plan = plan(&config, Some(&catalog), &observations);
    let desired = desired(&plan, "qc02");
    assert_eq!(desired.estimate.basis, EstimateBasis::Measured);
    assert!(
        (25.4..26.2).contains(&desired.estimate.ram_gib),
        "20 GiB measured + ~5.75 GiB more KV: {}",
        desired.estimate.ram_gib
    );
}

/// Finding 8: an incumbent of unknown generation is never replaced (it
/// may be newer or bigger than anything planned); only reported.
#[test]
fn an_unknown_current_generation_is_kept_and_reported() {
    let mut unknown = endpoint("qc02", 60.0, "my-finetune");
    unknown.current_model = Some("my-finetune".to_string());
    let mut unset = endpoint("qc03", 60.0, "x");
    unset.current_model = None;
    let config = config_with(vec![unknown, unset]);
    let unknown_plan = plan(&config, Some(&qwen4_catalog()), &none());
    for host in ["qc02", "qc03"] {
        let entry = unknown_plan.host(host).unwrap();
        assert_eq!(entry.action, PlanAction::Keep, "{host}: {}", entry.reason);
        assert!(entry.desired.is_none(), "{host}");
        assert!(
            entry
                .action_items
                .iter()
                .any(|item| item.kind == "current_model_unknown"),
            "{host}: {:?}",
            entry.action_items
        );
    }
    // A served alias with a known generation is enough.
    let mut served = facts(60, 125.7, 100.0);
    served.current.as_mut().unwrap().models = vec!["qwen3.5:9b".to_string()];
    let plan = plan(&config, Some(&qwen4_catalog()), &with_facts("qc03", served));
    assert_eq!(plan.host("qc03").unwrap().action, PlanAction::Rotate);
}

/// Round 2, item 5: an endpoint without an advisor role is named in the
/// plan, since Gail grants no rotation lease until every endpoint has one.
#[test]
fn unset_advisor_roles_are_named_in_the_plan() {
    let mut endpoints = vec![
        endpoint("qc02", 30.0, "qwen3.5:9b"),
        endpoint("qc03", 30.0, "qwen3.5:9b"),
    ];
    endpoints[1].advisor = None;
    let config = config_with(endpoints);
    let plan = plan(&config, Some(&qwen4_catalog()), &none());
    let unset: Vec<&str> = plan
        .hosts
        .iter()
        .filter(|host| {
            host.action_items
                .iter()
                .any(|item| item.kind == "advisor_role_unset")
        })
        .map(|host| host.host.as_str())
        .collect();
    assert_eq!(unset, vec!["qc03"]);
    assert!(
        plan.notes
            .iter()
            .any(|note| note.contains("advisor roles unset for qc03")),
        "{:?}",
        plan.notes
    );
    assert!(!plan.vendors_stale);
}

/// Round 2, vendor item: a ranking older than `stale_after_days` is marked
/// stale in the plan.
#[test]
fn a_stale_vendor_ranking_is_marked_in_the_plan() {
    let config = config_with(vec![endpoint("qc02", 30.0, "qwen3.5:9b")]);
    let mut observations = none();
    observations.vendors = Some(crate::model_rotation::vendors::VendorReport {
        fetched_at: "2026-12-01T00:00:00Z".to_string(),
        fetched_at_unix: NOW - 8 * 86_400,
        ..Default::default()
    });
    let plan = plan(&config, Some(&qwen4_catalog()), &observations);
    assert!(plan.vendors_stale);
    assert!(
        plan.notes.iter().any(|note| note.contains("stale")),
        "{:?}",
        plan.notes
    );
    observations.vendors.as_mut().unwrap().fetched_at_unix = NOW - 86_400;
    assert!(!plan_fresh(&config, &observations));
}

fn plan_fresh(config: &ModelRotationConfig, observations: &Observations) -> bool {
    plan(config, Some(&qwen4_catalog()), observations).vendors_stale
}
