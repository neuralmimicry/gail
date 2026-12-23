//! Per-tier fit and speed model.
//!
//! A mixture-of-experts model touches only part of itself per token, but
//! llama.cpp keeps every expert addressable, so "3B active of 35B" cuts
//! compute and bandwidth per token, not the total footprint. Measured on
//! n1sdp, Qwen4-35B-A3B Q4_K_M holds 18.0 GiB of RAM (14.6 of it mapped file
//! pages) plus 14.2 GiB of VRAM; the dense 9B it replaced held 5.9 GiB. What
//! the active subset does buy is placement freedom:
//!
//! * dense tensors, the output head and the KV cache go on the GPU first
//!   (a few GiB), then whole layers of experts while VRAM lasts; the rest of
//!   the experts stay in RAM (`--n-cpu-moe`, or `--fit` on new builds);
//! * on SSD/NVMe, lazily read tables (the 10.7 GiB per-layer n-gram table)
//!   and rarely routed ("cold") experts may page from disk through mmap;
//! * on an HDD (or unknown storage) everything a model touches must stay in
//!   RAM or page cache, because random reads cost milliseconds each.
//!
//! The speed model divides the bytes read per token by the bandwidth of the
//! tier holding them. For prompts, experts held on the CPU either stream over
//! PCIe once per micro-batch (llama.cpp's op offload) or are multiplied on
//! the CPU (`--no-op-offload`); the faster of the two is chosen, which is
//! why an x1 riser matters. Estimates choose arguments and steer routing;
//! they never block an upgrade, and measurements replace them.

use serde::{Deserialize, Serialize};

use super::{GIB, StorageClass, TieringConfig, gguf::TensorClasses};

/// What one host offers a model, after budgets and reserves.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HostResources {
    pub ram_budget_gib: f64,
    pub vram_budget_gib: f64,
    pub vram_reserve_gib: f64,
    pub gpu: bool,
    pub storage: StorageClass,
    pub kv_cache_gib: f64,
    /// Effective bandwidths, GB/s.
    pub cpu_bandwidth_gbps: f64,
    pub vram_bandwidth_gbps: f64,
    pub pcie_gbps: f64,
    /// Effective matmul throughput.
    pub cpu_gflops: f64,
    pub gpu_tflops: f64,
    /// The host's llama.cpp supports `--fit`.
    pub fit_args: bool,
    /// Measured / predicted generation speed of the incumbent (1 = none).
    pub generation_calibration: f64,
    /// Measured / predicted prompt speed of the incumbent (1 = none).
    pub prompt_calibration: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Placement {
    /// Dense tensors, output head and KV cache on the GPU.
    pub gpu_dense: bool,
    /// Dense models that do not fit: transformer blocks on the GPU.
    pub gpu_blocks: Option<u32>,
    pub gpu_expert_layers: u32,
    pub cpu_expert_layers: u32,
    pub ram_resident_gib: f64,
    pub vram_gib: f64,
    /// Bytes left on disk and paged in when touched (non-rotational only).
    pub paged_from_disk_gib: f64,
    /// Prompts stream CPU-held experts to the GPU (llama.cpp op offload).
    pub op_offload: bool,
    pub ubatch: u32,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpeedBasis {
    /// From the tensor classes and host bandwidths.
    #[default]
    Estimated,
    /// Calibrated against the incumbent's measured speed on this host.
    Calibrated,
    /// Measured on this host (canary, eval or llama-server `/metrics`).
    Measured,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SpeedEstimate {
    pub generation_tps: f64,
    pub prompt_tps: f64,
    pub basis: SpeedBasis,
    /// The largest term of the per-token time.
    pub limited_by: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TierFit {
    pub placement: Placement,
    pub args: Vec<String>,
    pub speed: SpeedEstimate,
    pub notes: Vec<String>,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

fn gb(gib: f64) -> f64 {
    gib * GIB / 1e9
}

pub(crate) fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Bytes per parameter of a file (for FLOP estimates).
fn bytes_per_param(total_bytes: u64, params_b: Option<f64>) -> f64 {
    match params_b {
        Some(params) if params > 0.0 => (total_bytes as f64 / (params * 1e9)).clamp(0.1, 4.0),
        _ => 0.6,
    }
}

/// Default VRAM bandwidth for a GPU name, GB/s.
pub fn vram_bandwidth_for(name: &str) -> f64 {
    let name = name.to_ascii_lowercase();
    let table: [(&str, f64); 12] = [
        ("4090", 1008.0),
        ("3090", 936.0),
        ("4080", 717.0),
        ("a5000", 768.0),
        ("4070", 504.0),
        ("a4000", 448.0),
        ("3070", 448.0),
        ("3060 ti", 448.0),
        ("3060", 360.0),
        ("2000 ada", 224.0),
        ("t4", 320.0),
        ("a2000", 288.0),
    ];
    table
        .iter()
        .find(|(needle, _)| name.contains(needle))
        .map(|(_, bandwidth)| *bandwidth)
        .unwrap_or(300.0)
}

/// Default effective GPU matmul throughput for a GPU name, TFLOP/s.
pub fn gpu_tflops_for(name: &str) -> f64 {
    let name = name.to_ascii_lowercase();
    if name.contains("4090") || name.contains("3090") {
        20.0
    } else if name.contains("3060") || name.contains("2000 ada") || name.contains("a4000") {
        6.0
    } else {
        5.0
    }
}

/// Default effective RAM bandwidth for a CPU architecture, GB/s (the qc
/// and sm hosts run two memory channels per socket).
pub fn cpu_bandwidth_for(arch: &str) -> f64 {
    if arch.contains("aarch64") || arch.contains("arm") {
        15.0
    } else {
        20.0
    }
}

/// Default effective CPU matmul throughput, GFLOP/s.
pub fn cpu_gflops_for(arch: &str, threads: Option<u32>) -> f64 {
    let per_thread = if arch.contains("aarch64") || arch.contains("arm") {
        2.0
    } else {
        4.0
    };
    per_thread * threads.unwrap_or(8).clamp(1, 512) as f64
}

/// Place a model with known tensor classes on a host, or say why it does
/// not fit.
pub fn fit(
    classes: &TensorClasses,
    total_bytes: u64,
    params_b: Option<f64>,
    host: &HostResources,
    config: &TieringConfig,
) -> std::result::Result<TierFit, String> {
    let mut notes = Vec::new();
    let dense = gib(classes.dense_bytes);
    let output = gib(classes.output_bytes);
    let embedding = gib(classes.embedding_bytes);
    let experts = gib(classes.expert_bytes);
    let lazy = gib(classes.lazy_bytes);
    let moe = classes.is_moe();
    let layers = classes.expert_layers.max(1);
    let per_layer = if moe { experts / layers as f64 } else { 0.0 };
    let kv = host.kv_cache_gib;
    let pages = host.storage.pages_well();
    let cold = if pages && moe {
        config.cold_expert_fraction
    } else {
        0.0
    };
    let lazy_hot = if pages { config.lazy_hot_fraction } else { 1.0 };
    let mut placement = Placement {
        ubatch: 512,
        op_offload: true,
        ..Placement::default()
    };
    let gpu_usable = host.gpu && host.vram_budget_gib > 1.0;
    let fixed = dense + output + kv + config.gpu_overhead_gib;
    let blocks = classes.block_count.unwrap_or(1).max(1);
    // Dense share kept on the CPU (blocks not offloaded).
    let mut cpu_dense_share = 1.0;
    if gpu_usable && fixed <= host.vram_budget_gib {
        placement.gpu_dense = true;
        cpu_dense_share = 0.0;
        if moe {
            let room = host.vram_budget_gib - fixed;
            placement.gpu_expert_layers =
                ((room / per_layer).floor().max(0.0) as u32).min(classes.expert_layers);
        }
        placement.vram_gib = fixed + placement.gpu_expert_layers as f64 * per_layer;
    } else if gpu_usable && !moe {
        let per_block = (dense + kv) / blocks as f64;
        let room = host.vram_budget_gib - config.gpu_overhead_gib;
        let on_gpu = ((room / per_block).floor().max(0.0) as u32).min(blocks);
        if on_gpu > 0 {
            placement.gpu_blocks = Some(on_gpu);
            cpu_dense_share = 1.0 - on_gpu as f64 / blocks as f64;
            placement.vram_gib = on_gpu as f64 * per_block + config.gpu_overhead_gib;
        }
    } else if gpu_usable {
        notes.push(format!(
            "dense tensors + KV need {fixed:.1} GiB of VRAM, {:.1} available: CPU only",
            host.vram_budget_gib
        ));
    }
    if moe {
        placement.cpu_expert_layers = classes.expert_layers - placement.gpu_expert_layers;
    }
    let cpu_experts = placement.cpu_expert_layers as f64 * per_layer;
    let cpu_dense = (dense + output + kv) * cpu_dense_share;
    let ram = config.cpu_overhead_gib
        + embedding
        + cpu_dense
        + cpu_experts * (1.0 - cold)
        + lazy * lazy_hot;
    placement.paged_from_disk_gib = round1(cpu_experts * cold + lazy * (1.0 - lazy_hot));
    placement.ram_resident_gib = round1(ram);
    placement.vram_gib = round1(placement.vram_gib);
    if ram > host.ram_budget_gib {
        let storage_note = if pages {
            format!(
                "{} storage pages {:.1} GiB of lazy tables and cold experts",
                host.storage.as_str(),
                placement.paged_from_disk_gib
            )
        } else {
            format!(
                "{} storage: every touched byte must stay resident",
                host.storage.as_str()
            )
        };
        return Err(format!(
            "needs {ram:.1} GiB RAM ({storage_note}; {:.1} GiB VRAM), budget {:.1} GiB",
            placement.vram_gib, host.ram_budget_gib
        ));
    }
    if pages && placement.paged_from_disk_gib > 0.0 {
        notes.push(format!(
            "{:.1} GiB pages from {} on demand (lazy tables, cold experts)",
            placement.paged_from_disk_gib,
            host.storage.as_str()
        ));
    }
    // Generation: bytes per token over the tier that holds them.
    let fraction = classes.expert_active_fraction();
    let gpu_dense_active = if placement.gpu_dense {
        dense + output
    } else {
        (dense + output) * (1.0 - cpu_dense_share)
    };
    let gpu_active = gpu_dense_active + placement.gpu_expert_layers as f64 * per_layer * fraction;
    let cpu_expert_active = cpu_experts * fraction;
    let cpu_active = (dense + output) * cpu_dense_share + cpu_expert_active;
    let mut terms: Vec<(&str, f64)> = Vec::new();
    if gpu_active > 0.0 {
        terms.push((
            "vram bandwidth",
            gb(gpu_active) / host.vram_bandwidth_gbps.max(1.0),
        ));
    }
    if cpu_active > 0.0 {
        terms.push((
            "ram bandwidth",
            gb(cpu_active) / host.cpu_bandwidth_gbps.max(0.5),
        ));
    }
    if cold > 0.0 {
        // Cold experts are, by choice, the rarely routed ones: a routed
        // expert is cold far less often than the cold share of the bytes.
        terms.push((
            "disk paging",
            gb(cpu_expert_active * cold * 0.2) / host.storage.read_gbps(),
        ));
    }
    if lazy > 0.0 && lazy_hot < 1.0 {
        let rows = classes.lazy_rows_per_token.unwrap_or(16) as f64;
        terms.push((
            "lazy table reads",
            rows * (1.0 - lazy_hot) * host.storage.random_read_seconds(),
        ));
    }
    let time: f64 = terms.iter().map(|(_, seconds)| seconds).sum();
    let efficiency = if moe {
        config.moe_efficiency
    } else {
        config.dense_efficiency
    };
    let generation_tps = if time > 0.0 {
        efficiency * host.generation_calibration.max(0.01) / time
    } else {
        0.0
    };
    let generation_limit = terms
        .iter()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map(|(name, _)| name.to_string())
        .unwrap_or_default();
    // Prompts: compute per token, plus streaming CPU-held experts over PCIe
    // once per micro-batch when op offload is on.
    let bpp = bytes_per_param(total_bytes, params_b);
    let flops = |active_gib: f64| 2.0 * gb(active_gib) * 1e9 / bpp;
    let gpu_tflops = host.gpu_tflops.max(0.1) * 1e12;
    let cpu_flops = host.cpu_gflops.max(1.0) * 1e9;
    let mut prompt_limit = "cpu compute".to_string();
    let prompt_time = if !placement.gpu_dense && placement.gpu_blocks.is_none() {
        flops(cpu_active) / cpu_flops
    } else if moe && placement.cpu_expert_layers > 0 {
        let gpu_part = flops(gpu_active) / gpu_tflops;
        let no_offload = gpu_part + flops(cpu_expert_active) / cpu_flops;
        let headroom = (host.vram_budget_gib - placement.vram_gib).max(0.0);
        let mut best = (no_offload, false, 512u32);
        for ubatch in [512u32, 1024, 2048] {
            // Compute buffers grow with the micro-batch.
            let extra = (ubatch - 512) as f64 / 512.0 * 0.25;
            if extra > headroom {
                continue;
            }
            let transfer = gb(cpu_experts) / host.pcie_gbps.max(0.05) / ubatch as f64;
            let offload = gpu_part + flops(cpu_expert_active) / gpu_tflops + transfer;
            if offload < best.0 {
                best = (offload, true, ubatch);
            }
        }
        placement.op_offload = best.1;
        placement.ubatch = best.2;
        prompt_limit = if best.1 {
            "pcie expert streaming".to_string()
        } else {
            "cpu expert compute (--no-op-offload)".to_string()
        };
        best.0
    } else {
        prompt_limit = "gpu compute".to_string();
        flops(gpu_active) / gpu_tflops + flops(cpu_active) / cpu_flops
    };
    let prompt_tps = if prompt_time > 0.0 {
        host.prompt_calibration.max(0.01) / prompt_time
    } else {
        0.0
    };
    let calibrated = host.generation_calibration != 1.0 || host.prompt_calibration != 1.0;
    let speed = SpeedEstimate {
        generation_tps: round1(generation_tps),
        prompt_tps: round1(prompt_tps),
        basis: if calibrated {
            SpeedBasis::Calibrated
        } else {
            SpeedBasis::Estimated
        },
        limited_by: format!("generation: {generation_limit}; prompt: {prompt_limit}"),
    };
    let args = llama_args(&placement, host, moe);
    Ok(TierFit {
        placement,
        args,
        speed,
        notes,
    })
}

/// `llama-server` placement arguments for a fit.
fn llama_args(placement: &Placement, host: &HostResources, moe: bool) -> Vec<String> {
    let mut args = Vec::new();
    if !placement.gpu_dense && placement.gpu_blocks.is_none() {
        if host.gpu {
            args.extend(["-ngl".to_string(), "0".to_string()]);
        }
        return args;
    }
    if host.fit_args {
        let margin_mib = (host.vram_reserve_gib.max(0.5) * 1024.0).round() as u64;
        args.extend([
            "--fit".to_string(),
            "on".to_string(),
            "--fit-target".to_string(),
            margin_mib.to_string(),
        ]);
    } else if let Some(blocks) = placement.gpu_blocks {
        args.extend(["-ngl".to_string(), blocks.to_string()]);
    } else {
        args.extend(["-ngl".to_string(), "999".to_string()]);
        if moe && placement.cpu_expert_layers > 0 {
            args.extend([
                "--n-cpu-moe".to_string(),
                placement.cpu_expert_layers.to_string(),
            ]);
        }
    }
    if moe && placement.cpu_expert_layers > 0 {
        if !placement.op_offload {
            args.push("--no-op-offload".to_string());
        } else if placement.ubatch != 512 {
            args.extend(["-ub".to_string(), placement.ubatch.to_string()]);
        }
    }
    args
}

/// Predicted speed of a dense model holding `ram_gib` on the CPU and
/// `vram_gib` on the GPU (the incumbent, for calibration).
pub fn dense_speed(
    ram_gib: f64,
    vram_gib: f64,
    params_b: Option<f64>,
    host: &HostResources,
    config: &TieringConfig,
) -> (f64, f64) {
    let time = gb(vram_gib) / host.vram_bandwidth_gbps.max(1.0)
        + gb(ram_gib) / host.cpu_bandwidth_gbps.max(0.5);
    let generation = if time > 0.0 {
        config.dense_efficiency / time
    } else {
        0.0
    };
    let total = ram_gib + vram_gib;
    let params = params_b
        .filter(|params| *params > 0.0)
        .unwrap_or(total / 0.6 * GIB / 1e9);
    let flops = 2.0 * params * 1e9;
    let gpu_share = if total > 0.0 { vram_gib / total } else { 0.0 };
    let prompt_time = flops * gpu_share / (host.gpu_tflops.max(0.1) * 1e12)
        + flops * (1.0 - gpu_share) / (host.cpu_gflops.max(1.0) * 1e9);
    let prompt = if prompt_time > 0.0 {
        1.0 / prompt_time
    } else {
        0.0
    };
    (generation, prompt)
}

/// Speed of a model without tensor classes: the whole file read per token
/// (scaled by the active share of a MoE name), on the CPU unless it fits on
/// the GPU.
pub fn whole_file_speed(
    weights_gib: f64,
    params_b: Option<f64>,
    active_params_b: Option<f64>,
    ram_gib: f64,
    vram_gib: f64,
    host: &HostResources,
    config: &TieringConfig,
) -> SpeedEstimate {
    let active_share = match (active_params_b, params_b) {
        (Some(active), Some(total)) if total > 0.0 => (active / total).clamp(0.01, 1.0),
        _ => 1.0,
    };
    let share = |part: f64| {
        if weights_gib > 0.0 {
            part / (ram_gib + vram_gib).max(weights_gib)
        } else {
            0.0
        }
    };
    let (generation, prompt) = dense_speed(
        weights_gib * share(ram_gib) * active_share,
        weights_gib * share(vram_gib) * active_share,
        params_b
            .zip(active_params_b)
            .map(|(_, active)| active)
            .or(params_b),
        host,
        config,
    );
    SpeedEstimate {
        generation_tps: round1(generation * host.generation_calibration.max(0.01)),
        prompt_tps: round1(prompt * host.prompt_calibration.max(0.01)),
        basis: SpeedBasis::Estimated,
        limited_by: "whole-file estimate (no tensor classes)".to_string(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tensor classes of Qwen4-35B-A3B Q4_K_M as read from the real
    /// ggml-org header on 23 December 2026.
    pub(crate) fn qwen4_q4km() -> TensorClasses {
        let bytes = |gib: f64| (gib * GIB) as u64;
        TensorClasses {
            architecture: Some("qwen4exp".to_string()),
            dense_bytes: bytes(2.018),
            expert_bytes: bytes(16.875),
            lazy_bytes: bytes(10.729),
            embedding_bytes: bytes(0.503),
            output_bytes: bytes(0.503),
            block_count: Some(40),
            expert_layers: 40,
            expert_count: Some(256),
            expert_used_count: Some(8),
            lazy_rows_per_token: Some(16),
            ..TensorClasses::default()
        }
    }

    pub(crate) const QWEN4_Q4KM_BYTES: u64 = 32_897_838_496;

    fn host(ram: f64, vram: f64, storage: StorageClass) -> HostResources {
        HostResources {
            ram_budget_gib: ram,
            vram_budget_gib: vram,
            vram_reserve_gib: 0.5,
            gpu: vram > 0.0,
            storage,
            kv_cache_gib: 2.0,
            cpu_bandwidth_gbps: 20.0,
            vram_bandwidth_gbps: 360.0,
            pcie_gbps: 12.0,
            cpu_gflops: 64.0,
            gpu_tflops: 6.0,
            fit_args: false,
            generation_calibration: 1.0,
            prompt_calibration: 1.0,
        }
    }

    fn fit_q4(host: &HostResources) -> std::result::Result<TierFit, String> {
        fit(
            &qwen4_q4km(),
            QWEN4_Q4KM_BYTES,
            Some(35.0),
            host,
            &TieringConfig::default(),
        )
    }

    #[test]
    fn hdd_needs_everything_resident_but_nvme_pages_lazy_tables() {
        // CPU-only host with 28 GiB for the model.
        let hdd = fit_q4(&host(28.0, 0.0, StorageClass::Hdd)).unwrap_err();
        assert!(hdd.contains("hdd storage"), "{hdd}");
        let unknown = fit_q4(&host(28.0, 0.0, StorageClass::Unknown)).unwrap_err();
        assert!(unknown.contains("every touched byte"), "{unknown}");
        let nvme = fit_q4(&host(28.0, 0.0, StorageClass::Nvme)).unwrap();
        assert!(
            nvme.placement.ram_resident_gib < 22.0,
            "{:?}",
            nvme.placement
        );
        assert!(nvme.placement.paged_from_disk_gib > 9.0);
        assert!(nvme.args.is_empty(), "CPU host: no placement args");
        // On an HDD it fits only once RAM holds the whole touched set.
        let big_hdd = fit_q4(&host(40.0, 0.0, StorageClass::Hdd)).unwrap();
        assert_eq!(big_hdd.placement.paged_from_disk_gib, 0.0);
        assert!(big_hdd.placement.ram_resident_gib > 30.0);
    }

    #[test]
    fn gpu_hosts_put_dense_and_kv_first_then_expert_layers() {
        // n1sdp-like: 15.5 GiB VRAM, NVMe.
        let mut n1sdp = host(14.0, 15.5, StorageClass::Nvme);
        n1sdp.vram_bandwidth_gbps = 224.0;
        let fit = fit_q4(&n1sdp).unwrap();
        assert!(fit.placement.gpu_dense);
        let gpu_layers = fit.placement.gpu_expert_layers;
        assert!((20..=30).contains(&gpu_layers), "{gpu_layers}");
        assert_eq!(fit.placement.cpu_expert_layers, 40 - gpu_layers);
        assert_eq!(
            fit.args[..3],
            ["-ngl", "999", "--n-cpu-moe"].map(String::from)
        );
        // Generation is VRAM-bound and in the measured ballpark (28 tok/s).
        assert!(
            (15.0..60.0).contains(&fit.speed.generation_tps),
            "{:?}",
            fit.speed
        );
        // Only the dense part and KV on a small GPU: a 3-4 GB VRAM plan
        // (Qwen4 has 10 full-attention layers, so its KV cache is small).
        let mut small_gpu = host(40.0, 4.5, StorageClass::Hdd);
        small_gpu.kv_cache_gib = 0.5;
        let small = fit_q4(&small_gpu).unwrap();
        assert!(small.placement.gpu_dense);
        assert!(small.placement.vram_gib <= 4.5);
        assert!(small.placement.gpu_expert_layers <= 1);
    }

    #[test]
    fn slow_pcie_links_choose_bigger_microbatches_or_cpu_experts() {
        // sm00: RTX 3060 on a Gen3 x1 riser (0.985 GB/s), 7.5 GiB VRAM
        // budget, 2 x E5-2620 v4.
        let mut sm00 = host(40.0, 7.5, StorageClass::Hdd);
        sm00.pcie_gbps = 0.985;
        sm00.cpu_gflops = 128.0;
        sm00.fit_args = true;
        sm00.vram_reserve_gib = 4.0;
        let x1 = fit_q4(&sm00).unwrap();
        assert!(
            x1.args
                .starts_with(&["--fit", "on", "--fit-target", "4096"].map(String::from))
        );
        // Streaming ~12 GiB of experts over x1 at 512 tokens per micro-batch
        // is ~40 tok/s (measured: ~41); the plan picks something faster.
        let x1_streaming_512 =
            512.0 / (gb(x1.placement.cpu_expert_layers as f64 * 16.875 / 40.0) / 0.985);
        assert!(x1.speed.prompt_tps > x1_streaming_512 * 1.5, "{:?}", x1);
        assert!(
            x1.args.contains(&"--no-op-offload".to_string())
                || x1.args.contains(&"-ub".to_string()),
            "{:?}",
            x1.args
        );
        // The same card on x16: streaming wins and the default stays.
        let mut x16 = sm00.clone();
        x16.pcie_gbps = 15.75;
        let x16_fit = fit_q4(&x16).unwrap();
        assert!(x16_fit.placement.op_offload);
        assert!(x16_fit.speed.prompt_tps > x1.speed.prompt_tps);
    }

    #[test]
    fn calibration_scales_estimates_and_is_labelled() {
        let mut slow = host(40.0, 0.0, StorageClass::Nvme);
        let base = fit_q4(&slow).unwrap();
        assert_eq!(base.speed.basis, SpeedBasis::Estimated);
        slow.generation_calibration = 0.25;
        let calibrated = fit_q4(&slow).unwrap();
        assert_eq!(calibrated.speed.basis, SpeedBasis::Calibrated);
        assert!(
            (calibrated.speed.generation_tps - base.speed.generation_tps * 0.25).abs() < 0.2,
            "{} vs {}",
            calibrated.speed.generation_tps,
            base.speed.generation_tps
        );
    }

    #[test]
    fn dense_models_split_blocks_when_vram_is_short() {
        let dense = TensorClasses {
            dense_bytes: (14.0 * GIB) as u64,
            output_bytes: (1.0 * GIB) as u64,
            embedding_bytes: (1.0 * GIB) as u64,
            block_count: Some(48),
            ..TensorClasses::default()
        };
        let fit = fit(
            &dense,
            (16.0 * GIB) as u64,
            Some(27.0),
            &host(40.0, 8.0, StorageClass::Hdd),
            &TieringConfig::default(),
        )
        .unwrap();
        let blocks = fit.placement.gpu_blocks.unwrap();
        assert!(blocks > 0 && blocks < 48, "{blocks}");
        assert_eq!(fit.args, vec!["-ngl".to_string(), blocks.to_string()]);
    }
}
