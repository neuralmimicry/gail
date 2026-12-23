//! Host facts: what the executor measures on every run and reports to Gail,
//! so plans follow the hosts as they are instead of hand-written capacities.
//!
//! Every reading is best effort: a fact that cannot be read is `None`, and
//! the planner falls back to the configured value for it (and says so).
//! Parsers are pure functions over the text of `/proc`, `/sys`, cgroup
//! files, `nvidia-smi` CSV and llama.cpp output, so they are tested without
//! the files.

use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

use super::{GIB, StorageClass, gguf, now_rfc3339};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CgroupFacts {
    /// The unit's cgroup (`/system.slice/llama-cpp.service`).
    pub path: String,
    /// The tightest `memory.max` of the unit and its ancestors, GiB.
    pub memory_max_gib: Option<f64>,
    /// The tightest `memory.high` of the unit and its ancestors, GiB.
    pub memory_high_gib: Option<f64>,
    pub memory_current_gib: Option<f64>,
    /// The cgroup whose limit is tightest.
    pub limited_by: Option<String>,
}

impl CgroupFacts {
    /// The cap the model's RAM (anonymous plus page cache, both charged to
    /// the unit) must fit under.
    pub fn cap_gib(&self) -> Option<f64> {
        match (self.memory_max_gib, self.memory_high_gib) {
            (Some(max), Some(high)) => Some(max.min(high)),
            (max, high) => max.or(high),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StorageFacts {
    pub class: StorageClass,
    /// Block device (`nvme0n1p2`, `sda1`, `dm-3`).
    pub device: Option<String>,
    pub rotational: Option<bool>,
    pub fs_type: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GpuFacts {
    pub index: u32,
    pub name: String,
    pub vram_total_gib: f64,
    pub vram_used_gib: f64,
    pub vram_free_gib: f64,
    pub pcie_gen_current: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width_current: Option<u32>,
    pub pcie_width_max: Option<u32>,
}

impl GpuFacts {
    /// Host-GPU bandwidth of the link as it runs, GB/s. The generation
    /// falls at idle, so the link's maximum generation is used with the
    /// current width (a x1 riser stays x1).
    pub fn pcie_gbps(&self) -> Option<f64> {
        let generation = self.pcie_gen_max.or(self.pcie_gen_current)?;
        let width = self.pcie_width_current.or(self.pcie_width_max)?;
        let per_lane = match generation {
            1 => 0.25,
            2 => 0.5,
            3 => 0.985,
            4 => 1.969,
            5 => 3.938,
            _ => 7.877,
        };
        Some(per_lane * width as f64)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CpuFacts {
    pub arch: String,
    pub model: Option<String>,
    pub logical_cpus: Option<u32>,
    pub load_1m: Option<f64>,
    pub load_5m: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LlamaCppFacts {
    pub binary: String,
    /// Build number (`b13141` → 13141), from `--version` or the path.
    pub build: Option<u32>,
    pub version: Option<String>,
    /// Architectures the plan names, and whether this build knows each.
    pub architectures: BTreeMap<String, bool>,
}

/// The production unit's model as it runs now.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ServedFacts {
    pub models: Vec<String>,
    pub pid: Option<u32>,
    pub rss_gib: Option<f64>,
    pub rss_anon_gib: Option<f64>,
    /// Mapped file pages (mmap'd weights resident in page cache).
    pub rss_file_gib: Option<f64>,
    pub vram_gib: Option<f64>,
    /// `--model` of the running process (never cleaned up).
    pub model_path: Option<String>,
    /// Lifetime averages from llama-server `/metrics`.
    pub generation_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub tokens_predicted_total: Option<f64>,
    pub prompt_tokens_total: Option<f64>,
}

impl ServedFacts {
    /// Total memory the incumbent holds (RAM + VRAM), freed by a swap.
    pub fn resident_gib(&self) -> Option<f64> {
        match (self.rss_gib, self.vram_gib) {
            (None, None) => None,
            (rss, vram) => Some(rss.unwrap_or(0.0) + vram.unwrap_or(0.0)),
        }
    }
}

/// The production shape the KV cache is sized for (`-c`, `--parallel`,
/// `-ctk` / `-ctv` of the executor's `serve_args`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ServeShape {
    pub ctx_size: Option<u32>,
    pub parallel: Option<u32>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
}

/// Read the KV-relevant flags from llama-server arguments.
/// `--model` / `-m` of a llama-server command line.
pub fn parse_model_arg(args: &[String]) -> Option<String> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if let Some(value) = arg.strip_prefix("--model=") {
            return Some(value.to_string());
        }
        if arg == "--model" || arg == "-m" {
            return iter.next().cloned();
        }
    }
    None
}

/// NUL-separated `/proc/<pid>/cmdline`.
pub fn parse_cmdline(raw: &[u8]) -> Vec<String> {
    raw.split(|byte| *byte == 0)
        .filter(|part| !part.is_empty())
        .take(512)
        .map(|part| String::from_utf8_lossy(part).to_string())
        .collect()
}

pub fn parse_serve_shape(args: &[String]) -> ServeShape {
    let mut shape = ServeShape::default();
    let mut iter = args.iter().map(String::as_str).peekable();
    while let Some(arg) = iter.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with('-') => (flag, Some(value)),
            _ => (arg, None),
        };
        let mut value = || {
            inline
                .map(str::to_string)
                .or_else(|| iter.next().map(str::to_string))
        };
        match flag {
            "-c" | "--ctx-size" => {
                // `-c 0` means "the model's training context": unknown here.
                shape.ctx_size = value()
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|ctx| *ctx > 0);
            }
            "-np" | "--parallel" => {
                shape.parallel = value()
                    .and_then(|v| v.parse::<i64>().ok())
                    .filter(|parallel| *parallel > 0)
                    .and_then(|parallel| u32::try_from(parallel).ok());
            }
            "-ctk" | "--cache-type-k" => shape.cache_type_k = value(),
            "-ctv" | "--cache-type-v" => shape.cache_type_v = value(),
            _ => {}
        }
    }
    shape
}

/// Marker the executor writes into every model directory it manages.
pub const MANAGED_MARKER: &str = ".gail-model-rotation";

/// One `<models_dir>/<repo>/<revision>` directory of downloaded files.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StoredModel {
    pub repo: String,
    pub revision: String,
    /// Bytes on disk per file (`.part` downloads counted under their final
    /// name).
    pub files: BTreeMap<String, u64>,
    /// Written by the executor (only such directories are ever removed).
    pub managed: bool,
    /// When the plan last wanted it (the marker's modification time).
    pub wanted_unix: Option<u64>,
}

impl StoredModel {
    pub fn bytes(&self) -> u64 {
        self.files.values().sum()
    }
}

/// The executor's model directories under `models_dir`.
pub fn scan_stored(models_dir: &Path) -> Vec<StoredModel> {
    fn walk(root: &Path, dir: &Path, depth: u32, files: &mut BTreeMap<String, u64>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if meta.is_dir() && depth < 3 {
                walk(root, &entry.path(), depth + 1, files);
            } else if meta.is_file() && files.len() < 128 {
                let Ok(relative) = entry.path().strip_prefix(root).map(Path::to_path_buf) else {
                    continue;
                };
                let name = relative.to_string_lossy().to_string();
                if name.ends_with(".sha256") || name == MANAGED_MARKER {
                    continue;
                }
                let name = name.strip_suffix(".part").unwrap_or(&name).to_string();
                *files.entry(name).or_insert(0) += meta.len();
            }
        }
    }
    let mut stored = Vec::new();
    let Ok(repos) = fs::read_dir(models_dir) else {
        return stored;
    };
    for repo in repos.flatten() {
        let repo_name = repo.file_name().to_string_lossy().to_string();
        if !repo_name.contains("__") || !repo.path().is_dir() {
            continue;
        }
        let Ok(revisions) = fs::read_dir(repo.path()) else {
            continue;
        };
        for revision in revisions.flatten() {
            if stored.len() >= 64 || !revision.path().is_dir() {
                continue;
            }
            let dir = revision.path();
            let mut files = BTreeMap::new();
            walk(&dir, &dir, 0, &mut files);
            let marker = fs::metadata(dir.join(MANAGED_MARKER)).ok();
            stored.push(StoredModel {
                repo: repo_name.replace("__", "/"),
                revision: revision.file_name().to_string_lossy().to_string(),
                files,
                managed: marker.is_some(),
                wanted_unix: marker
                    .and_then(|meta| meta.modified().ok())
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|elapsed| elapsed.as_secs()),
            });
        }
    }
    stored
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HostFacts {
    pub measured_at: String,
    pub measured_at_unix: u64,
    pub mem_total_gib: Option<f64>,
    pub mem_available_gib: Option<f64>,
    pub swap_free_gib: Option<f64>,
    pub cgroup: Option<CgroupFacts>,
    pub models_dir: String,
    pub disk_free_gib: Option<f64>,
    pub storage: StorageFacts,
    pub gpus: Vec<GpuFacts>,
    pub cpu: CpuFacts,
    pub llama_cpp: LlamaCppFacts,
    pub current: Option<ServedFacts>,
    /// What production will run with (sizes the KV cache).
    pub serve: Option<ServeShape>,
    /// Model files already under `models_dir` (count towards a candidate's
    /// disk need).
    pub stored: Vec<StoredModel>,
}

impl HostFacts {
    pub fn age_seconds(&self, now_unix: u64) -> u64 {
        now_unix.saturating_sub(self.measured_at_unix)
    }

    pub fn vram_total_gib(&self) -> Option<f64> {
        (!self.gpus.is_empty()).then(|| self.gpus.iter().map(|gpu| gpu.vram_total_gib).sum())
    }

    pub fn vram_free_gib(&self) -> Option<f64> {
        (!self.gpus.is_empty()).then(|| self.gpus.iter().map(|gpu| gpu.vram_free_gib).sum())
    }

    /// The slowest GPU link, GB/s.
    pub fn pcie_gbps(&self) -> Option<f64> {
        self.gpus
            .iter()
            .filter_map(GpuFacts::pcie_gbps)
            .min_by(|left, right| left.total_cmp(right))
    }

    /// Clamp every number into a sane range (reports arrive over HTTP).
    pub fn sanitize(&mut self) {
        let gib = |value: &mut Option<f64>| {
            *value = value.filter(|value| value.is_finite() && (0.0..=65_536.0).contains(value));
        };
        gib(&mut self.mem_total_gib);
        gib(&mut self.mem_available_gib);
        // Nothing can be more available than installed.
        if let (Some(total), Some(available)) = (self.mem_total_gib, self.mem_available_gib)
            && available > total
        {
            self.mem_available_gib = Some(total);
        }
        gib(&mut self.swap_free_gib);
        gib(&mut self.disk_free_gib);
        if let Some(cgroup) = self.cgroup.as_mut() {
            gib(&mut cgroup.memory_max_gib);
            gib(&mut cgroup.memory_high_gib);
            gib(&mut cgroup.memory_current_gib);
            truncate(&mut cgroup.path, 256);
        }
        self.gpus.truncate(16);
        for gpu in &mut self.gpus {
            let fix = |value: &mut f64| {
                if !value.is_finite() || *value < 0.0 || *value > 4096.0 {
                    *value = 0.0;
                }
            };
            fix(&mut gpu.vram_total_gib);
            fix(&mut gpu.vram_used_gib);
            fix(&mut gpu.vram_free_gib);
            truncate(&mut gpu.name, 128);
        }
        let rate = |value: &mut Option<f64>| {
            *value = value.filter(|value| value.is_finite() && (0.0..=1e6).contains(value));
        };
        rate(&mut self.cpu.load_1m);
        rate(&mut self.cpu.load_5m);
        if let Some(model) = self.cpu.model.as_mut() {
            truncate(model, 128);
        }
        self.llama_cpp.architectures = std::mem::take(&mut self.llama_cpp.architectures)
            .into_iter()
            .take(32)
            .filter(|(arch, _)| arch.len() <= 64)
            .collect();
        truncate(&mut self.llama_cpp.binary, 256);
        truncate(&mut self.models_dir, 256);
        if let Some(current) = self.current.as_mut() {
            gib(&mut current.rss_gib);
            gib(&mut current.rss_anon_gib);
            gib(&mut current.rss_file_gib);
            gib(&mut current.vram_gib);
            rate(&mut current.generation_tps);
            rate(&mut current.prompt_tps);
            current.models.truncate(16);
            for model in &mut current.models {
                truncate(model, 200);
            }
            if let Some(path) = current.model_path.as_mut() {
                truncate(path, 512);
            }
            if let Some(total) = self.mem_total_gib {
                for value in [
                    &mut current.rss_gib,
                    &mut current.rss_anon_gib,
                    &mut current.rss_file_gib,
                ] {
                    *value = value.map(|value| value.min(total));
                }
            }
        }
        if let Some(serve) = self.serve.as_mut() {
            serve.ctx_size = serve.ctx_size.filter(|ctx| *ctx <= 1 << 24);
            serve.parallel = serve.parallel.filter(|parallel| *parallel <= 1024);
            for value in [&mut serve.cache_type_k, &mut serve.cache_type_v]
                .into_iter()
                .flatten()
            {
                truncate(value, 16);
            }
        }
        self.stored.truncate(64);
        for stored in &mut self.stored {
            truncate(&mut stored.repo, 200);
            truncate(&mut stored.revision, 64);
            if stored.files.len() > 128 || stored.files.keys().any(|name| name.len() > 256) {
                stored.files = std::mem::take(&mut stored.files)
                    .into_iter()
                    .filter(|(name, _)| name.len() <= 256)
                    .take(128)
                    .collect();
            }
        }
    }
}

pub(crate) fn truncate(value: &mut String, max: usize) {
    if value.len() > max {
        let mut end = max;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
    }
}

fn kib_to_gib(kib: f64) -> f64 {
    round2(kib * 1024.0 / GIB)
}

fn bytes_to_gib2(bytes: f64) -> f64 {
    round2(bytes / GIB)
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn meminfo_field(text: &str, field: &str) -> Option<f64> {
    text.lines()
        .find(|line| line.starts_with(field) && line[field.len()..].starts_with(':'))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|kib| kib.parse::<f64>().ok())
        .map(kib_to_gib)
}

/// `(MemTotal, MemAvailable, SwapFree)` in GiB from `/proc/meminfo`.
pub fn parse_meminfo(text: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    (
        meminfo_field(text, "MemTotal"),
        meminfo_field(text, "MemAvailable"),
        meminfo_field(text, "SwapFree"),
    )
}

/// A cgroup v2 memory file (`max` or a byte count), GiB.
pub fn parse_cgroup_bytes(text: &str) -> Option<f64> {
    let value = text.trim();
    if value == "max" || value.is_empty() {
        return None;
    }
    value.parse::<f64>().ok().map(bytes_to_gib2)
}

/// `(VmRSS, RssAnon, RssFile)` in GiB from `/proc/<pid>/status`.
pub fn parse_proc_status(text: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    (
        meminfo_field(text, "VmRSS"),
        meminfo_field(text, "RssAnon"),
        meminfo_field(text, "RssFile"),
    )
}

fn csv_number(field: &str) -> Option<f64> {
    field
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

/// `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,
/// pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,
/// pcie.link.width.max --format=csv,noheader,nounits` (MiB).
pub fn parse_nvidia_gpus(csv: &str) -> Vec<GpuFacts> {
    csv.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 5 {
                return None;
            }
            let mib = |index: usize| fields.get(index).and_then(|field| csv_number(field));
            let int = |index: usize| mib(index).map(|value| value as u32);
            Some(GpuFacts {
                index: int(0)?,
                name: fields[1].to_string(),
                vram_total_gib: round2(mib(2)? / 1024.0),
                vram_used_gib: round2(mib(3).unwrap_or(0.0) / 1024.0),
                vram_free_gib: round2(mib(4).unwrap_or(0.0) / 1024.0),
                pcie_gen_current: int(5),
                pcie_gen_max: int(6),
                pcie_width_current: int(7),
                pcie_width_max: int(8),
            })
        })
        .collect()
}

/// `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`
/// as pid → GiB.
pub fn parse_nvidia_apps(csv: &str) -> BTreeMap<u32, f64> {
    let mut apps = BTreeMap::new();
    for line in csv.lines() {
        let mut fields = line.split(',').map(str::trim);
        if let (Some(pid), Some(mib)) = (
            fields.next().and_then(|pid| pid.parse::<u32>().ok()),
            fields.next().and_then(csv_number),
        ) {
            *apps.entry(pid).or_insert(0.0) += round2(mib / 1024.0);
        }
    }
    apps
}

/// CPU model and logical CPU count from `/proc/cpuinfo`.
pub fn parse_cpuinfo(text: &str) -> (Option<String>, Option<u32>) {
    let count = text
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count() as u32;
    let field = |name: &str| {
        text.lines()
            .find(|line| line.split(':').next().is_some_and(|key| key.trim() == name))
            .and_then(|line| line.split_once(':'))
            .map(|(_, value)| value.trim().to_string())
            .filter(|value| !value.is_empty())
    };
    let model = field("model name").or_else(|| {
        let implementer = field("CPU implementer")?;
        let part = field("CPU part")?;
        Some(match (implementer.as_str(), part.as_str()) {
            ("0x51", "0xc00") => "Qualcomm Falkor (Centriq 2400)".to_string(),
            ("0x41", "0xd0c") => "Arm Neoverse N1".to_string(),
            ("0x41", "0xd0b") => "Arm Cortex-A76".to_string(),
            ("0x41", "0xd08") => "Arm Cortex-A72".to_string(),
            _ => format!("implementer {implementer} part {part}"),
        })
    });
    (model, (count > 0).then_some(count))
}

/// `(1 min, 5 min)` load averages from `/proc/loadavg`.
pub fn parse_loadavg(text: &str) -> (Option<f64>, Option<f64>) {
    let mut fields = text
        .split_whitespace()
        .map(|value| value.parse::<f64>().ok());
    (fields.next().flatten(), fields.next().flatten())
}

static LLAMA_VERSION: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?m)version:\s*(\d+)\s*(?:\(([0-9a-f]+)\))?").unwrap());
static LLAMA_BUILD_IN_PATH: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:^|[-_/.])b(\d{4,6})(?:$|[-_/.])").unwrap());

/// Build number and version line from `llama-server --version`, falling
/// back to a `b<NNNN>` component of the binary's path.
pub fn parse_llama_version(output: &str, binary: &str) -> (Option<u32>, Option<String>) {
    if let Some(captures) = LLAMA_VERSION.captures(output) {
        let build = captures
            .get(1)
            .and_then(|value| value.as_str().parse().ok());
        let line = captures
            .get(0)
            .map(|value| value.as_str().trim().to_string());
        return (build, line);
    }
    let build = LLAMA_BUILD_IN_PATH
        .captures(binary)
        .and_then(|captures| captures.get(1))
        .and_then(|value| value.as_str().parse().ok());
    (build, None)
}

/// `(generation tok/s, prompt tok/s, tokens predicted, prompt tokens)` from
/// llama-server's Prometheus `/metrics`.
pub fn parse_llama_metrics(text: &str) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    let metric = |name: &str| {
        text.lines()
            .filter(|line| !line.starts_with('#'))
            .find_map(|line| {
                let (key, value) = line.split_once(char::is_whitespace)?;
                (key == name || key.starts_with(&format!("{name}{{")))
                    .then(|| value.trim().parse::<f64>().ok())
                    .flatten()
            })
            .filter(|value| value.is_finite() && *value >= 0.0)
    };
    let generation = metric("llamacpp:predicted_tokens_seconds").filter(|value| *value > 0.0);
    let prompt = metric("llamacpp:prompt_tokens_seconds").filter(|value| *value > 0.0);
    (
        generation.map(round2),
        prompt.map(round2),
        metric("llamacpp:tokens_predicted_total"),
        metric("llamacpp:prompt_tokens_total"),
    )
}

/// Storage class of a filesystem type that is not a local block device.
pub fn class_for_fs_type(fs_type: &str) -> Option<StorageClass> {
    match fs_type {
        "nfs" | "nfs4" | "cifs" | "smb3" | "9p" | "fuse.sshfs" | "glusterfs" | "ceph" => {
            Some(StorageClass::Network)
        }
        "tmpfs" | "ramfs" => Some(StorageClass::Ram),
        _ => None,
    }
}

/// Linux `dev_t` → (major, minor).
pub fn dev_major_minor(dev: u64) -> (u64, u64) {
    let major = ((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0x0000_0fff);
    let minor = ((dev >> 12) & 0xffff_ff00) | (dev & 0x0000_00ff);
    (major, minor)
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_string())
}

/// Rotational flag and NVMe-ness of one sysfs block-device directory:
/// stacked devices (dm, md) take any rotational slave as rotational, and a
/// partition reads its parent disk's queue.
fn sysfs_block(sys_root: &Path, dir: &Path, depth: u32) -> (Option<bool>, bool) {
    let name = dir
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut nvme = name.starts_with("nvme");
    if depth < 4
        && let Ok(slaves) = fs::read_dir(dir.join("slaves"))
    {
        let mut any = false;
        let mut rotational = false;
        let mut all_nvme = true;
        for slave in slaves.flatten() {
            let path = sys_root.join("class/block").join(slave.file_name());
            let path = fs::canonicalize(&path).unwrap_or(path);
            let (slave_rotational, slave_nvme) = sysfs_block(sys_root, &path, depth + 1);
            any = true;
            rotational |= slave_rotational.unwrap_or(true);
            all_nvme &= slave_nvme;
        }
        if any {
            return (Some(rotational), all_nvme);
        }
    }
    let own = read_trimmed(&dir.join("queue/rotational"));
    let flag = match own {
        Some(value) => Some(value == "1"),
        None if dir.join("partition").exists() => dir.parent().and_then(|parent| {
            nvme |= parent
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("nvme"));
            read_trimmed(&parent.join("queue/rotational")).map(|value| value == "1")
        }),
        None => None,
    };
    (flag, nvme)
}

/// Storage class of the block device `major:minor`, from sysfs.
pub fn storage_from_sysfs(sys_root: &Path, major: u64, minor: u64) -> StorageFacts {
    let link = sys_root.join(format!("dev/block/{major}:{minor}"));
    let Ok(dir) = fs::canonicalize(&link) else {
        return StorageFacts::default();
    };
    storage_from_sysfs_dir(sys_root, &dir)
}

fn storage_from_sysfs_dir(sys_root: &Path, dir: &Path) -> StorageFacts {
    let (rotational, nvme) = sysfs_block(sys_root, dir, 0);
    let class = match rotational {
        Some(true) => StorageClass::Hdd,
        Some(false) if nvme => StorageClass::Nvme,
        Some(false) => StorageClass::Ssd,
        None => StorageClass::Unknown,
    };
    StorageFacts {
        class,
        device: dir
            .file_name()
            .map(|name| name.to_string_lossy().to_string()),
        rotational,
        fs_type: None,
    }
}

/// The mount holding `path` in `/proc/self/mountinfo`: (fs type, source).
pub fn mount_for_path(mountinfo: &str, path: &Path) -> Option<(String, String)> {
    let path = path.to_string_lossy();
    let mut best: Option<(usize, String, String)> = None;
    let entries = mountinfo.lines().filter_map(|line| {
        let (left, right) = line.split_once(" - ")?;
        let mount_point = left.split_whitespace().nth(4)?.replace("\\040", " ");
        let mut right = right.split_whitespace();
        Some((
            mount_point,
            right.next()?.to_string(),
            right.next()?.to_string(),
        ))
    });
    for (mount_point, fs_type, source) in entries {
        let inside = path == mount_point
            || mount_point == "/"
            || path.starts_with(&format!("{}/", mount_point.trim_end_matches('/')));
        if inside
            && best
                .as_ref()
                .is_none_or(|(len, _, _)| mount_point.len() >= *len)
        {
            best = Some((mount_point.len(), fs_type, source));
        }
    }
    best.map(|(_, fs_type, source)| (fs_type, source))
}

/// The nearest existing ancestor of `path` (a models dir may not exist yet).
fn existing(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|candidate| candidate.exists())
        .and_then(|candidate| fs::canonicalize(candidate).ok())
}

/// Storage class of the filesystem holding `path`.
pub fn storage_for_path(path: &Path, sys_root: &Path, proc_root: &Path) -> StorageFacts {
    use std::os::unix::fs::MetadataExt;
    let Some(path) = existing(path) else {
        return StorageFacts::default();
    };
    let mount = fs::read_to_string(proc_root.join("self/mountinfo"))
        .ok()
        .and_then(|mountinfo| mount_for_path(&mountinfo, &path));
    let fs_type = mount.as_ref().map(|(fs_type, _)| fs_type.clone());
    if let Some(class) = fs_type.as_deref().and_then(class_for_fs_type) {
        return StorageFacts {
            class,
            fs_type,
            ..StorageFacts::default()
        };
    }
    let mut facts = match fs::metadata(&path).map(|meta| dev_major_minor(meta.dev())) {
        Ok((major, minor)) if major != 0 => storage_from_sysfs(sys_root, major, minor),
        _ => mount
            .as_ref()
            .and_then(|(_, source)| source.strip_prefix("/dev/").map(|_| source))
            .and_then(|source| fs::canonicalize(source).ok())
            .and_then(|device| {
                let name = device.file_name()?.to_os_string();
                let dir = sys_root.join("class/block").join(name);
                Some(storage_from_sysfs_dir(
                    sys_root,
                    &fs::canonicalize(&dir).unwrap_or(dir),
                ))
            })
            .unwrap_or_default(),
    };
    facts.fs_type = fs_type;
    facts
}

/// Run a command with a timeout; stdout and stderr together, or `None`.
pub(crate) fn run_with_timeout(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let mut stderr = child.stderr.take()?;
    let out = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout.read_to_string(&mut text);
        text
    });
    let err = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    let deadline = Instant::now() + timeout;
    let success = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };
    let mut text = out.join().unwrap_or_default();
    text.push_str(&err.join().unwrap_or_default());
    (success || !text.trim().is_empty()).then_some(text)
}

/// What to measure.
#[derive(Clone, Debug, Default)]
pub struct FactsRequest {
    pub models_dir: String,
    pub llama_server_bin: String,
    /// systemd unit name without `.service`.
    pub unit: String,
    pub main_pid: Option<u32>,
    pub nvidia_smi: String,
    /// Architectures to look up in the llama.cpp build.
    pub architectures: Vec<String>,
    /// The production `serve_args` (their `-c` / `--parallel` size the KV).
    pub serve_args: Vec<String>,
}

/// The unit's cgroup and the tightest memory limits along its ancestry.
fn cgroup_facts(cgroup_root: &Path, unit: &str) -> Option<CgroupFacts> {
    let relative = run_with_timeout(
        "systemctl",
        &[
            "show",
            "-p",
            "ControlGroup",
            "--value",
            &format!("{unit}.service"),
        ],
        Duration::from_secs(10),
    )
    .map(|text| text.trim().to_string())
    .filter(|text| text.starts_with('/'))
    .unwrap_or_else(|| format!("/system.slice/{unit}.service"));
    cgroup_limits(cgroup_root, &relative)
}

/// Tightest `memory.max`/`memory.high` of `relative` and its ancestors.
pub fn cgroup_limits(cgroup_root: &Path, relative: &str) -> Option<CgroupFacts> {
    let leaf = cgroup_root.join(relative.trim_start_matches('/'));
    if !leaf.exists() {
        return None;
    }
    let mut facts = CgroupFacts {
        path: relative.to_string(),
        memory_current_gib: read_trimmed(&leaf.join("memory.current"))
            .and_then(|text| parse_cgroup_bytes(&text)),
        ..CgroupFacts::default()
    };
    let mut tightest = f64::INFINITY;
    for dir in leaf.ancestors() {
        if !dir.starts_with(cgroup_root) {
            break;
        }
        let max = read_trimmed(&dir.join("memory.max")).and_then(|text| parse_cgroup_bytes(&text));
        let high =
            read_trimmed(&dir.join("memory.high")).and_then(|text| parse_cgroup_bytes(&text));
        if let Some(max) = max
            && facts.memory_max_gib.is_none_or(|current| max < current)
        {
            facts.memory_max_gib = Some(max);
        }
        if let Some(high) = high
            && facts.memory_high_gib.is_none_or(|current| high < current)
        {
            facts.memory_high_gib = Some(high);
        }
        let cap = match (max, high) {
            (Some(max), Some(high)) => Some(max.min(high)),
            (max, high) => max.or(high),
        };
        if let Some(cap) = cap
            && cap < tightest
        {
            tightest = cap;
            let shown = dir
                .strip_prefix(cgroup_root)
                .map(|path| format!("/{}", path.display()))
                .unwrap_or_default();
            facts.limited_by = Some(shown);
        }
    }
    Some(facts)
}

/// Measure this host (blocking; run it off the async runtime).
pub fn collect(request: &FactsRequest) -> HostFacts {
    let proc_root = Path::new("/proc");
    let sys_root = Path::new("/sys");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (mem_total_gib, mem_available_gib, swap_free_gib) =
        parse_meminfo(&fs::read_to_string(proc_root.join("meminfo")).unwrap_or_default());
    let models_dir = Path::new(&request.models_dir);
    let disk_free_gib = existing(models_dir)
        .and_then(|dir| fs2::available_space(dir).ok())
        .map(|bytes| bytes_to_gib2(bytes as f64));
    let (model, logical_cpus) =
        parse_cpuinfo(&fs::read_to_string(proc_root.join("cpuinfo")).unwrap_or_default());
    let (load_1m, load_5m) =
        parse_loadavg(&fs::read_to_string(proc_root.join("loadavg")).unwrap_or_default());
    let smi = |args: &[&str]| run_with_timeout(&request.nvidia_smi, args, Duration::from_secs(20));
    let gpus = smi(&[
        "--query-gpu=index,name,memory.total,memory.used,memory.free,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
        "--format=csv,noheader,nounits",
    ])
    .map(|csv| parse_nvidia_gpus(&csv))
    .unwrap_or_default();
    let apps = if gpus.is_empty() {
        BTreeMap::new()
    } else {
        smi(&[
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .map(|csv| parse_nvidia_apps(&csv))
        .unwrap_or_default()
    };
    let version = run_with_timeout(
        &request.llama_server_bin,
        &["--version"],
        Duration::from_secs(30),
    )
    .unwrap_or_default();
    let (build, version) = parse_llama_version(&version, &request.llama_server_bin);
    let binary = Path::new(&request.llama_server_bin);
    let architectures = request
        .architectures
        .iter()
        .filter(|arch| !arch.trim().is_empty())
        .filter_map(|arch| {
            gguf::llama_build_knows_architecture(binary, arch)
                .ok()
                .map(|known| (arch.clone(), known))
        })
        .collect();
    // The running unit's own command line is the production shape; the
    // configured serve_args only stand in while it is down.
    let cmdline = request
        .main_pid
        .and_then(|pid| fs::read(proc_root.join(format!("{pid}/cmdline"))).ok())
        .map(|raw| parse_cmdline(&raw))
        .filter(|args| !args.is_empty());
    let current = request.main_pid.map(|pid| {
        let (rss_gib, rss_anon_gib, rss_file_gib) = parse_proc_status(
            &fs::read_to_string(proc_root.join(format!("{pid}/status"))).unwrap_or_default(),
        );
        ServedFacts {
            pid: Some(pid),
            rss_gib,
            rss_anon_gib,
            rss_file_gib,
            vram_gib: apps.get(&pid).copied(),
            model_path: cmdline.as_deref().and_then(parse_model_arg),
            ..ServedFacts::default()
        }
    });
    let serve = match cmdline.as_deref() {
        Some(args) => parse_serve_shape(args),
        None => parse_serve_shape(&request.serve_args),
    };
    let mut facts = HostFacts {
        measured_at: now_rfc3339(),
        measured_at_unix: now,
        mem_total_gib,
        mem_available_gib,
        swap_free_gib,
        cgroup: cgroup_facts(Path::new("/sys/fs/cgroup"), &request.unit),
        models_dir: request.models_dir.clone(),
        disk_free_gib,
        storage: storage_for_path(models_dir, sys_root, proc_root),
        gpus,
        cpu: CpuFacts {
            arch: std::env::consts::ARCH.to_string(),
            model,
            logical_cpus,
            load_1m,
            load_5m,
        },
        llama_cpp: LlamaCppFacts {
            binary: request.llama_server_bin.clone(),
            build,
            version,
            architectures,
        },
        current,
        serve: Some(serve),
        stored: scan_stored(models_dir),
    };
    facts.sanitize();
    facts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_shape_comes_from_the_production_arguments() {
        let args: Vec<String> = [
            "--port",
            "18080",
            "-c",
            "32768",
            "--parallel",
            "2",
            "-ctk",
            "q8_0",
            "--cache-type-v=q8_0",
        ]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
        let shape = parse_serve_shape(&args);
        assert_eq!(shape.ctx_size, Some(32768));
        assert_eq!(shape.parallel, Some(2));
        assert_eq!(shape.cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(shape.cache_type_v.as_deref(), Some("q8_0"));
        // `-c 0` (training context) and `--parallel -1` (auto) are unknown.
        let auto = parse_serve_shape(&["-c".into(), "0".into(), "-np".into(), "-1".into()]);
        assert_eq!(auto, ServeShape::default());
        // The running unit's command line (NUL-separated) is the source.
        let cmdline = parse_cmdline(b"/opt/llama/llama-server\0--model\0/srv/m/a.gguf\0-c\08192\0");
        assert_eq!(parse_model_arg(&cmdline).as_deref(), Some("/srv/m/a.gguf"));
        assert_eq!(parse_serve_shape(&cmdline).ctx_size, Some(8192));
        assert_eq!(
            parse_model_arg(&["--model=/x.gguf".to_string()]).as_deref(),
            Some("/x.gguf")
        );
    }

    #[test]
    fn stored_models_count_partial_downloads_and_markers() {
        let dir = tempfile::tempdir().unwrap();
        let revision = dir.path().join("ggml-org__Qwen4-GGUF/rev1");
        fs::create_dir_all(revision.join("Q8_0")).unwrap();
        fs::write(revision.join("Q4-00001-of-00002.gguf"), vec![0u8; 100]).unwrap();
        fs::write(revision.join("Q4-00002-of-00002.gguf.part"), vec![0u8; 40]).unwrap();
        fs::write(revision.join("Q4-00001-of-00002.gguf.sha256"), b"ab\n").unwrap();
        fs::write(revision.join("Q8_0/big.gguf"), vec![0u8; 7]).unwrap();
        fs::write(revision.join(MANAGED_MARKER), b"{}").unwrap();
        // Not the executor's layout: ignored.
        fs::write(dir.path().join("qwen3.5-9b.gguf"), vec![0u8; 9]).unwrap();
        let stored = scan_stored(dir.path());
        assert_eq!(stored.len(), 1);
        let model = &stored[0];
        assert_eq!(model.repo, "ggml-org/Qwen4-GGUF");
        assert_eq!(model.revision, "rev1");
        assert!(model.managed && model.wanted_unix.is_some());
        assert_eq!(model.files.get("Q4-00001-of-00002.gguf"), Some(&100));
        assert_eq!(model.files.get("Q4-00002-of-00002.gguf"), Some(&40));
        assert_eq!(model.files.get("Q8_0/big.gguf"), Some(&7));
        assert_eq!(model.bytes(), 147);
    }

    #[test]
    fn sanitize_never_reports_more_available_than_installed() {
        let mut facts = HostFacts {
            mem_total_gib: Some(64.0),
            mem_available_gib: Some(65_000.0),
            current: Some(ServedFacts {
                rss_anon_gib: Some(60_000.0),
                ..ServedFacts::default()
            }),
            ..HostFacts::default()
        };
        facts.sanitize();
        assert_eq!(facts.mem_available_gib, Some(64.0));
        assert_eq!(facts.current.unwrap().rss_anon_gib, Some(64.0));
    }

    #[test]
    fn parses_proc_and_cgroup_text() {
        let meminfo = "MemTotal:       134217728 kB\nMemFree: 1 kB\nMemAvailable:   83886080 kB\nSwapFree: 0 kB\n";
        assert_eq!(parse_meminfo(meminfo), (Some(128.0), Some(80.0), Some(0.0)));
        assert_eq!(parse_cgroup_bytes("max\n"), None);
        assert_eq!(parse_cgroup_bytes("30064771072\n"), Some(28.0));
        let status = "Name: llama-server\nVmRSS:\t18874368 kB\nRssAnon:\t3565158 kB\nRssFile:\t15309210 kB\n";
        let (rss, anon, file) = parse_proc_status(status);
        assert_eq!(rss, Some(18.0));
        assert!((anon.unwrap() - 3.4).abs() < 0.01 && (file.unwrap() - 14.6).abs() < 0.01);
        assert_eq!(
            parse_loadavg("33.10 41.5 40.0 3/900 1234"),
            (Some(33.1), Some(41.5))
        );
    }

    #[test]
    fn parses_nvidia_smi_and_pcie_links() {
        // sm00: an RTX 3060 on a Gen3 x1 riser (gen falls to 1 at idle).
        let csv = "0, NVIDIA GeForce RTX 3060, 12288, 7779, 4250, 1, 3, 1, 16\n";
        let gpus = parse_nvidia_gpus(csv);
        assert_eq!(gpus.len(), 1);
        let gpu = &gpus[0];
        assert_eq!(gpu.vram_total_gib, 12.0);
        assert_eq!(gpu.pcie_width_current, Some(1));
        assert!(
            (gpu.pcie_gbps().unwrap() - 0.985).abs() < 1e-9,
            "x1 Gen3, not x16"
        );
        let unknown = parse_nvidia_gpus("0, Tesla, 16384, 0, 16384, [N/A], [N/A], [N/A], [N/A]");
        assert_eq!(unknown[0].pcie_gbps(), None);
        let apps = parse_nvidia_apps("4242, 7000\n4242, 779\n17, 100\n");
        assert!((apps[&4242] - 7.6).abs() < 0.01);
    }

    #[test]
    fn parses_cpuinfo_for_x86_and_arm() {
        let x86 = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2620 v4 @ 2.10GHz\n\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) CPU E5-2620 v4 @ 2.10GHz\n";
        let (model, count) = parse_cpuinfo(x86);
        assert!(model.unwrap().contains("E5-2620 v4"));
        assert_eq!(count, Some(2));
        let arm = "processor\t: 0\nCPU implementer\t: 0x51\nCPU part\t: 0xc00\n";
        assert_eq!(
            parse_cpuinfo(arm).0.as_deref(),
            Some("Qualcomm Falkor (Centriq 2400)")
        );
    }

    #[test]
    fn parses_llama_versions_and_metrics() {
        let output =
            "ggml_cuda_init: found 1 CUDA devices\nversion: 13141 (74e7f446)\nbuilt with cc\n";
        let (build, line) = parse_llama_version(output, "/opt/llama.cpp/build/bin/llama-server");
        assert_eq!(build, Some(13141));
        assert_eq!(line.as_deref(), Some("version: 13141 (74e7f446)"));
        assert_eq!(
            parse_llama_version(
                "",
                "/opt/llama.cpp/build-centriq2400-b11670/bin/llama-server"
            )
            .0,
            Some(11670)
        );
        let metrics = "# HELP x\nllamacpp:prompt_tokens_total 20480\nllamacpp:prompt_tokens_seconds 41.2\nllamacpp:tokens_predicted_total 900\nllamacpp:predicted_tokens_seconds 7.25\n";
        assert_eq!(
            parse_llama_metrics(metrics),
            (Some(7.25), Some(41.2), Some(900.0), Some(20480.0))
        );
    }

    #[test]
    fn storage_class_from_sysfs_partitions_and_stacked_devices() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let sys = root.path();
        let disk = |name: &str, rotational: &str| {
            let dir = sys.join(format!("devices/pci0/block/{name}"));
            fs::create_dir_all(dir.join("queue")).unwrap();
            fs::write(dir.join("queue/rotational"), rotational).unwrap();
            fs::create_dir_all(sys.join("class/block")).unwrap();
            symlink(&dir, sys.join(format!("class/block/{name}"))).unwrap();
            dir
        };
        let partition = |disk_dir: &Path, name: &str, dev: &str| {
            let dir = disk_dir.join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("partition"), "1").unwrap();
            fs::create_dir_all(sys.join("dev/block")).unwrap();
            symlink(&dir, sys.join(format!("dev/block/{dev}"))).unwrap();
            symlink(&dir, sys.join(format!("class/block/{name}"))).unwrap();
        };
        let hdd = disk("sda", "1");
        partition(&hdd, "sda1", "8:1");
        let nvme = disk("nvme0n1", "0");
        partition(&nvme, "nvme0n1p2", "259:2");
        let ssd = disk("sdb", "0");
        partition(&ssd, "sdb1", "8:17");
        // dm-0: an LV on the NVMe partition (non-rotational); dm-1 spans the
        // NVMe and the HDD (rotational).
        for (dm, dev, slaves) in [
            ("dm-0", "252:0", vec!["nvme0n1p2"]),
            ("dm-1", "252:1", vec!["nvme0n1p2", "sda1"]),
        ] {
            let dir = sys.join(format!("devices/virtual/block/{dm}"));
            fs::create_dir_all(dir.join("queue")).unwrap();
            fs::write(dir.join("queue/rotational"), "0").unwrap();
            fs::create_dir_all(dir.join("slaves")).unwrap();
            for slave in slaves {
                fs::write(dir.join("slaves").join(slave), "").unwrap();
            }
            symlink(&dir, sys.join(format!("dev/block/{dev}"))).unwrap();
        }
        let class = |major, minor| storage_from_sysfs(sys, major, minor).class;
        assert_eq!(class(8, 1), StorageClass::Hdd);
        assert_eq!(class(259, 2), StorageClass::Nvme);
        assert_eq!(class(8, 17), StorageClass::Ssd);
        assert_eq!(class(252, 0), StorageClass::Nvme);
        assert_eq!(class(252, 1), StorageClass::Hdd);
        assert_eq!(class(9, 9), StorageClass::Unknown);
        assert_eq!(
            storage_from_sysfs(sys, 8, 1).device.as_deref(),
            Some("sda1")
        );
    }

    #[test]
    fn mounts_and_cgroup_limits() {
        let mountinfo = "22 1 8:5 / / rw - ext4 /dev/sda5 rw\n40 22 0:50 / /srv/gail-training rw - nfs4 qc01:/srv rw\n41 22 259:2 / /srv/llm-models rw - xfs /dev/nvme0n1p2 rw\n";
        let mount = |path: &str| mount_for_path(mountinfo, Path::new(path)).unwrap().0;
        assert_eq!(mount("/srv/llm-models/models"), "xfs");
        assert_eq!(mount("/srv/gail-training/model-rotation"), "nfs4");
        assert_eq!(mount("/var/lib/gail-models"), "ext4");
        assert_eq!(class_for_fs_type("nfs4"), Some(StorageClass::Network));
        assert_eq!(class_for_fs_type("ext4"), None);
        assert_eq!(dev_major_minor((259 << 8) | 2), (259, 2));

        let root = tempfile::tempdir().unwrap();
        let unit = root.path().join("system.slice/llama-cpp.service");
        fs::create_dir_all(&unit).unwrap();
        fs::write(root.path().join("system.slice/memory.max"), "max\n").unwrap();
        fs::write(
            root.path().join("system.slice/memory.high"),
            "42949672960\n",
        )
        .unwrap();
        fs::write(unit.join("memory.max"), "30064771072\n").unwrap();
        fs::write(unit.join("memory.high"), "max\n").unwrap();
        fs::write(unit.join("memory.current"), "1073741824\n").unwrap();
        let limits = cgroup_limits(root.path(), "/system.slice/llama-cpp.service").unwrap();
        assert_eq!(limits.memory_max_gib, Some(28.0));
        assert_eq!(limits.memory_high_gib, Some(40.0));
        assert_eq!(limits.cap_gib(), Some(28.0));
        assert_eq!(
            limits.limited_by.as_deref(),
            Some("/system.slice/llama-cpp.service")
        );
        assert!(cgroup_limits(root.path(), "/missing.service").is_none());
    }

    #[test]
    fn sanitize_drops_nonsense() {
        let mut facts = HostFacts {
            mem_total_gib: Some(f64::NAN),
            mem_available_gib: Some(-3.0),
            disk_free_gib: Some(1e12),
            models_dir: "x".repeat(1000),
            ..HostFacts::default()
        };
        facts.sanitize();
        assert_eq!(facts.mem_total_gib, None);
        assert_eq!(facts.mem_available_gib, None);
        assert_eq!(facts.disk_free_gib, None);
        assert_eq!(facts.models_dir.len(), 256);
    }
}
