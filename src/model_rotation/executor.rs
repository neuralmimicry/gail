//! Host executor: `gail --role model-rotator` (a oneshot for a systemd
//! timer).
//!
//! Reads this host's plan entry and moves the local `llama-cpp` unit toward
//! it, as far as the effective mode allows:
//!
//! * `plan_only` – report only.
//! * `canary` – download + verify, check the llama.cpp build knows the
//!   architecture, run a side-by-side canary `llama-server` and put it
//!   through Gail's eval set ([`eval`]).
//! * `rotate` – as canary, then, holding the shared service-hook lock and
//!   with Gail's quiet/failover gate open, write a systemd drop-in for the
//!   unit, `try-restart` it, health-check and check it, and roll back on a
//!   functional failure.
//!
//! Only functional failures fail a canary or roll a swap back: the model
//! does not load, fails the chat/JSON check, scores below
//! `policy.min_quality_score`, or scores more than
//! `policy.max_quality_regression` below the incumbent on this host. Speed
//! never does: a slow model is reported (`usable`) so Gail routes around
//! it, and the newer model stays.
//!
//! Every run measures the host ([`facts`]), keeps the incumbent's eval
//! baseline fresh (canary and rotate modes), writes the status file and, when
//! `report_to_gail` is on, POSTs it to `/v1/model-rotation/status` so the
//! planner uses live capacities.
//!
//! The executor never builds llama.cpp: a build that does not know the
//! desired architecture is refused before the download.
//!
//! Exit codes follow the quiet-restart hooks: 0 done/nothing to do, 10 busy,
//! 11 no failover, 12 refused, 13 unhealthy (rolled back / canary failed),
//! 14 pending (retry later).

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};

use fs2::FileExt;
use futures::StreamExt;
use reqwest::{Client, StatusCode, header::RANGE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    ModelRotationConfig, RotationExecutorConfig, RotationMode, STATUS_SCHEMA, StorageClass,
    bytes_to_gib,
    eval::{self, EvalSummary},
    facts::{self, FactsRequest, HostFacts, ServedFacts, truncate},
    gguf, now_rfc3339,
    planner::{DesiredModel, HostPlan, PlanAction, RotationPlan},
    write_atomic,
};
use crate::{
    config::GailConfig,
    errors::{GailError, Result},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    Busy,
    NoFailover,
    Refused,
    Unhealthy,
    Pending,
}

impl Outcome {
    pub fn exit_code(self) -> i32 {
        match self {
            Self::Done => 0,
            Self::Busy => 10,
            Self::NoFailover => 11,
            Self::Refused => 12,
            Self::Unhealthy => 13,
            Self::Pending => 14,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CanaryReport {
    /// Ran next to the production unit (false: in place, during a swap).
    pub side_by_side: bool,
    /// Ran on the CPU only because production holds the VRAM: a
    /// functional check, not a measurement of the planned placement.
    pub cpu_only: bool,
    /// Ran with mmap (resident figures show only the touched pages).
    pub mmap: bool,
    /// Functional pass: loaded, chat/JSON, eval floor and regression.
    pub passed: bool,
    /// VmRSS, GiB.
    pub resident_gib: Option<f64>,
    pub resident_anon_gib: Option<f64>,
    pub resident_file_gib: Option<f64>,
    pub vram_gib: Option<f64>,
    /// Generation speed, tok/s.
    pub tokens_per_second: Option<f64>,
    pub prompt_tokens_per_second: Option<f64>,
    pub json_ok: bool,
    pub eval: Option<EvalSummary>,
    /// Generation speed at or above `policy.unusable_below_tokens_per_second`
    /// (or unknown). Routing only; never a failure.
    pub usable: bool,
    /// `load`, `json`, `eval_floor` or `eval_regression` when not passed.
    pub failure: Option<String>,
    /// Not passed, but no functional failure either: requests timed out or
    /// failed in transport, so the verdict waits for a later run (never a
    /// failure record, never a rollback).
    pub inconclusive: bool,
    /// Context and sequences the canary ran with (its KV cache); the
    /// planner adds the production shape's difference.
    pub ctx_size: Option<u32>,
    pub parallel: Option<u32>,
    pub detail: String,
}

/// A candidate that failed functionally on this host; the planner skips it
/// at the same revision until `policy.retry_failed_after_seconds` passes.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FailedCandidate {
    pub repo: String,
    pub revision: Option<String>,
    pub quant: String,
    /// `canary_failed` or `rolled_back`.
    pub kind: String,
    pub detail: String,
    pub at_unix: u64,
}

/// Failed candidates kept per host.
pub const MAX_FAILED_CANDIDATES: usize = 16;

/// The desired candidate's checks went unanswered (timeouts, transport):
/// no verdict, so it is retried, but only after an interval that doubles
/// with every consecutive inconclusive run. Without it a host whose eval
/// always times out would reload a 30-50 GiB canary beside production
/// (under the estate-wide lease) on every timer run.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct InconclusiveCandidate {
    pub repo: String,
    pub revision: Option<String>,
    pub quant: String,
    /// `canary` or `in_place`.
    pub stage: String,
    /// Consecutive inconclusive runs for this candidate.
    pub count: u32,
    pub last_at_unix: u64,
    pub retry_after_unix: u64,
    pub detail: String,
}

impl InconclusiveCandidate {
    fn is_for(&self, desired: &DesiredModel) -> bool {
        self.repo.eq_ignore_ascii_case(&desired.repo)
            && self.quant.eq_ignore_ascii_case(&desired.quant)
            && self.revision == desired.revision
    }
}

/// Written to `<status_dir>/<host>.json` after every run (and POSTed to
/// Gail when `report_to_gail` is on).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HostStatus {
    pub schema: String,
    pub host: String,
    pub plan_id: Option<String>,
    pub mode: Option<RotationMode>,
    /// `keep`, `active`, `planned`, `downloading`, `canary_passed`,
    /// `canary_failed`, `canary_deferred_memory`, `refused_*`, `busy`,
    /// `no_failover`, `rotated`, `rolled_back`, ...
    pub state: String,
    pub detail: String,
    pub desired_alias: Option<String>,
    pub desired_repo: Option<String>,
    pub desired_revision: Option<String>,
    pub desired_quant: Option<String>,
    pub served_models: Vec<String>,
    pub architecture: Option<String>,
    pub canary: Option<CanaryReport>,
    /// What this host measured about itself on this run.
    pub facts: Option<HostFacts>,
    /// Gail's eval of the model the unit serves (the regression baseline).
    pub incumbent_eval: Option<EvalSummary>,
    pub failed_candidates: Vec<FailedCandidate>,
    /// Routing usability of what the unit serves now, when measured.
    pub usable: Option<bool>,
    /// Stranded model directories (or partial downloads) removed this run.
    pub cleaned_up: Vec<String>,
    /// The desired candidate's last inconclusive check and its backoff.
    pub inconclusive: Option<InconclusiveCandidate>,
    pub updated_at: String,
    pub executor_version: String,
}

fn finite_gib(value: &mut Option<f64>) {
    *value = value.filter(|value| value.is_finite() && (0.0..=65_536.0).contains(value));
}

fn sanitize_eval(eval: &mut EvalSummary) {
    truncate(&mut eval.eval_set, 64);
    truncate(&mut eval.alias, 200);
    if !eval.score.is_finite() {
        eval.score = 0.0;
    }
    eval.score = eval.score.clamp(0.0, 1.0);
    finite_gib(&mut eval.generation_tps);
    finite_gib(&mut eval.prompt_tps);
    eval.tasks.truncate(32);
    for task in &mut eval.tasks {
        truncate(&mut task.id, 64);
        truncate(&mut task.category, 64);
        truncate(&mut task.detail, 240);
        finite_gib(&mut task.generation_tps);
        finite_gib(&mut task.prompt_tps);
        if !task.weight.is_finite() {
            task.weight = 0.0;
        }
        if !task.seconds.is_finite() {
            task.seconds = 0.0;
        }
    }
}

impl HostStatus {
    /// Bound sizes and drop non-finite numbers (reports arrive over HTTP).
    pub fn sanitize(&mut self) {
        for (value, max) in [
            (&mut self.schema, 64),
            (&mut self.host, 64),
            (&mut self.state, 64),
            (&mut self.detail, 2000),
            (&mut self.updated_at, 64),
            (&mut self.executor_version, 64),
        ] {
            truncate(value, max);
        }
        for value in [
            &mut self.plan_id,
            &mut self.desired_alias,
            &mut self.desired_repo,
            &mut self.desired_revision,
            &mut self.desired_quant,
            &mut self.architecture,
        ]
        .into_iter()
        .flatten()
        {
            truncate(value, 256);
        }
        self.served_models.truncate(16);
        for model in &mut self.served_models {
            truncate(model, 200);
        }
        self.cleaned_up.truncate(32);
        for path in &mut self.cleaned_up {
            truncate(path, 512);
        }
        if let Some(inconclusive) = self.inconclusive.as_mut() {
            truncate(&mut inconclusive.repo, 200);
            truncate(&mut inconclusive.quant, 32);
            truncate(&mut inconclusive.stage, 32);
            truncate(&mut inconclusive.detail, 500);
            if let Some(revision) = inconclusive.revision.as_mut() {
                truncate(revision, 64);
            }
        }
        if let Some(facts) = self.facts.as_mut() {
            facts.sanitize();
        }
        if let Some(canary) = self.canary.as_mut() {
            truncate(&mut canary.detail, 2000);
            canary.ctx_size = canary.ctx_size.filter(|ctx| (1..=1 << 24).contains(ctx));
            canary.parallel = canary
                .parallel
                .filter(|parallel| (1..=1024).contains(parallel));
            if let Some(failure) = canary.failure.as_mut() {
                truncate(failure, 64);
            }
            for value in [
                &mut canary.resident_gib,
                &mut canary.resident_anon_gib,
                &mut canary.resident_file_gib,
                &mut canary.vram_gib,
                &mut canary.tokens_per_second,
                &mut canary.prompt_tokens_per_second,
            ] {
                finite_gib(value);
            }
            if let Some(eval) = canary.eval.as_mut() {
                sanitize_eval(eval);
            }
        }
        if let Some(eval) = self.incumbent_eval.as_mut() {
            sanitize_eval(eval);
        }
        let excess = self
            .failed_candidates
            .len()
            .saturating_sub(MAX_FAILED_CANDIDATES);
        self.failed_candidates.drain(..excess);
        for failure in &mut self.failed_candidates {
            truncate(&mut failure.repo, 200);
            truncate(&mut failure.quant, 32);
            truncate(&mut failure.kind, 64);
            truncate(&mut failure.detail, 500);
            if let Some(revision) = failure.revision.as_mut() {
                truncate(revision, 64);
            }
        }
    }

    /// Remember that `desired` went unanswered here, and when to try again:
    /// `base` doubled per consecutive inconclusive run, at most `max`.
    pub fn record_inconclusive(
        &mut self,
        desired: &DesiredModel,
        stage: &str,
        detail: &str,
        base: u64,
        max: u64,
    ) {
        let now = now_unix();
        let count = self
            .inconclusive
            .as_ref()
            .filter(|previous| previous.is_for(desired))
            .map(|previous| previous.count)
            .unwrap_or(0)
            .saturating_add(1);
        let backoff = base
            .saturating_mul(1u64 << (count - 1).min(20))
            .min(max.max(base));
        let mut detail = detail.to_string();
        truncate(&mut detail, 500);
        self.inconclusive = Some(InconclusiveCandidate {
            repo: desired.repo.clone(),
            revision: desired.revision.clone(),
            quant: desired.quant.clone(),
            stage: stage.to_string(),
            count,
            last_at_unix: now,
            retry_after_unix: now.saturating_add(backoff),
            detail,
        });
    }

    /// A conclusive verdict (passed, failed, rotated) ends the backoff.
    pub fn clear_inconclusive(&mut self, desired: &DesiredModel) {
        if self
            .inconclusive
            .as_ref()
            .is_some_and(|previous| previous.is_for(desired))
        {
            self.inconclusive = None;
        }
    }

    /// Remember that `desired` failed here (replacing an older entry).
    pub fn record_failure(&mut self, desired: &DesiredModel, kind: &str, detail: &str) {
        self.failed_candidates.retain(|failure| {
            !(failure.repo.eq_ignore_ascii_case(&desired.repo)
                && failure.quant.eq_ignore_ascii_case(&desired.quant)
                && failure.revision == desired.revision)
        });
        let mut detail = detail.to_string();
        truncate(&mut detail, 500);
        self.failed_candidates.push(FailedCandidate {
            repo: desired.repo.clone(),
            revision: desired.revision.clone(),
            quant: desired.quant.clone(),
            kind: kind.to_string(),
            detail,
            at_unix: now_unix(),
        });
        let excess = self
            .failed_candidates
            .len()
            .saturating_sub(MAX_FAILED_CANDIDATES);
        self.failed_candidates.drain(..excess);
    }
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Starts a canary `llama-server` with extra environment. Tests substitute
/// a fake.
pub trait CanaryLauncher: Send + Sync {
    fn launch(
        &self,
        binary: &Path,
        args: &[String],
        env: &[(String, String)],
        port: u16,
    ) -> io::Result<CanaryProcess>;
}

pub struct CanaryProcess {
    pub base_url: String,
    pub pid: Option<u32>,
    child: Option<Child>,
}

impl CanaryProcess {
    pub fn external(base_url: String, pid: Option<u32>) -> Self {
        Self {
            base_url,
            pid,
            child: None,
        }
    }

    fn exited(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(Some(_))))
    }
}

impl Drop for CanaryProcess {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub struct ProcessLauncher;

impl CanaryLauncher for ProcessLauncher {
    fn launch(
        &self,
        binary: &Path,
        args: &[String],
        env: &[(String, String)],
        port: u16,
    ) -> io::Result<CanaryProcess> {
        let child = Command::new(binary)
            .args(args)
            .envs(env.iter().map(|(key, value)| (key, value)))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        Ok(CanaryProcess {
            base_url: format!("http://127.0.0.1:{port}"),
            pid: Some(child.id()),
            child: Some(child),
        })
    }
}

/// The production unit. Tests substitute a fake.
pub trait ServiceControl: Send + Sync {
    fn read_dropin(&self) -> io::Result<Option<String>>;
    /// Write (`Some`) or remove (`None`) the drop-in, atomically.
    fn write_dropin(&self, content: Option<&str>) -> io::Result<()>;
    /// `systemctl daemon-reload` then `systemctl try-restart <unit>`.
    fn reload_and_restart(&self) -> io::Result<()>;
    fn main_pid(&self) -> Option<u32>;
    /// Where the unit is in its lifecycle (a crashed load shows here long
    /// before a health timeout).
    fn unit_state(&self) -> UnitState {
        UnitState::Unknown
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitState {
    /// Active (running or starting).
    Up,
    /// `failed`, or exited and waiting to auto-restart.
    Failed,
    /// Inactive (stopped, or between stop and start of a restart).
    Down,
    Unknown,
}

/// `systemctl show -p ActiveState,SubState --value` output.
pub fn parse_unit_state(text: &str) -> UnitState {
    let mut lines = text.lines().map(str::trim);
    let active = lines.next().unwrap_or_default();
    let sub = lines.next().unwrap_or_default();
    match (active, sub) {
        ("failed", _) | (_, "auto-restart") | (_, "failed") => UnitState::Failed,
        ("active" | "activating" | "reloading", _) => UnitState::Up,
        ("inactive" | "deactivating", _) => UnitState::Down,
        _ => UnitState::Unknown,
    }
}

pub struct SystemdService {
    pub unit: String,
    pub dropin_path: PathBuf,
}

impl SystemdService {
    pub fn from_config(exec: &RotationExecutorConfig) -> Self {
        let unit = exec.llama_service.trim_end_matches(".service").to_string();
        let dropin_path = exec
            .dropin_path
            .clone()
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(format!(
                    "/etc/systemd/system/{unit}.service.d/60-gail-model-rotation.conf"
                ))
            });
        Self { unit, dropin_path }
    }

    fn systemctl(&self, args: &[&str]) -> io::Result<()> {
        let status = Command::new("systemctl").args(args).status()?;
        if status.success() {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "systemctl {} failed: {status}",
                args.join(" ")
            )))
        }
    }
}

impl ServiceControl for SystemdService {
    fn read_dropin(&self) -> io::Result<Option<String>> {
        match fs::read_to_string(&self.dropin_path) {
            Ok(content) => Ok(Some(content)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn write_dropin(&self, content: Option<&str>) -> io::Result<()> {
        match content {
            Some(content) => write_atomic(&self.dropin_path, content.as_bytes()),
            None => match fs::remove_file(&self.dropin_path) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
                _ => Ok(()),
            },
        }
    }

    fn reload_and_restart(&self) -> io::Result<()> {
        self.systemctl(&["daemon-reload"])?;
        self.systemctl(&["try-restart", &format!("{}.service", self.unit)])
    }

    fn main_pid(&self) -> Option<u32> {
        let output = Command::new("systemctl")
            .args([
                "show",
                "-p",
                "MainPID",
                "--value",
                &format!("{}.service", self.unit),
            ])
            .output()
            .ok()?;
        String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .ok()
            .filter(|pid| *pid > 0)
    }

    fn unit_state(&self) -> UnitState {
        Command::new("systemctl")
            .args([
                "show",
                "-p",
                "ActiveState,SubState",
                "--value",
                &format!("{}.service", self.unit),
            ])
            .output()
            .map(|output| parse_unit_state(&String::from_utf8_lossy(&output.stdout)))
            .unwrap_or(UnitState::Unknown)
    }
}

/// What `wait_healthy` watches besides `/health`.
pub enum Watch<'a> {
    Nothing,
    /// A canary child: its exit is a load failure.
    Process(&'a mut CanaryProcess),
    /// The production unit: a failed or stopped unit is a load failure.
    Unit,
}

/// Why an endpoint did not become healthy.
#[derive(Clone, Debug, PartialEq)]
pub enum NotHealthy {
    /// The process or unit died: the model does not load.
    Exited(String),
    TimedOut(String),
}

impl NotHealthy {
    fn detail(&self) -> &str {
        match self {
            Self::Exited(detail) | Self::TimedOut(detail) => detail,
        }
    }
}

/// Gail's answer to "may this host hold the rotation lease?" (one host per
/// tier, never the big advisor with another advisor, mid-canary or
/// mid-swap at a time).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LeaseDecision {
    pub host: String,
    pub granted: bool,
    /// Configuration forbids leases (advisor roles unset): retrying does
    /// not help until it changes.
    pub refused: bool,
    pub holders: Vec<String>,
    pub expires_at_unix: u64,
    pub reason: String,
}

/// Gail's answer to "may this host's endpoint restart now?".
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GateDecision {
    pub host: String,
    pub allow: bool,
    pub idle: bool,
    pub in_flight: usize,
    pub failover: bool,
    pub healthy_peers: Vec<String>,
    pub unique_tier: bool,
    pub reason: String,
}

/// Quote one argument for a systemd `ExecStart=` line.
pub fn systemd_quote(arg: &str) -> String {
    let escaped = arg.replace('%', "%%");
    if !escaped.is_empty()
        && escaped
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || "-_./:=,+@".contains(ch))
    {
        return escaped;
    }
    format!(
        "\"{}\"",
        escaped
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('$', "$$")
    )
}

pub fn model_dir(models_dir: &str, desired: &DesiredModel) -> PathBuf {
    Path::new(models_dir)
        .join(desired.repo.replace('/', "__"))
        .join(desired.revision.as_deref().unwrap_or("main"))
}

/// The first shard; llama.cpp finds the others next to it.
pub fn model_path(models_dir: &str, desired: &DesiredModel) -> Option<PathBuf> {
    let mut names: Vec<&str> = desired
        .files
        .iter()
        .map(|file| file.name.as_str())
        .collect();
    names.sort();
    names
        .first()
        .map(|name| model_dir(models_dir, desired).join(name))
}

/// First llama.cpp build known to take `--device none`.
pub const DEVICE_NONE_MIN_BUILD: u32 = 5000;

/// Placement arguments and environment for a canary. A CPU-only canary
/// must never create a GPU context (no VRAM taken from production or a
/// co-tenant, no load failure because of them): no visible devices, no
/// offload devices, no layers.
pub fn cpu_only_placement(
    cpu_only: bool,
    desired: &DesiredModel,
    llama_build: Option<u32>,
) -> (Vec<String>, Vec<(String, String)>) {
    if !cpu_only {
        return (desired.extra_args.clone(), Vec::new());
    }
    let mut args = vec!["-ngl".to_string(), "0".to_string()];
    // An unknown flag would fail the load, so only on a known build.
    if llama_build.is_some_and(|build| build >= DEVICE_NONE_MIN_BUILD) {
        args.extend(["--device".to_string(), "none".to_string()]);
    }
    let env = [
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ]
    .into_iter()
    .map(|key| (key.to_string(), String::new()))
    .collect();
    (args, env)
}

/// Touch the managed marker of a model directory (the plan wants it now).
fn mark_wanted(dir: &Path) {
    let marker = dir.join(facts::MANAGED_MARKER);
    if let Err(error) = fs::write(&marker, format!("{}\n", now_unix())) {
        tracing::warn!(%error, path = %marker.display(), "model rotation: cannot mark the model directory");
    }
}

fn llama_args(model: &Path, alias: &str, base: &[String], extra: &[String]) -> Vec<String> {
    let mut args = vec![
        "--model".to_string(),
        model.display().to_string(),
        "--alias".to_string(),
        alias.to_string(),
    ];
    args.extend(base.iter().cloned());
    args.extend(extra.iter().cloned());
    args
}

pub fn render_dropin(
    exec: &RotationExecutorConfig,
    plan_id: &str,
    desired: &DesiredModel,
) -> String {
    let model = model_path(&exec.models_dir, desired).unwrap_or_default();
    let mut line = vec![systemd_quote(&exec.llama_server_bin)];
    line.extend(
        llama_args(
            &model,
            &desired.alias,
            &exec.serve_args,
            &desired.extra_args,
        )
        .iter()
        .map(|arg| systemd_quote(arg)),
    );
    format!(
        "# Managed by `gail --role model-rotator` (plan {plan_id}).\n\
         # Delete this file and restart the unit to return to the Ansible-rendered model.\n\
         [Service]\n\
         ExecStart=\n\
         ExecStart={}\n",
        line.join(" ")
    )
}

fn mem_available_gib() -> Option<f64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("MemAvailable:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<f64>().ok())
        .map(|kb| kb / 1024.0 / 1024.0)
}

/// `(VmRSS, RssAnon, RssFile)` of a process, GiB.
fn resident(pid: u32) -> (Option<f64>, Option<f64>, Option<f64>) {
    facts::parse_proc_status(&fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default())
}

/// VRAM a process holds, GiB (nvidia-smi; `None` without a GPU).
fn process_vram_gib(nvidia_smi: &str, pid: u32) -> Option<f64> {
    let output = Command::new(nvidia_smi)
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    facts::parse_nvidia_apps(&String::from_utf8_lossy(&output.stdout))
        .get(&pid)
        .copied()
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 4 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Extract the first `{...}` object from model output (code fences and
/// `<think>` blocks tolerated).
fn first_json_object(text: &str) -> Option<Value> {
    let text = match text.rfind("</think>") {
        Some(index) => &text[index + "</think>".len()..],
        None => text,
    };
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end > start)
        .then(|| serde_json::from_str(&text[start..=end]).ok())
        .flatten()
}

pub struct Executor {
    pub config: ModelRotationConfig,
    pub client: Client,
    pub launcher: Box<dyn CanaryLauncher>,
    pub service: Box<dyn ServiceControl>,
    pub token: Option<String>,
    /// Production endpoint, default `http://127.0.0.1:<service_port>`.
    pub service_base: String,
    pub mem_available: Box<dyn Fn() -> Option<f64> + Send + Sync>,
    /// Measures the host (blocking; tests substitute a fake).
    pub collect_facts: Arc<dyn Fn(&FactsRequest) -> HostFacts + Send + Sync>,
    pub health_poll: Duration,
    /// Holding Gail's rotation lease (released at the end of the run).
    pub lease_held: std::sync::atomic::AtomicBool,
    /// Renews the lease while it is held (a short TTL frees it soon after a
    /// crash; renewals keep it through a long canary or eval).
    pub lease_renewal: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// What the renewals last heard: until when the lease is known to be
    /// held, and whether Gail refused a renewal.
    pub lease_state: Arc<LeaseState>,
}

/// Shared between the run and its renewal task.
#[derive(Debug, Default)]
pub struct LeaseState {
    pub valid_until_unix: std::sync::atomic::AtomicU64,
    pub refused: std::sync::atomic::AtomicBool,
}

impl Drop for Executor {
    /// No renewals outlive the run (the lease then expires on its own).
    fn drop(&mut self) {
        if let Ok(mut renewal) = self.lease_renewal.lock()
            && let Some(task) = renewal.take()
        {
            task.abort();
        }
    }
}

impl Executor {
    pub fn from_config(config: &GailConfig) -> Result<Self> {
        let rotation = config.model_rotation.clone();
        let exec = &rotation.executor;
        if exec.host_id.is_empty() {
            return Err(GailError::invalid_config(
                "model_rotation.executor.host_id must be set for the model-rotator role",
            ));
        }
        let token = std::env::var(&exec.gail_token_env)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        let service_base = format!("http://127.0.0.1:{}", exec.service_port);
        Ok(Self {
            service: Box::new(SystemdService::from_config(exec)),
            launcher: Box::new(ProcessLauncher),
            client: Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .build()?,
            token,
            service_base,
            mem_available: Box::new(mem_available_gib),
            collect_facts: Arc::new(facts::collect),
            health_poll: Duration::from_secs(2),
            lease_held: Default::default(),
            lease_renewal: Default::default(),
            lease_state: Default::default(),
            config: rotation,
        })
    }

    fn exec(&self) -> &RotationExecutorConfig {
        &self.config.executor
    }

    fn status_path(&self) -> PathBuf {
        let dir = self
            .exec()
            .status_dir
            .clone()
            .unwrap_or_else(|| self.config.status_dir.clone());
        Path::new(&dir).join(format!("{}.json", self.exec().host_id))
    }

    fn authed(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.token.as_deref() {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    pub async fn load_plan(&self) -> Result<RotationPlan> {
        if let Some(url) = self
            .exec()
            .plan_url
            .as_deref()
            .filter(|url| !url.trim().is_empty())
        {
            let response = self
                .authed(self.client.get(url).timeout(Duration::from_secs(30)))
                .send()
                .await?;
            let status = response.status();
            if !status.is_success() {
                return Err(GailError::upstream(
                    "gail",
                    Some(status),
                    format!("plan read returned {status}"),
                ));
            }
            return Ok(response.json().await?);
        }
        let path = self
            .exec()
            .plan_path
            .clone()
            .unwrap_or_else(|| self.config.plan_path.clone());
        let raw = fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    async fn served_models(&self, base: &str) -> Option<Vec<String>> {
        let response = self
            .client
            .get(format!("{base}/v1/models"))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        let body: Value = response.json().await.ok()?;
        Some(
            body.get("data")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
        )
    }

    async fn wait_healthy(
        &self,
        base: &str,
        timeout: Duration,
        mut watch: Watch<'_>,
    ) -> std::result::Result<(), NotHealthy> {
        let deadline = Instant::now() + timeout;
        let mut down_polls = 0u32;
        loop {
            match &mut watch {
                Watch::Process(process) => {
                    if process.exited() {
                        return Err(NotHealthy::Exited(
                            "llama-server exited during load".to_string(),
                        ));
                    }
                }
                Watch::Unit => match self.service.unit_state() {
                    UnitState::Failed => {
                        return Err(NotHealthy::Exited(
                            "the unit failed during load".to_string(),
                        ));
                    }
                    // A restart passes through inactive briefly; three polls
                    // in a row is a unit that is not coming back.
                    UnitState::Down => {
                        down_polls += 1;
                        if down_polls >= 3 {
                            return Err(NotHealthy::Exited(
                                "the unit stopped during load".to_string(),
                            ));
                        }
                    }
                    UnitState::Up | UnitState::Unknown => down_polls = 0,
                },
                Watch::Nothing => {}
            }
            if let Ok(response) = self
                .client
                .get(format!("{base}/health"))
                .timeout(Duration::from_secs(5))
                .send()
                .await
                && response.status() == StatusCode::OK
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(NotHealthy::TimedOut(format!(
                    "not healthy within {}s",
                    timeout.as_secs()
                )));
            }
            tokio::time::sleep(self.health_poll).await;
        }
    }

    /// One chat completion that must return the requested JSON object.
    /// `json_ok` is `None` when the request went unanswered (timeout,
    /// transport or transient status): no verdict.
    async fn smoke(&self, base: &str, alias: &str) -> (Option<bool>, Option<f64>, String) {
        let started = Instant::now();
        let body = json!({
            "model": alias,
            "messages": [{
                "role": "user",
                "content": "Reply with only this JSON object and nothing else: {\"ok\": true, \"n\": 7}",
            }],
            "max_tokens": self.exec().smoke_max_tokens,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let timeout = Duration::from_secs(self.exec().eval_request_timeout_seconds);
        let response = match self
            .client
            .post(format!("{base}/v1/chat/completions"))
            .timeout(timeout)
            .json(&body)
            .send()
            .await
        {
            Ok(response) => response,
            Err(error) => {
                return (None, None, format!("smoke request unanswered: {error}"));
            }
        };
        let status = response.status();
        if !status.is_success() {
            let verdict = (!eval::transient_status(status)).then_some(false);
            return (verdict, None, format!("smoke returned {status}"));
        }
        let payload: Value = match response.json().await {
            Ok(payload) => payload,
            Err(error) if error.is_decode() => {
                return (Some(false), None, format!("smoke body: {error}"));
            }
            Err(error) => return (None, None, format!("smoke body unanswered: {error}")),
        };
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        let tokens_per_second = payload
            .pointer("/timings/predicted_per_second")
            .and_then(Value::as_f64)
            .or_else(|| {
                payload
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_f64)
                    .map(|tokens| tokens / elapsed)
            })
            .map(|value| (value * 10.0).round() / 10.0);
        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let json_ok = first_json_object(content).is_some_and(|value| {
            value.get("ok") == Some(&Value::Bool(true))
                && value.get("n").and_then(Value::as_i64) == Some(7)
        });
        let detail = if json_ok {
            "JSON smoke test passed".to_string()
        } else {
            format!("JSON smoke test failed: {:.120}", content)
        };
        (Some(json_ok), tokens_per_second, detail)
    }

    /// Verify-or-fetch every file of `desired`. Returns the model path.
    pub async fn ensure_files(
        &self,
        desired: &DesiredModel,
    ) -> std::result::Result<PathBuf, (Outcome, String)> {
        let dir = model_dir(&self.exec().models_dir, desired);
        fs::create_dir_all(&dir)
            .map_err(|error| (Outcome::Refused, format!("models dir: {error}")))?;
        // Mark the directory as ours and wanted now (stranded cleanup only
        // ever removes marked directories the plan stopped wanting).
        mark_wanted(&dir);
        let mut missing_bytes = 0u64;
        for file in &desired.files {
            let path = dir.join(&file.name);
            if !self.verified(&path, file.sha256.as_deref(), file.size) {
                let partial = fs::metadata(part_path(&path))
                    .map(|meta| meta.len())
                    .unwrap_or(0);
                missing_bytes += file.size.saturating_sub(partial);
            }
        }
        if missing_bytes > 0 {
            let available = fs2::available_space(&dir).unwrap_or(0);
            let need = missing_bytes as f64 + self.config.disk_margin_gib * super::GIB;
            if (available as f64) < need {
                return Err((
                    Outcome::Refused,
                    format!(
                        "refused_disk: need {:.1} GiB incl. margin, {:.1} GiB free in {}",
                        need / super::GIB,
                        bytes_to_gib(available),
                        dir.display()
                    ),
                ));
            }
        }
        for file in &desired.files {
            let path = dir.join(&file.name);
            if self.verified(&path, file.sha256.as_deref(), file.size) {
                continue;
            }
            self.fetch_file(
                desired,
                &file.name,
                file.size,
                file.sha256.as_deref(),
                &path,
            )
            .await
            .map_err(|error| (Outcome::Pending, format!("download {}: {error}", file.name)))?;
        }
        model_path(&self.exec().models_dir, desired)
            .ok_or((Outcome::Refused, "plan lists no files".to_string()))
    }

    fn verified(&self, path: &Path, sha256: Option<&str>, size: u64) -> bool {
        let Ok(meta) = fs::metadata(path) else {
            return false;
        };
        if meta.len() != size {
            return false;
        }
        match sha256 {
            Some(expected) => fs::read_to_string(marker_path(path))
                .map(|marker| marker.trim().eq_ignore_ascii_case(expected))
                .unwrap_or(false),
            None => true,
        }
    }

    async fn fetch_file(
        &self,
        desired: &DesiredModel,
        name: &str,
        size: u64,
        sha256: Option<&str>,
        dest: &Path,
    ) -> std::result::Result<(), String> {
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let part = part_path(dest);
        let mut from_mirror = false;
        for mirror in &self.exec().mirror_dirs {
            let candidate = Path::new(mirror).join(&desired.repo).join(name);
            if fs::metadata(&candidate).is_ok_and(|meta| meta.len() == size) {
                fs::copy(&candidate, &part).map_err(|error| format!("mirror copy: {error}"))?;
                from_mirror = true;
                break;
            }
        }
        if !from_mirror {
            self.download(desired, name, &part).await?;
        }
        let actual_size = fs::metadata(&part).map(|meta| meta.len()).unwrap_or(0);
        if actual_size != size {
            return Err(format!("size {actual_size} != expected {size}"));
        }
        if let Some(expected) = sha256 {
            let part_for_hash = part.clone();
            let actual = tokio::task::spawn_blocking(move || sha256_file(&part_for_hash))
                .await
                .map_err(|error| error.to_string())?
                .map_err(|error| error.to_string())?;
            if !actual.eq_ignore_ascii_case(expected) {
                let _ = fs::remove_file(&part);
                return Err(format!("sha256 mismatch ({actual})"));
            }
        }
        fs::rename(&part, dest).map_err(|error| error.to_string())?;
        if let Some(expected) = sha256 {
            fs::write(marker_path(dest), format!("{expected}\n"))
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    /// Resumable download from the Hub, pinned to the plan's revision.
    async fn download(
        &self,
        desired: &DesiredModel,
        name: &str,
        part: &Path,
    ) -> std::result::Result<(), String> {
        let base = self
            .exec()
            .hf_base
            .clone()
            .unwrap_or_else(|| self.config.hf_api_base.clone());
        let revision = desired.revision.as_deref().unwrap_or("main");
        let url = format!(
            "{}/{}/resolve/{revision}/{name}",
            base.trim_end_matches('/'),
            desired.repo
        );
        let existing = fs::metadata(part).map(|meta| meta.len()).unwrap_or(0);
        let mut request = self
            .client
            .get(&url)
            .timeout(Duration::from_secs(self.exec().download_timeout_seconds));
        if existing > 0 {
            request = request.header(RANGE, format!("bytes={existing}-"));
        }
        let response = request.send().await.map_err(|error| error.to_string())?;
        let status = response.status();
        let append = match status {
            StatusCode::PARTIAL_CONTENT => true,
            StatusCode::OK => false,
            StatusCode::RANGE_NOT_SATISFIABLE => return Ok(()),
            other => return Err(format!("GET {url} returned {other}")),
        };
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(part)
            .map_err(|error| error.to_string())?;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| error.to_string())?;
            file.write_all(&chunk).map_err(|error| error.to_string())?;
        }
        file.sync_all().map_err(|error| error.to_string())?;
        Ok(())
    }

    async fn gate(&self) -> std::result::Result<GateDecision, String> {
        let Some(base) = self
            .exec()
            .gail_base_url
            .as_deref()
            .filter(|base| !base.trim().is_empty())
        else {
            return Err(
                "rotate needs model_rotation.executor.gail_base_url for the gate".to_string(),
            );
        };
        let url = format!(
            "{}/v1/model-rotation/gate?host={}",
            base.trim_end_matches('/'),
            self.exec().host_id
        );
        let response = self
            .authed(self.client.get(&url).timeout(Duration::from_secs(15)))
            .send()
            .await
            .map_err(|error| format!("gate request: {error}"))?;
        if !response.status().is_success() {
            return Err(format!("gate returned {}", response.status()));
        }
        response
            .json()
            .await
            .map_err(|error| format!("gate body: {error}"))
    }

    fn gail_base(&self) -> Option<String> {
        self.exec()
            .gail_base_url
            .as_deref()
            .map(str::trim)
            .filter(|base| !base.is_empty())
            .map(|base| base.trim_end_matches('/').to_string())
    }

    /// Take (or keep) Gail's rotation lease for this run: at most one host
    /// per tier, and never the big advisor's host with another advisor
    /// host, is mid-canary, mid-swap or mid-incumbent-eval at a time.
    pub async fn acquire_lease(&self, purpose: &str) -> std::result::Result<LeaseDecision, String> {
        use std::sync::atomic::Ordering;
        let Some(base) = self.gail_base() else {
            return Err(
                "a canary or swap needs model_rotation.executor.gail_base_url for the lease"
                    .to_string(),
            );
        };
        let response = self
            .authed(
                self.client
                    .post(format!("{base}/v1/model-rotation/lease"))
                    .timeout(Duration::from_secs(15)),
            )
            .json(&json!({"host": self.exec().host_id, "purpose": purpose}))
            .send()
            .await
            .map_err(|error| format!("lease request: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("lease returned {status}"));
        }
        let decision: LeaseDecision = response
            .json()
            .await
            .map_err(|error| format!("lease body: {error}"))?;
        if decision.granted {
            self.lease_held.store(true, Ordering::SeqCst);
            self.lease_state
                .valid_until_unix
                .store(decision.expires_at_unix, Ordering::SeqCst);
            self.lease_state.refused.store(false, Ordering::SeqCst);
            self.renew_lease_while_held(&base, purpose, decision.expires_at_unix);
        }
        Ok(decision)
    }

    /// Renew the lease every third of its remaining life until it is
    /// released. If this process dies the renewals stop and the lease
    /// expires on its own within `policy.lease.ttl_seconds`.
    fn renew_lease_while_held(&self, base: &str, purpose: &str, expires_at_unix: u64) {
        let Ok(mut renewal) = self.lease_renewal.lock() else {
            return;
        };
        if renewal.as_ref().is_some_and(|task| !task.is_finished()) {
            return;
        }
        let every = |expires_at_unix: u64| {
            Duration::from_secs((expires_at_unix.saturating_sub(now_unix()) / 3).clamp(1, 3600))
        };
        let mut wait = every(expires_at_unix);
        let state = self.lease_state.clone();
        let request = self
            .authed(
                self.client
                    .post(format!("{base}/v1/model-rotation/lease"))
                    .timeout(Duration::from_secs(15)),
            )
            .json(&json!({"host": self.exec().host_id, "purpose": purpose}));
        *renewal = Some(tokio::spawn(async move {
            use std::sync::atomic::Ordering;
            loop {
                tokio::time::sleep(wait).await;
                let Some(request) = request.try_clone() else {
                    return;
                };
                match request.send().await {
                    Ok(response) if response.status().is_success() => {
                        match response.json::<LeaseDecision>().await {
                            Ok(decision) if decision.granted => {
                                state
                                    .valid_until_unix
                                    .store(decision.expires_at_unix, Ordering::SeqCst);
                                wait = every(decision.expires_at_unix);
                                continue;
                            }
                            Ok(decision) => {
                                // Someone else may hold it now: the run
                                // stops before its next production step.
                                tracing::warn!(reason = %decision.reason, "model rotation: lease renewal refused; the lease is lost");
                                state.refused.store(true, Ordering::SeqCst);
                                return;
                            }
                            Err(error) => {
                                tracing::warn!(%error, "model rotation: lease renewal unreadable")
                            }
                        }
                    }
                    Ok(response) => {
                        tracing::warn!(status = %response.status(), "model rotation: lease renewal failed");
                    }
                    Err(error) => tracing::warn!(%error, "model rotation: lease renewal failed"),
                }
                // Not renewed: try again soon, while the lease still runs
                // (it is lost once `valid_until_unix` passes).
                wait = every(state.valid_until_unix.load(Ordering::SeqCst))
                    .min(Duration::from_secs(15));
            }
        }));
    }

    /// Why the lease this run took is no longer held (a renewal was
    /// refused, or it ran out without one), if it is not.
    pub fn lease_lost(&self) -> Option<String> {
        use std::sync::atomic::Ordering;
        if !self.lease_held.load(Ordering::SeqCst) {
            return Some("no rotation lease is held".to_string());
        }
        if self.lease_state.refused.load(Ordering::SeqCst) {
            return Some("Gail refused the lease renewal".to_string());
        }
        let until = self.lease_state.valid_until_unix.load(Ordering::SeqCst);
        (now_unix() >= until).then(|| format!("the lease ran out at {until} without a renewal"))
    }

    /// Give the lease back (it also expires on its own).
    pub async fn release_lease(&self) {
        use std::sync::atomic::Ordering;
        if let Ok(mut renewal) = self.lease_renewal.lock()
            && let Some(task) = renewal.take()
        {
            task.abort();
        }
        self.lease_state.valid_until_unix.store(0, Ordering::SeqCst);
        self.lease_state.refused.store(false, Ordering::SeqCst);
        if !self.lease_held.swap(false, Ordering::SeqCst) {
            return;
        }
        let Some(base) = self.gail_base() else {
            return;
        };
        let url = format!(
            "{base}/v1/model-rotation/lease?host={}",
            self.exec().host_id
        );
        match self
            .authed(self.client.delete(&url).timeout(Duration::from_secs(15)))
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {}
            Ok(response) => {
                tracing::warn!(status = %response.status(), "model rotation: lease release refused (it expires on its own)");
            }
            Err(error) => {
                tracing::warn!(%error, "model rotation: lease release failed (it expires on its own)");
            }
        }
    }

    /// Fresh memory check right before a swap: the plan's facts can be
    /// hours old. In place, the incumbent's anonymous memory and VRAM come
    /// back; its page cache is already counted as available.
    async fn fits_now(&self, desired: &DesiredModel) -> std::result::Result<(), String> {
        let headroom = self.config.memory_headroom_gib;
        let fresh = self.gather_facts(None, &[]).await;
        let current = fresh.as_ref().and_then(|facts| facts.current.clone());
        let pid = self.service.main_pid();
        let (rss, anon, _) = match (&current, pid) {
            (Some(current), _) if current.rss_gib.is_some() => {
                (current.rss_gib, current.rss_anon_gib, current.rss_file_gib)
            }
            (_, Some(pid)) => resident(pid),
            _ => (None, None, None),
        };
        let released = anon.or(rss).unwrap_or(0.0);
        let available = fresh
            .as_ref()
            .and_then(|facts| facts.mem_available_gib)
            .or_else(|| (self.mem_available)());
        let Some(available) = available else {
            return Err("MemAvailable unreadable right before the swap".to_string());
        };
        let need = desired.estimate.ram_gib + headroom;
        let room = available + released;
        if need > room {
            return Err(format!(
                "swap needs {need:.1} GiB RAM incl. headroom, {room:.1} GiB now ({available:.1} available + {released:.1} from the incumbent)"
            ));
        }
        if let Some(cap) = fresh
            .as_ref()
            .and_then(|facts| facts.cgroup.as_ref())
            .and_then(|cgroup| cgroup.cap_gib())
            && desired.estimate.ram_gib > cap - 0.25
        {
            return Err(format!(
                "swap needs {:.1} GiB RAM, the unit's cgroup allows {cap:.1} GiB",
                desired.estimate.ram_gib
            ));
        }
        if desired.estimate.vram_gib > 0.05
            && let Some(free) = fresh.as_ref().and_then(HostFacts::vram_free_gib)
        {
            let incumbent = current.and_then(|current| current.vram_gib).unwrap_or(0.0);
            if desired.estimate.vram_gib > free + incumbent + 0.5 {
                return Err(format!(
                    "swap needs {:.1} GiB VRAM, {:.1} GiB now ({free:.1} free + {incumbent:.1} from the incumbent)",
                    desired.estimate.vram_gib,
                    free + incumbent
                ));
            }
        }
        Ok(())
    }

    /// Remove model directories this executor downloaded that the plan no
    /// longer wants (a deferred or superseded candidate, an old revision)
    /// once their marker is older than `stranded_grace_seconds`, or at once
    /// when the disk is below the margin. Never: an unmarked directory (the
    /// Ansible-rendered model), what the plan wants, what the unit runs or
    /// what its drop-in names.
    fn cleanup_stranded(&self, entry: &HostPlan, status: &HostStatus) -> Vec<String> {
        let exec = self.exec();
        if !exec.cleanup_stranded {
            return Vec::new();
        }
        let models_dir = Path::new(&exec.models_dir);
        let disk_free = status
            .facts
            .as_ref()
            .and_then(|facts| facts.disk_free_gib)
            .or_else(|| fs2::available_space(models_dir).ok().map(bytes_to_gib));
        let disk_low = disk_free.is_some_and(|free| free < self.config.disk_margin_gib);
        let grace = exec.stranded_grace_seconds;
        let now = now_unix();
        let old = |path: &Path| {
            fs::metadata(path)
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .is_some_and(|time| now.saturating_sub(time.as_secs()) > grace)
        };
        let running = status
            .facts
            .as_ref()
            .and_then(|facts| facts.current.as_ref())
            .and_then(|current| current.model_path.clone());
        let dropin = self
            .service
            .read_dropin()
            .ok()
            .flatten()
            .unwrap_or_default();
        let in_use = |path: &Path| {
            let shown = path.display().to_string();
            running
                .as_deref()
                .is_some_and(|running| Path::new(running).starts_with(path))
                || dropin.contains(&shown)
        };
        let wanted = entry.desired.as_ref();
        let wanted_dir = wanted.map(|desired| model_dir(&exec.models_dir, desired));
        let mut removed = Vec::new();
        for stored in facts::scan_stored(models_dir) {
            if !stored.managed {
                continue;
            }
            let dir = models_dir
                .join(stored.repo.replace('/', "__"))
                .join(&stored.revision);
            let is_dir = fs::symlink_metadata(&dir).is_ok_and(|meta| meta.is_dir());
            if !is_dir {
                continue;
            }
            if wanted_dir.as_deref() == Some(dir.as_path()) {
                // The wanted directory: drop other quants' files (partial or
                // complete) that nothing runs.
                let Some(desired) = wanted else { continue };
                let running_stem = running
                    .as_deref()
                    .and_then(|running| Path::new(running).strip_prefix(&dir).ok())
                    .map(|relative| shard_stem(&relative.to_string_lossy()));
                for name in stored.files.keys() {
                    if desired.files.iter().any(|file| &file.name == name)
                        || running_stem.as_deref() == Some(shard_stem(name).as_str())
                    {
                        continue;
                    }
                    let path = dir.join(name);
                    let part = part_path(&path);
                    let stale = disk_low || (old(&path) || old(&part));
                    if !stale || in_use(&path) {
                        continue;
                    }
                    for victim in [path.clone(), part, marker_path(&path)] {
                        if fs::symlink_metadata(&victim).is_ok_and(|meta| meta.is_file())
                            && fs::remove_file(&victim).is_ok()
                        {
                            removed.push(victim.display().to_string());
                        }
                    }
                }
                continue;
            }
            if in_use(&dir) {
                continue;
            }
            if !(disk_low || old(&dir.join(facts::MANAGED_MARKER))) {
                continue;
            }
            match fs::remove_dir_all(&dir) {
                Ok(()) => {
                    removed.push(dir.display().to_string());
                    if let Some(parent) = dir.parent() {
                        // Only when empty.
                        let _ = fs::remove_dir(parent);
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, path = %dir.display(), "model rotation: stranded cleanup failed");
                }
            }
        }
        removed
    }

    /// llama-server's Prometheus metrics (needs `--metrics`).
    async fn metrics_text(&self, base: &str) -> Option<String> {
        let response = self
            .client
            .get(format!("{base}/metrics"))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.text().await.ok()
    }

    /// Measure the host: memory, cgroup, disk, storage, GPUs, CPU, the
    /// llama.cpp build and what the unit serves.
    async fn gather_facts(
        &self,
        desired: Option<&DesiredModel>,
        served: &[String],
    ) -> Option<HostFacts> {
        let exec = self.exec();
        if !exec.collect_facts {
            return None;
        }
        let mut architectures: Vec<String> = Vec::new();
        if let Some(desired) = desired {
            for arch in [&desired.gguf_architecture, &desired.architecture]
                .into_iter()
                .flatten()
            {
                if !architectures.contains(arch) {
                    architectures.push(arch.clone());
                }
            }
        }
        let request = FactsRequest {
            models_dir: exec.models_dir.clone(),
            llama_server_bin: exec.llama_server_bin.clone(),
            unit: exec.llama_service.trim_end_matches(".service").to_string(),
            main_pid: self.service.main_pid(),
            nvidia_smi: exec.nvidia_smi_bin.clone(),
            architectures,
            serve_args: exec.serve_args.clone(),
        };
        let collect = self.collect_facts.clone();
        let mut facts = match tokio::task::spawn_blocking(move || collect(&request)).await {
            Ok(facts) => facts,
            Err(error) => {
                tracing::warn!(%error, "model rotation: fact collection failed");
                return None;
            }
        };
        let current = facts.current.get_or_insert_with(ServedFacts::default);
        current.models = served.to_vec();
        if let Some(text) = self.metrics_text(&self.service_base).await {
            let (generation, prompt, predicted, prompt_total) = facts::parse_llama_metrics(&text);
            current.generation_tps = generation;
            current.prompt_tps = prompt;
            current.tokens_predicted_total = predicted;
            current.prompt_tokens_total = prompt_total;
        }
        if current == &ServedFacts::default() {
            facts.current = None;
        }
        facts.sanitize();
        Some(facts)
    }

    /// Storage under the models directory: measured, else the plan's view.
    fn storage_of(status: &HostStatus, entry: &HostPlan) -> StorageClass {
        status
            .facts
            .as_ref()
            .map(|facts| facts.storage.class)
            .filter(|class| *class != StorageClass::Unknown)
            .or_else(|| entry.capacity.as_ref().map(|capacity| capacity.storage))
            .unwrap_or_default()
    }

    /// Check a running endpoint: the eval set (or, with `full_eval` off or
    /// `quality_eval` disabled, the JSON smoke test), memory and speed.
    async fn check_endpoint(
        &self,
        base: &str,
        alias: &str,
        pid: Option<u32>,
        incumbent: Option<&EvalSummary>,
        full_eval: bool,
    ) -> CanaryReport {
        let exec = self.exec();
        let policy = &self.config.policy;
        let mut report = CanaryReport::default();
        let mut notes = Vec::new();
        if full_eval && exec.quality_eval {
            let summary = eval::run(
                &self.client,
                base,
                alias,
                exec.eval_max_tokens,
                Duration::from_secs(exec.eval_request_timeout_seconds),
            )
            .await;
            report.json_ok = summary.json_ok();
            report.tokens_per_second = summary.generation_tps;
            report.prompt_tokens_per_second = summary.prompt_tps;
            notes.push(format!(
                "eval {:.3} ({}/{} tasks{})",
                summary.score,
                summary.passed,
                summary.total,
                if summary.errors > 0 {
                    format!(
                        ", {} unanswered (timeout/transport, not scored)",
                        summary.errors
                    )
                } else {
                    String::new()
                }
            ));
            // Verdicts only from answers: every unanswered task is counted
            // as passed (`best_case_score`), so a slow or busy endpoint is
            // never failed; the incumbent baseline is only used when it
            // was answered in full. Same rule, same timeout, both sides.
            let best = summary.best_case_score();
            if summary.json_answer() == Some(false) {
                report.failure = Some("json".to_string());
            } else if best < policy.min_quality_score {
                report.failure = Some("eval_floor".to_string());
                notes.push(format!("below the {:.2} floor", policy.min_quality_score));
            } else if let Some(incumbent) = incumbent.filter(|incumbent| incumbent.comparable())
                && best + 1e-9 < incumbent.score - policy.max_quality_regression
            {
                report.failure = Some("eval_regression".to_string());
                notes.push(format!(
                    "more than {:.2} below the incumbent's {:.3} ({})",
                    policy.max_quality_regression, incumbent.score, incumbent.alias
                ));
            } else if summary.errors > 0 {
                report.inconclusive = true;
                notes.push("inconclusive: retried on a later run".to_string());
            }
            report.eval = Some(summary);
        } else {
            let (json_ok, tokens_per_second, detail) = self.smoke(base, alias).await;
            report.json_ok = json_ok == Some(true);
            report.tokens_per_second = tokens_per_second;
            notes.push(detail);
            match json_ok {
                Some(false) => report.failure = Some("json".to_string()),
                None => {
                    report.inconclusive = true;
                    notes.push("inconclusive: retried on a later run".to_string());
                }
                Some(true) => {}
            }
        }
        if let Some(pid) = pid {
            let (rss, anon, file) = resident(pid);
            report.resident_gib = rss;
            report.resident_anon_gib = anon;
            report.resident_file_gib = file;
            report.vram_gib = process_vram_gib(&exec.nvidia_smi_bin, pid);
        }
        report.passed = report.failure.is_none() && !report.inconclusive;
        // Unanswered within the timeout and no speed measured: route
        // around it until a measurement says otherwise (routing only).
        report.usable = match report.tokens_per_second {
            Some(tps) => tps >= policy.unusable_below_tokens_per_second,
            None => !report.inconclusive,
        };
        notes.push(format!(
            "{} tok/s generation, {} tok/s prompt: {}",
            report
                .tokens_per_second
                .map(|tps| format!("{tps:.1}"))
                .unwrap_or_else(|| "?".to_string()),
            report
                .prompt_tokens_per_second
                .map(|tps| format!("{tps:.1}"))
                .unwrap_or_else(|| "?".to_string()),
            if report.usable {
                "usable".to_string()
            } else {
                format!(
                    "below the {:.2} tok/s routing floor, routed around (speed never fails a canary)",
                    policy.unusable_below_tokens_per_second
                )
            }
        ));
        report.detail = notes.join("; ");
        report
    }

    async fn canary(
        &self,
        model: &Path,
        desired: &DesiredModel,
        incumbent: Option<&EvalSummary>,
        storage: StorageClass,
        cpu_only: bool,
        llama_build: Option<u32>,
    ) -> (CanaryReport, Option<CanaryProcess>) {
        let exec = self.exec();
        let mut base_args = vec![
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            exec.canary_port.to_string(),
            "-c".to_string(),
            exec.canary_ctx_size.to_string(),
            "--parallel".to_string(),
            "1".to_string(),
        ];
        // Storage that pages well serves lazy tables and cold experts from
        // disk, so the canary runs as production would (mmap). Otherwise
        // every weight is loaded and RSS is the true footprint.
        let mmap = storage.pages_well();
        if !mmap {
            base_args.push("--no-mmap".to_string());
        }
        let (placement, env) = cpu_only_placement(cpu_only, desired, llama_build);
        let mut args = llama_args(model, &desired.alias, &base_args, &placement);
        if let Some(threads) = exec.canary_threads {
            args.extend(["--threads".to_string(), threads.to_string()]);
        }
        let failed = |detail: String, failure: Option<&str>| CanaryReport {
            side_by_side: true,
            cpu_only,
            mmap,
            failure: failure.map(str::to_string),
            ctx_size: Some(exec.canary_ctx_size),
            parallel: Some(1),
            detail,
            ..CanaryReport::default()
        };
        let mut process = match self.launcher.launch(
            Path::new(&exec.llama_server_bin),
            &args,
            &env,
            exec.canary_port,
        ) {
            Ok(process) => process,
            Err(error) => {
                return (failed(format!("canary launch failed: {error}"), None), None);
            }
        };
        let base = process.base_url.clone();
        if let Err(error) = self
            .wait_healthy(
                &base,
                Duration::from_secs(exec.canary_start_timeout_seconds),
                Watch::Process(&mut process),
            )
            .await
        {
            // Not serving at all within the start timeout (or exited) is a
            // load failure; slow *serving* never is.
            return (
                failed(format!("canary {}", error.detail()), Some("load")),
                None,
            );
        }
        let mut report = self
            .check_endpoint(&base, &desired.alias, process.pid, incumbent, true)
            .await;
        report.side_by_side = true;
        report.cpu_only = cpu_only;
        report.mmap = mmap;
        report.ctx_size = Some(exec.canary_ctx_size);
        report.parallel = Some(1);
        if cpu_only {
            // CPU speed says nothing about the planned GPU placement.
            report.usable = true;
            report.detail = format!(
                "{}; CPU-only functional canary (production holds the VRAM)",
                report.detail
            );
        }
        (report, Some(process))
    }

    fn base_status(
        &self,
        plan: Option<&RotationPlan>,
        entry: Option<&HostPlan>,
        mode: Option<RotationMode>,
    ) -> HostStatus {
        let desired = entry.and_then(|entry| entry.desired.as_ref());
        HostStatus {
            schema: STATUS_SCHEMA.to_string(),
            host: self.exec().host_id.clone(),
            plan_id: plan.map(|plan| plan.plan_id.clone()),
            mode,
            desired_alias: desired.map(|desired| desired.alias.clone()),
            desired_repo: desired.map(|desired| desired.repo.clone()),
            desired_revision: desired.and_then(|desired| desired.revision.clone()),
            desired_quant: desired.map(|desired| desired.quant.clone()),
            executor_version: env!("CARGO_PKG_VERSION").to_string(),
            ..HostStatus::default()
        }
    }

    fn previous_status(&self) -> Option<HostStatus> {
        let bytes = fs::read(self.status_path()).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    pub fn write_status(&self, status: &mut HostStatus) {
        status.updated_at = now_rfc3339();
        status.sanitize();
        match serde_json::to_vec_pretty(status) {
            Ok(bytes) => {
                if let Err(error) = write_atomic(&self.status_path(), &bytes) {
                    tracing::warn!(%error, path = %self.status_path().display(), "model rotation: status write failed");
                }
            }
            Err(error) => tracing::warn!(%error, "model rotation: status encode failed"),
        }
    }

    /// POST the status to Gail, so the planner sees this host's facts.
    /// Failures are logged only.
    async fn report(&self, status: &HostStatus) {
        let exec = self.exec();
        if !exec.report_to_gail {
            return;
        }
        let Some(base) = exec
            .gail_base_url
            .as_deref()
            .filter(|base| !base.trim().is_empty())
        else {
            return;
        };
        let url = format!("{}/v1/model-rotation/status", base.trim_end_matches('/'));
        match self
            .authed(self.client.post(&url).timeout(Duration::from_secs(15)))
            .json(status)
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {}
            Ok(response) => {
                tracing::warn!(status = %response.status(), "model rotation: Gail refused the status report");
            }
            Err(error) => tracing::warn!(%error, "model rotation: status report failed"),
        }
    }

    /// One pass. Always writes a status file.
    pub async fn run_once(&self) -> (Outcome, HostStatus) {
        // One run per host: a second one (a timer overlap, a manual run)
        // would fight over the canary port and the unit. It exits at once
        // and writes and reports nothing, because a report ends the host's
        // lease, which the running one holds.
        let _run_lock = match self.lock_run() {
            Ok(lock) => lock,
            Err(early) => return *early,
        };
        let (outcome, mut status) = self.run_inner().await;
        self.release_lease().await;
        tracing::info!(
            host = %status.host,
            state = %status.state,
            exit = outcome.exit_code(),
            detail = %status.detail,
            "model rotation executor finished"
        );
        self.write_status(&mut status);
        self.report(&status).await;
        (outcome, status)
    }

    /// The host-local run lock (`executor.run_lock_path`), held until the
    /// returned file is dropped.
    fn lock_run(&self) -> std::result::Result<File, Box<(Outcome, HostStatus)>> {
        let path = Path::new(&self.exec().run_lock_path);
        let early = |outcome, state: &str, detail: String| {
            Box::new((
                outcome,
                HostStatus {
                    schema: STATUS_SCHEMA.to_string(),
                    host: self.exec().host_id.clone(),
                    state: state.to_string(),
                    detail,
                    ..HostStatus::default()
                },
            ))
        };
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            let _ = fs::create_dir_all(parent);
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .map_err(|error| {
                early(
                    Outcome::Refused,
                    "run_lock_unavailable",
                    format!("cannot open {}: {error}", path.display()),
                )
            })?;
        if file.try_lock_exclusive().is_err() {
            return Err(early(
                Outcome::Busy,
                "busy_run",
                format!(
                    "another model-rotator run holds {}; this one exits without touching anything",
                    path.display()
                ),
            ));
        }
        Ok(file)
    }

    /// Refresh the incumbent's eval baseline when it is missing, stale or
    /// for another model (canary and rotate modes only).
    async fn refresh_incumbent_eval(&self, status: &mut HostStatus) {
        let exec = self.exec();
        let Some(alias) = status.served_models.first().cloned() else {
            return;
        };
        let fresh = status.incumbent_eval.as_ref().is_some_and(|eval| {
            eval.comparable()
                && eval.alias.eq_ignore_ascii_case(&alias)
                && now_unix().saturating_sub(eval.measured_at_unix)
                    <= exec.incumbent_eval_max_age_seconds
        });
        if fresh || !exec.quality_eval {
            return;
        }
        // The eval loads the production slot: only under the rotation lease
        // and with the endpoint idle, like a swap; otherwise a later run.
        match self.acquire_lease("incumbent_eval").await {
            Ok(decision) if decision.granted => {}
            Ok(decision) => {
                tracing::info!(reason = %decision.reason, "model rotation: incumbent eval deferred (lease)");
                return;
            }
            Err(error) => {
                tracing::info!(%error, "model rotation: incumbent eval deferred (no lease)");
                return;
            }
        }
        match self.gate().await {
            Ok(decision) if decision.idle => {}
            Ok(decision) => {
                tracing::info!(
                    in_flight = decision.in_flight,
                    "model rotation: incumbent eval deferred (endpoint busy)"
                );
                return;
            }
            Err(error) => {
                tracing::info!(%error, "model rotation: incumbent eval deferred (no gate)");
                return;
            }
        }
        let summary = eval::run(
            &self.client,
            &self.service_base,
            &alias,
            exec.eval_max_tokens,
            Duration::from_secs(exec.eval_request_timeout_seconds),
        )
        .await;
        // A baseline with unanswered tasks would understate the incumbent.
        if summary.comparable() {
            status.incumbent_eval = Some(summary);
        }
    }

    /// Take the lease or say why not: `Some(return value)` when the run must
    /// stop here.
    async fn lease_or_wait(
        &self,
        status: &mut HostStatus,
        purpose: &str,
    ) -> Option<(Outcome, HostStatus)> {
        match self.acquire_lease(purpose).await {
            Ok(decision) if decision.granted => None,
            Ok(decision) if decision.refused => {
                status.state = "refused_lease".to_string();
                status.detail = decision.reason;
                Some((Outcome::Refused, status.clone()))
            }
            Ok(decision) if decision.holders.is_empty() => {
                // Not held by anyone: Gail could not record the grant.
                status.state = "lease_unavailable".to_string();
                status.detail = decision.reason;
                Some((Outcome::Pending, status.clone()))
            }
            Ok(decision) => {
                status.state = "busy_lease".to_string();
                status.detail = format!(
                    "rotation lease held by {}: {}",
                    if decision.holders.is_empty() {
                        "another host".to_string()
                    } else {
                        decision.holders.join(", ")
                    },
                    decision.reason
                );
                Some((Outcome::Busy, status.clone()))
            }
            Err(error) => {
                let no_config = self.gail_base().is_none();
                status.state = if no_config {
                    "refused_lease".to_string()
                } else {
                    "lease_unavailable".to_string()
                };
                status.detail = error;
                Some((
                    if no_config {
                        Outcome::Refused
                    } else {
                        Outcome::Pending
                    },
                    status.clone(),
                ))
            }
        }
    }

    async fn run_inner(&self) -> (Outcome, HostStatus) {
        // Every path carries the failures and the baseline forward: a status
        // without them would let the planner pick a candidate that just
        // failed here (and swap and roll back production again).
        let previous = self.previous_status();
        let carried = |mut status: HostStatus, whole: bool| {
            if let Some(previous) = previous.as_ref() {
                status.failed_candidates = previous.failed_candidates.clone();
                status.incumbent_eval = previous.incumbent_eval.clone();
                status.inconclusive = previous.inconclusive.clone();
                if whole {
                    // Nothing measured this run: the last measurement (with
                    // its own age) is still the best the planner has.
                    status.facts = previous.facts.clone();
                    status.served_models = previous.served_models.clone();
                    status.usable = previous.usable;
                }
            }
            status
        };
        let plan = match self.load_plan().await {
            Ok(plan) => plan,
            Err(error) => {
                let mut status = carried(self.base_status(None, None, None), true);
                status.state = "plan_unavailable".to_string();
                status.detail = error.to_string();
                return (Outcome::Pending, status);
            }
        };
        let Some(entry) = plan.host(&self.exec().host_id).cloned() else {
            let mut status = carried(self.base_status(Some(&plan), None, None), true);
            status.state = "no_plan_entry".to_string();
            status.detail = "the plan has no entry for this host".to_string();
            return (Outcome::Done, status);
        };
        let mode = plan.mode.min(self.exec().mode);
        let mut status = carried(
            self.base_status(Some(&plan), Some(&entry), Some(mode)),
            false,
        );
        status.served_models = self
            .served_models(&self.service_base)
            .await
            .unwrap_or_default();
        let rotating = matches!(entry.action, PlanAction::Rotate);
        let planned = entry.desired.as_ref().filter(|_| rotating);
        status.facts = self.gather_facts(planned, &status.served_models).await;
        if mode != RotationMode::PlanOnly {
            status.cleaned_up = self.cleanup_stranded(&entry, &status);
            self.refresh_incumbent_eval(&mut status).await;
        }
        // The unit's measured speed: llama-server metrics, else the eval.
        let served_speed = status
            .facts
            .as_ref()
            .and_then(|facts| facts.current.as_ref())
            .and_then(|current| current.generation_tps)
            .or_else(|| {
                status
                    .incumbent_eval
                    .as_ref()
                    .filter(|eval| {
                        status
                            .served_models
                            .iter()
                            .any(|served| served.eq_ignore_ascii_case(&eval.alias))
                    })
                    .and_then(|eval| eval.generation_tps)
            });
        if let Some(tps) = served_speed {
            status.usable = Some(tps >= self.config.policy.unusable_below_tokens_per_second);
            if let Some(facts) = status.facts.as_mut() {
                let current = facts.current.get_or_insert_with(ServedFacts::default);
                if current.generation_tps.is_none() {
                    current.generation_tps = Some(tps);
                    current.prompt_tps = status
                        .incumbent_eval
                        .as_ref()
                        .and_then(|eval| eval.prompt_tps);
                }
            }
        }
        let desired = match planned {
            Some(desired) => desired.clone(),
            None => {
                status.state = "keep".to_string();
                status.detail = entry.reason.clone();
                return (Outcome::Done, status);
            }
        };
        if status
            .served_models
            .iter()
            .any(|model| model.eq_ignore_ascii_case(&desired.alias))
        {
            status.state = "active".to_string();
            status.detail = format!("already serving {}", desired.alias);
            return (Outcome::Done, status);
        }
        if mode == RotationMode::PlanOnly {
            status.state = "planned".to_string();
            status.detail = entry.reason.clone();
            return (Outcome::Done, status);
        }
        // Unanswered last time: wait out the backoff before loading the
        // candidate again (no canary, no lease, no restart).
        if let Some(waiting) = status
            .inconclusive
            .as_ref()
            .filter(|previous| previous.is_for(&desired) && now_unix() < previous.retry_after_unix)
        {
            status.state = "inconclusive_backoff".to_string();
            status.detail = format!(
                "{} consecutive unanswered {} check(s) of {}; next try in {} s",
                waiting.count,
                waiting.stage.replace('_', "-"),
                desired.alias,
                waiting.retry_after_unix.saturating_sub(now_unix())
            );
            return (Outcome::Pending, status);
        }
        let bin = self.exec().llama_server_bin.clone();
        let pull_note = desired
            .llama_cpp_pull
            .map(|pull| format!(" (needs llama.cpp PR {pull})"))
            .unwrap_or_default();
        let build_note = || {
            let have = status
                .facts
                .as_ref()
                .and_then(|facts| facts.llama_cpp.build)
                .map(|build| format!(" b{build}"))
                .unwrap_or_default();
            let need = desired
                .min_llama_cpp_build
                .map(|build| format!("; the plan needs llama.cpp >= b{build}"))
                .unwrap_or_default();
            format!(
                "{have}{need}{pull_note}: install the prebuilt llama.cpp artefact for this host (docs/model-rotation.md); the executor never builds llama.cpp"
            )
        };
        // Refuse before downloading a model the build cannot load. A known
        // build number decides first: an architecture name can predate the
        // implementation a release needs.
        let reported_build = status
            .facts
            .as_ref()
            .and_then(|facts| facts.llama_cpp.build);
        if let (Some(required), Some(build)) = (desired.min_llama_cpp_build, reported_build)
            && build < required
        {
            status.state = "refused_llama_cpp".to_string();
            status.detail = format!("{bin} is too old for {}{}", desired.alias, build_note());
            return (Outcome::Refused, status);
        }
        if let Some(arch) = desired.gguf_architecture.as_deref() {
            let known = status
                .facts
                .as_ref()
                .and_then(|facts| facts.llama_cpp.architectures.get(arch).copied())
                .or_else(|| gguf::llama_build_knows_architecture(Path::new(&bin), arch).ok());
            if known == Some(false) {
                status.state = "refused_llama_cpp".to_string();
                status.detail =
                    format!("{bin} does not know architecture `{arch}`{}", build_note());
                return (Outcome::Refused, status);
            }
        }
        let model = match self.ensure_files(&desired).await {
            Ok(model) => model,
            Err((outcome, detail)) => {
                status.state = if outcome == Outcome::Refused {
                    "refused_disk".to_string()
                } else {
                    "downloading".to_string()
                };
                status.detail = detail;
                return (outcome, status);
            }
        };
        match gguf::read_architecture(&model) {
            Ok(Some(architecture)) => {
                status.architecture = Some(architecture.clone());
                match gguf::llama_build_knows_architecture(Path::new(&bin), &architecture) {
                    Ok(true) => {}
                    Ok(false) => {
                        status.state = "refused_llama_cpp".to_string();
                        status.detail = format!(
                            "{bin} does not know architecture `{architecture}`{}",
                            build_note()
                        );
                        return (Outcome::Refused, status);
                    }
                    Err(error) => {
                        status.state = "refused_llama_cpp".to_string();
                        status.detail = format!("cannot inspect llama.cpp build: {error}");
                        return (Outcome::Refused, status);
                    }
                }
            }
            Ok(None) | Err(_) => {
                status.state = "refused_model_file".to_string();
                status.detail = "first shard has no readable general.architecture".to_string();
                return (Outcome::Refused, status);
            }
        }
        let headroom = self.config.memory_headroom_gib;
        // Production holds its VRAM: a side-by-side canary that needs more
        // than is free runs on the CPU, as a functional check.
        let free_vram = status.facts.as_ref().and_then(HostFacts::vram_free_gib);
        let cpu_only = desired.estimate.vram_gib > 0.05
            && free_vram.is_some_and(|free| free < desired.estimate.vram_gib);
        let needed = if cpu_only {
            desired.estimate.ram_gib + desired.estimate.vram_gib + headroom
        } else {
            desired.estimate.ram_gib + headroom
        };
        // MemAvailable counts production's mmap'd weights as available; a
        // canary that took them would evict the incumbent (and on an HDD
        // host production would thrash). Only memory beyond production's
        // file-backed working set is spare.
        let incumbent_file = status
            .facts
            .as_ref()
            .and_then(|facts| facts.current.as_ref())
            .and_then(|current| current.rss_file_gib)
            .unwrap_or(0.0);
        let spare = (self.mem_available)().map(|available| available - incumbent_file);
        let side_by_side = spare.is_some_and(|spare| spare >= needed);
        let storage = Self::storage_of(&status, &entry);
        let incumbent = status.incumbent_eval.clone();
        let mut canary_passed_side_by_side = false;
        if side_by_side {
            if let Some(blocked) = self.lease_or_wait(&mut status, "canary").await {
                return blocked;
            }
            let llama_build = status
                .facts
                .as_ref()
                .and_then(|facts| facts.llama_cpp.build);
            let (report, process) = self
                .canary(
                    &model,
                    &desired,
                    incumbent.as_ref(),
                    storage,
                    cpu_only,
                    llama_build,
                )
                .await;
            drop(process);
            let passed = report.passed;
            let functional = report.failure.is_some();
            let inconclusive = report.inconclusive;
            let detail = report.detail.clone();
            status.canary = Some(report);
            if inconclusive && !functional {
                let exec = self.exec();
                status.record_inconclusive(
                    &desired,
                    "canary",
                    &detail,
                    exec.inconclusive_retry_base_seconds,
                    exec.inconclusive_retry_max_seconds,
                );
                status.state = "canary_inconclusive".to_string();
                status.detail = format!(
                    "{detail}; retried after {} s",
                    status
                        .inconclusive
                        .as_ref()
                        .map(|record| record.retry_after_unix.saturating_sub(now_unix()))
                        .unwrap_or_default()
                );
                return (Outcome::Pending, status);
            }
            status.clear_inconclusive(&desired);
            if !passed {
                status.state = "canary_failed".to_string();
                status.detail = detail.clone();
                if functional {
                    status.record_failure(&desired, "canary_failed", &detail);
                }
                return (Outcome::Unhealthy, status);
            }
            canary_passed_side_by_side = true;
            if mode == RotationMode::Canary {
                status.state = "canary_passed".to_string();
                status.detail = format!("canary passed ({detail}); mode does not allow the swap");
                return (Outcome::Done, status);
            }
        } else if mode == RotationMode::Canary || entry.unique_tier {
            status.state = "canary_deferred_memory".to_string();
            status.detail = format!(
                "a side-by-side canary needs {needed:.1} GiB beyond production's {incumbent_file:.1} GiB of mapped weights, {:.1} GiB spare{}",
                spare.unwrap_or(0.0),
                if entry.unique_tier {
                    "; a unique-tier endpoint never swaps without one"
                } else {
                    ""
                }
            );
            return (Outcome::Pending, status);
        }
        // Rotate: lock, gate, swap, verify, roll back on failure.
        let lock_file = match OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&self.exec().lock_path)
        {
            Ok(file) => file,
            Err(error) => {
                status.state = "refused_lock".to_string();
                status.detail = format!("cannot open {}: {error}", self.exec().lock_path);
                return (Outcome::Refused, status);
            }
        };
        if lock_file.try_lock_exclusive().is_err() {
            status.state = "busy".to_string();
            status.detail = format!("{} is held by another service hook", self.exec().lock_path);
            return (Outcome::Busy, status);
        }
        let decision = match self.gate().await {
            Ok(decision) => decision,
            Err(error) => {
                status.state = "refused_gate".to_string();
                status.detail = error;
                return (Outcome::Refused, status);
            }
        };
        if !decision.idle {
            status.state = "busy".to_string();
            status.detail = format!("Gail reports {} request(s) in flight", decision.in_flight);
            return (Outcome::Busy, status);
        }
        if !decision.failover {
            let unique_ok =
                entry.unique_tier && entry.allow_unique_tier_swap && canary_passed_side_by_side;
            if !unique_ok {
                status.state = "no_failover".to_string();
                status.detail = format!(
                    "no healthy peer covers tier `{}`: {}",
                    entry.tier, decision.reason
                );
                return (Outcome::NoFailover, status);
            }
        }
        if let Some(blocked) = self.lease_or_wait(&mut status, "swap").await {
            return blocked;
        }
        // The plan's facts may be hours old: re-measure right before the
        // restart, and defer rather than swap into a host that no longer
        // has the room.
        if let Err(reason) = self.fits_now(&desired).await {
            status.state = "swap_deferred_memory".to_string();
            status.detail = reason;
            return (Outcome::Pending, status);
        }
        let previous = match self.service.read_dropin() {
            Ok(previous) => previous,
            Err(error) => {
                status.state = "refused_dropin".to_string();
                status.detail = format!("cannot read drop-in: {error}");
                return (Outcome::Refused, status);
            }
        };
        // The last check before production is touched: never restart
        // without the lease (the renewals may have failed or been refused).
        if let Some(reason) = self.lease_lost() {
            status.state = "lease_lost".to_string();
            status.detail = format!("{reason}: the swap is not started (retried later)");
            return (Outcome::Pending, status);
        }
        let dropin = render_dropin(self.exec(), &plan.plan_id, &desired);
        // A swap without a full (GPU-placed) side-by-side eval runs the eval
        // in place.
        let full_eval = !canary_passed_side_by_side
            || status.canary.as_ref().is_some_and(|canary| canary.cpu_only);
        let swap = async {
            self.service
                .write_dropin(Some(&dropin))
                .map_err(|error| (format!("write drop-in: {error}"), None))?;
            self.service
                .reload_and_restart()
                .map_err(|error| (format!("restart: {error}"), None))?;
            // A unit that dies while loading is seen at once, not after
            // the start timeout.
            self.wait_healthy(
                &self.service_base,
                Duration::from_secs(self.exec().canary_start_timeout_seconds),
                Watch::Unit,
            )
            .await
            .map_err(|error| (error.detail().to_string(), Some("load".to_string())))?;
            let served = self
                .served_models(&self.service_base)
                .await
                .unwrap_or_default();
            if !served
                .iter()
                .any(|model| model.eq_ignore_ascii_case(&desired.alias))
            {
                return Err((
                    format!("unit serves {served:?}, not {}", desired.alias),
                    Some("load".to_string()),
                ));
            }
            let report = self
                .check_endpoint(
                    &self.service_base,
                    &desired.alias,
                    self.service.main_pid(),
                    incumbent.as_ref(),
                    full_eval,
                )
                .await;
            if let Some(failure) = report.failure.clone() {
                return Err((format!("post-swap check: {}", report.detail), Some(failure)));
            }
            // Partly unanswered: the answers passed, so the swap stands
            // (speed or a busy endpoint never rolls back). Almost nothing
            // answered: the unit is not serving (the advisor pool calls it
            // directly), so roll back, record no failure and retry later.
            if report.inconclusive
                && answered_fraction(&report) < self.exec().in_place_min_answered_fraction
            {
                return Err((
                    format!("post-swap check went unanswered: {}", report.detail),
                    Some(UNANSWERED.to_string()),
                ));
            }
            Ok::<_, (String, Option<String>)>((served, report))
        };
        match swap.await {
            Ok((served, report)) => {
                status.usable = Some(report.usable);
                let side_by_side_report = status.canary.take();
                status.canary = Some(match side_by_side_report {
                    // Keep the side-by-side figures; note the live speed.
                    Some(mut canary) if !canary.cpu_only => {
                        canary.usable = report.usable;
                        canary
                    }
                    // Production's mmap setting is not known here: treat
                    // the figures as this host's only.
                    _ => CanaryReport {
                        side_by_side: false,
                        mmap: true,
                        detail: format!("in-place check passed: {}", report.detail),
                        ..report
                    },
                });
                status.served_models = served;
                status.state = "rotated".to_string();
                status.detail = format!(
                    "now serving {} ({}){}{}",
                    desired.alias,
                    desired.quant,
                    if status.usable == Some(false) {
                        "; slower than the routing floor, so Gail routes around it (not a rollback)"
                    } else {
                        ""
                    },
                    if report.inconclusive {
                        "; some in-place tasks went unanswered (timeouts) and every answer passed, so the swap stands"
                    } else {
                        ""
                    }
                );
                status.clear_inconclusive(&desired);
                (Outcome::Done, status)
            }
            Err((error, failure)) => {
                // A rollback to the incumbent is always allowed, lease or
                // not; nothing else runs after it.
                let lease_note = self
                    .lease_lost()
                    .map(|reason| format!("; {reason} (the rollback to the incumbent still ran)"))
                    .unwrap_or_default();
                let rollback = self
                    .service
                    .write_dropin(previous.as_deref())
                    .and_then(|_| self.service.reload_and_restart());
                let healthy_again = rollback.is_ok()
                    && self
                        .wait_healthy(
                            &self.service_base,
                            Duration::from_secs(self.exec().canary_start_timeout_seconds),
                            Watch::Unit,
                        )
                        .await
                        .is_ok();
                status.state = "rolled_back".to_string();
                status.detail = format!(
                    "{error}; rollback {}{lease_note}",
                    if healthy_again {
                        "healthy"
                    } else {
                        "NOT healthy - needs attention"
                    }
                );
                if failure.as_deref() == Some(UNANSWERED) {
                    // No verdict: no failure record, a backoff instead.
                    let exec = self.exec();
                    let detail = status.detail.clone();
                    status.record_inconclusive(
                        &desired,
                        "in_place",
                        &detail,
                        exec.inconclusive_retry_base_seconds,
                        exec.inconclusive_retry_max_seconds,
                    );
                    status.state = "rolled_back_unanswered".to_string();
                    return (
                        if healthy_again {
                            Outcome::Pending
                        } else {
                            Outcome::Unhealthy
                        },
                        status,
                    );
                }
                if failure.is_some() {
                    let detail = status.detail.clone();
                    status.record_failure(&desired, "rolled_back", &detail);
                    status.clear_inconclusive(&desired);
                }
                (Outcome::Unhealthy, status)
            }
        }
    }
}

/// Marks an in-place check that went (almost) unanswered.
const UNANSWERED: &str = "unanswered";

/// Share of the check's tasks that were answered (the smoke check is one).
fn answered_fraction(report: &CanaryReport) -> f64 {
    match report.eval.as_ref() {
        Some(eval) if eval.total > 0 => {
            f64::from(eval.total.saturating_sub(eval.errors)) / f64::from(eval.total)
        }
        Some(_) => 0.0,
        None if report.inconclusive => 0.0,
        None => 1.0,
    }
}

/// A shard's model name: `X-00001-of-00003.gguf` and its siblings share
/// `X`.
fn shard_stem(name: &str) -> String {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let bytes = stem.as_bytes();
    // `-NNNNN-of-NNNNN`
    if bytes.len() > 15 {
        let tail = &bytes[bytes.len() - 15..];
        let digits = |part: &[u8]| part.iter().all(u8::is_ascii_digit);
        if tail[0] == b'-' && &tail[6..10] == b"-of-" && digits(&tail[1..6]) && digits(&tail[10..])
        {
            // The tail is ASCII, so this is a char boundary.
            return stem[..stem.len() - 15].to_string();
        }
    }
    stem.to_string()
}

fn part_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

fn marker_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".sha256");
    path.with_file_name(name)
}

/// Entry point for `gail --role model-rotator`; returns the exit code.
pub async fn run(config: GailConfig) -> Result<i32> {
    let executor = Executor::from_config(&config)?;
    let (outcome, _) = executor.run_once().await;
    Ok(outcome.exit_code())
}

#[cfg(test)]
mod tests;
