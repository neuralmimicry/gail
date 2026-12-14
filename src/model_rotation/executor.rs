//! Host executor: `gail --role model-rotator` (a oneshot for a systemd
//! timer).
//!
//! Reads this host's plan entry and moves the local `llama-cpp` unit toward
//! it, as far as the effective mode allows:
//!
//! * `plan_only` – report only.
//! * `canary` – download + verify, check the llama.cpp build knows the
//!   architecture, run a side-by-side canary `llama-server` and smoke-test it.
//! * `rotate` – as canary, then, holding the shared service-hook lock and
//!   with Gail's quiet/failover gate open, write a systemd drop-in for the
//!   unit, `try-restart` it, health-check and smoke-test it, and roll back on
//!   any failure.
//!
//! Exit codes follow the quiet-restart hooks: 0 done/nothing to do, 10 busy,
//! 11 no failover, 12 refused, 13 unhealthy (rolled back / canary failed),
//! 14 pending (retry later).

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

use fs2::FileExt;
use futures::StreamExt;
use reqwest::{Client, StatusCode, header::RANGE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    ModelRotationConfig, RotationExecutorConfig, RotationMode, STATUS_SCHEMA, bytes_to_gib, gguf,
    now_rfc3339,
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
pub struct CanaryReport {
    /// Ran next to the production unit (false: in place, during a swap).
    pub side_by_side: bool,
    pub passed: bool,
    pub resident_gib: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub json_ok: bool,
    pub detail: String,
}

/// Written to `<status_dir>/<host>.json` after every run.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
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
    pub desired_quant: Option<String>,
    pub served_models: Vec<String>,
    pub architecture: Option<String>,
    pub canary: Option<CanaryReport>,
    pub updated_at: String,
    pub executor_version: String,
}

/// Starts a canary `llama-server`. Tests substitute a fake.
pub trait CanaryLauncher: Send + Sync {
    fn launch(&self, binary: &Path, args: &[String], port: u16) -> io::Result<CanaryProcess>;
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
    fn launch(&self, binary: &Path, args: &[String], port: u16) -> io::Result<CanaryProcess> {
        let child = Command::new(binary)
            .args(args)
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

fn rss_gib(pid: u32) -> Option<f64> {
    let text = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    text.lines()
        .find(|line| line.starts_with("VmRSS:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<f64>().ok())
        .map(|kb| (kb / 1024.0 / 1024.0 * 10.0).round() / 10.0)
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
    pub health_poll: Duration,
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
            health_poll: Duration::from_secs(2),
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
        mut process: Option<&mut CanaryProcess>,
    ) -> std::result::Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(process) = process.as_deref_mut()
                && process.exited()
            {
                return Err("llama-server exited during load".to_string());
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
                return Err(format!("not healthy within {}s", timeout.as_secs()));
            }
            tokio::time::sleep(self.health_poll).await;
        }
    }

    /// One chat completion that must return the requested JSON object.
    async fn smoke(&self, base: &str, alias: &str) -> (bool, Option<f64>, String) {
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
        let response = match self
            .client
            .post(format!("{base}/v1/chat/completions"))
            .timeout(Duration::from_secs(600))
            .json(&body)
            .send()
            .await
        {
            Ok(response) => response,
            Err(error) => return (false, None, format!("smoke request failed: {error}")),
        };
        if !response.status().is_success() {
            return (false, None, format!("smoke returned {}", response.status()));
        }
        let payload: Value = match response.json().await {
            Ok(payload) => payload,
            Err(error) => return (false, None, format!("smoke body: {error}")),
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
        (json_ok, tokens_per_second, detail)
    }

    /// Verify-or-fetch every file of `desired`. Returns the model path.
    pub async fn ensure_files(
        &self,
        desired: &DesiredModel,
    ) -> std::result::Result<PathBuf, (Outcome, String)> {
        let dir = model_dir(&self.exec().models_dir, desired);
        fs::create_dir_all(&dir)
            .map_err(|error| (Outcome::Refused, format!("models dir: {error}")))?;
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

    async fn canary(
        &self,
        model: &Path,
        desired: &DesiredModel,
        side_by_side: bool,
    ) -> (CanaryReport, Option<CanaryProcess>) {
        let exec = self.exec();
        let mut args = llama_args(
            model,
            &desired.alias,
            &[
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                exec.canary_port.to_string(),
                "-c".to_string(),
                exec.canary_ctx_size.to_string(),
                "--parallel".to_string(),
                "1".to_string(),
                // Load every weight, so RSS is the true resident footprint.
                "--no-mmap".to_string(),
            ],
            &desired.extra_args,
        );
        if let Some(threads) = exec.canary_threads {
            args.extend(["--threads".to_string(), threads.to_string()]);
        }
        let mut process =
            match self
                .launcher
                .launch(Path::new(&exec.llama_server_bin), &args, exec.canary_port)
            {
                Ok(process) => process,
                Err(error) => {
                    return (
                        CanaryReport {
                            side_by_side,
                            detail: format!("canary launch failed: {error}"),
                            ..CanaryReport::default()
                        },
                        None,
                    );
                }
            };
        let base = process.base_url.clone();
        if let Err(error) = self
            .wait_healthy(
                &base,
                Duration::from_secs(exec.canary_start_timeout_seconds),
                Some(&mut process),
            )
            .await
        {
            return (
                CanaryReport {
                    side_by_side,
                    detail: format!("canary {error}"),
                    ..CanaryReport::default()
                },
                None,
            );
        }
        let (json_ok, tokens_per_second, mut detail) = self.smoke(&base, &desired.alias).await;
        let resident_gib = process.pid.and_then(rss_gib);
        let fast_enough = tokens_per_second.is_some_and(|tps| tps >= exec.min_tokens_per_second);
        if json_ok && !fast_enough {
            detail = format!(
                "{:.1} tok/s is below the {:.1} tok/s floor",
                tokens_per_second.unwrap_or(0.0),
                exec.min_tokens_per_second
            );
        }
        (
            CanaryReport {
                side_by_side,
                passed: json_ok && fast_enough,
                resident_gib,
                tokens_per_second,
                json_ok,
                detail,
            },
            Some(process),
        )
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
            desired_quant: desired.map(|desired| desired.quant.clone()),
            executor_version: env!("CARGO_PKG_VERSION").to_string(),
            ..HostStatus::default()
        }
    }

    pub fn write_status(&self, status: &mut HostStatus) {
        status.updated_at = now_rfc3339();
        match serde_json::to_vec_pretty(status) {
            Ok(bytes) => {
                if let Err(error) = write_atomic(&self.status_path(), &bytes) {
                    tracing::warn!(%error, path = %self.status_path().display(), "model rotation: status write failed");
                }
            }
            Err(error) => tracing::warn!(%error, "model rotation: status encode failed"),
        }
    }

    /// One pass. Always writes a status file.
    pub async fn run_once(&self) -> (Outcome, HostStatus) {
        let (outcome, mut status) = self.run_inner().await;
        tracing::info!(
            host = %status.host,
            state = %status.state,
            exit = outcome.exit_code(),
            detail = %status.detail,
            "model rotation executor finished"
        );
        self.write_status(&mut status);
        (outcome, status)
    }

    async fn run_inner(&self) -> (Outcome, HostStatus) {
        let plan = match self.load_plan().await {
            Ok(plan) => plan,
            Err(error) => {
                let mut status = self.base_status(None, None, None);
                status.state = "plan_unavailable".to_string();
                status.detail = error.to_string();
                return (Outcome::Pending, status);
            }
        };
        let Some(entry) = plan.host(&self.exec().host_id).cloned() else {
            let mut status = self.base_status(Some(&plan), None, None);
            status.state = "no_plan_entry".to_string();
            status.detail = "the plan has no entry for this host".to_string();
            return (Outcome::Done, status);
        };
        let mode = plan.mode.min(self.exec().mode);
        let mut status = self.base_status(Some(&plan), Some(&entry), Some(mode));
        status.served_models = self
            .served_models(&self.service_base)
            .await
            .unwrap_or_default();
        let desired = match (&entry.action, &entry.desired) {
            (PlanAction::Rotate, Some(desired)) => desired.clone(),
            _ => {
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
                match gguf::llama_build_knows_architecture(
                    Path::new(&self.exec().llama_server_bin),
                    &architecture,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        status.state = "refused_llama_cpp".to_string();
                        status.detail = format!(
                            "{} does not know architecture `{architecture}`{}; upgrade llama.cpp",
                            self.exec().llama_server_bin,
                            desired
                                .llama_cpp_pull
                                .map(|pull| format!(" (needs llama.cpp PR {pull})"))
                                .unwrap_or_default()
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
        let needed = desired.estimate.ram_gib + self.config.memory_headroom_gib;
        let side_by_side = (self.mem_available)().is_some_and(|available| available >= needed);
        let mut canary_passed_side_by_side = false;
        if side_by_side {
            let (report, process) = self.canary(&model, &desired, true).await;
            drop(process);
            let passed = report.passed;
            status.canary = Some(report);
            if !passed {
                status.state = "canary_failed".to_string();
                status.detail = status
                    .canary
                    .as_ref()
                    .map(|report| report.detail.clone())
                    .unwrap_or_default();
                return (Outcome::Unhealthy, status);
            }
            canary_passed_side_by_side = true;
            if mode == RotationMode::Canary {
                status.state = "canary_passed".to_string();
                status.detail = "canary passed; mode does not allow the swap".to_string();
                return (Outcome::Done, status);
            }
        } else if mode == RotationMode::Canary || entry.unique_tier {
            status.state = "canary_deferred_memory".to_string();
            status.detail = format!(
                "a side-by-side canary needs {needed:.1} GiB available{}",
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
        let previous = match self.service.read_dropin() {
            Ok(previous) => previous,
            Err(error) => {
                status.state = "refused_dropin".to_string();
                status.detail = format!("cannot read drop-in: {error}");
                return (Outcome::Refused, status);
            }
        };
        let dropin = render_dropin(self.exec(), &plan.plan_id, &desired);
        let swap = async {
            self.service
                .write_dropin(Some(&dropin))
                .map_err(|error| format!("write drop-in: {error}"))?;
            self.service
                .reload_and_restart()
                .map_err(|error| format!("restart: {error}"))?;
            self.wait_healthy(
                &self.service_base,
                Duration::from_secs(self.exec().canary_start_timeout_seconds),
                None,
            )
            .await?;
            let served = self
                .served_models(&self.service_base)
                .await
                .unwrap_or_default();
            if !served
                .iter()
                .any(|model| model.eq_ignore_ascii_case(&desired.alias))
            {
                return Err(format!("unit serves {served:?}, not {}", desired.alias));
            }
            let (json_ok, tokens_per_second, detail) =
                self.smoke(&self.service_base, &desired.alias).await;
            let fast_enough =
                tokens_per_second.is_some_and(|tps| tps >= self.exec().min_tokens_per_second);
            if !(json_ok && fast_enough) {
                return Err(format!(
                    "post-swap smoke: {detail} ({tokens_per_second:?} tok/s)"
                ));
            }
            Ok::<_, String>((served, tokens_per_second))
        };
        match swap.await {
            Ok((served, tokens_per_second)) => {
                let resident = self.service.main_pid().and_then(rss_gib);
                if !canary_passed_side_by_side {
                    status.canary = Some(CanaryReport {
                        side_by_side: false,
                        passed: true,
                        resident_gib: resident,
                        tokens_per_second,
                        json_ok: true,
                        detail: "in-place canary passed".to_string(),
                    });
                }
                status.served_models = served;
                status.state = "rotated".to_string();
                status.detail = format!("now serving {} ({})", desired.alias, desired.quant);
                (Outcome::Done, status)
            }
            Err(error) => {
                let rollback = self
                    .service
                    .write_dropin(previous.as_deref())
                    .and_then(|_| self.service.reload_and_restart());
                let healthy_again = rollback.is_ok()
                    && self
                        .wait_healthy(
                            &self.service_base,
                            Duration::from_secs(self.exec().canary_start_timeout_seconds),
                            None,
                        )
                        .await
                        .is_ok();
                status.state = "rolled_back".to_string();
                status.detail = format!(
                    "{error}; rollback {}",
                    if healthy_again {
                        "healthy"
                    } else {
                        "NOT healthy - needs attention"
                    }
                );
                (Outcome::Unhealthy, status)
            }
        }
    }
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
