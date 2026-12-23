use std::sync::{Arc, Mutex};

use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_string_contains, header, method, path, query_param},
};

use super::*;
use crate::model_rotation::{
    eval::{EVAL_SET_ID, TASKS, reference_answer},
    facts::{GpuFacts, LlamaCppFacts, StorageFacts},
    gguf::synthetic_gguf,
    planner::{Budget, EstimateBasis, ResidentEstimate},
};

/// Records drop-in writes and restarts instead of touching systemd.
#[derive(Clone, Default)]
struct FakeService {
    dropin: Arc<Mutex<Option<String>>>,
    writes: Arc<Mutex<Vec<Option<String>>>>,
    restarts: Arc<Mutex<usize>>,
    /// The unit fails to start while a drop-in is installed.
    crash_with_dropin: Arc<Mutex<bool>>,
}

impl ServiceControl for FakeService {
    fn read_dropin(&self) -> io::Result<Option<String>> {
        Ok(self.dropin.lock().unwrap().clone())
    }
    fn write_dropin(&self, content: Option<&str>) -> io::Result<()> {
        *self.dropin.lock().unwrap() = content.map(str::to_string);
        self.writes
            .lock()
            .unwrap()
            .push(content.map(str::to_string));
        Ok(())
    }
    fn reload_and_restart(&self) -> io::Result<()> {
        *self.restarts.lock().unwrap() += 1;
        Ok(())
    }
    fn main_pid(&self) -> Option<u32> {
        None
    }
    fn unit_state(&self) -> UnitState {
        if *self.crash_with_dropin.lock().unwrap() && self.dropin.lock().unwrap().is_some() {
            UnitState::Failed
        } else {
            UnitState::Up
        }
    }
}

/// The environment of each canary launch.
type LaunchEnvs = Arc<Mutex<Vec<Vec<(String, String)>>>>;

/// A "llama-server" that is really a mock HTTP server.
struct FakeLauncher {
    base_url: String,
    launches: Arc<Mutex<Vec<Vec<String>>>>,
    envs: LaunchEnvs,
}

impl CanaryLauncher for FakeLauncher {
    fn launch(
        &self,
        _binary: &Path,
        args: &[String],
        env: &[(String, String)],
        _port: u16,
    ) -> io::Result<CanaryProcess> {
        self.launches.lock().unwrap().push(args.to_vec());
        self.envs.lock().unwrap().push(env.to_vec());
        Ok(CanaryProcess::external(self.base_url.clone(), None))
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    hub: MockServer,
    canary: MockServer,
    production: MockServer,
    gail: MockServer,
    service: FakeService,
    launches: Arc<Mutex<Vec<Vec<String>>>>,
    envs: LaunchEnvs,
    model_bytes: Vec<u8>,
}

fn smoke_ok() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "choices": [{"message": {"content": "{\"ok\": true, \"n\": 7}"}}],
        "timings": {"predicted_per_second": 18.5},
    }))
}

/// Answer Gail's eval set on `server`: correctly, except the tasks listed in
/// `wrong`, at `tokens_per_second`.
async fn answer_eval(server: &MockServer, tokens_per_second: f64, wrong: &[&str]) {
    for task in TASKS {
        let content = if wrong.contains(&task.id) {
            "no idea"
        } else {
            reference_answer(task.id)
        };
        let marker: String = task
            .prompt
            .lines()
            .next()
            .unwrap()
            .chars()
            .take(24)
            .collect();
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_string_contains(marker))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"content": content}}],
                "timings": {"predicted_per_second": tokens_per_second, "prompt_per_second": 40.0},
            })))
            .mount(server)
            .await;
    }
}

fn host_facts() -> HostFacts {
    HostFacts {
        measured_at: "2026-12-23T00:00:00Z".to_string(),
        measured_at_unix: now_unix(),
        mem_total_gib: Some(125.7),
        mem_available_gib: Some(100.0),
        disk_free_gib: Some(300.0),
        storage: StorageFacts {
            class: StorageClass::Nvme,
            ..StorageFacts::default()
        },
        llama_cpp: LlamaCppFacts {
            build: Some(13141),
            ..LlamaCppFacts::default()
        },
        ..HostFacts::default()
    }
}

fn fresh_eval(alias: &str, score: f64) -> EvalSummary {
    EvalSummary {
        eval_set: EVAL_SET_ID.to_string(),
        alias: alias.to_string(),
        score,
        passed: 8,
        total: 8,
        measured_at_unix: now_unix(),
        ..EvalSummary::default()
    }
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let model_bytes = synthetic_gguf("qwen4_moe");
        let hub = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(
                "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/rev1/Qwen4-35B-A3B-Q4_K_M.gguf",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(model_bytes.clone()))
            .mount(&hub)
            .await;
        let canary = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&canary)
            .await;
        let production = MockServer::start().await;
        let gail = MockServer::start().await;
        fs::write(root.join("llama-server"), b"\x7fELF..qwen35\0qwen4_moe\0..").unwrap();
        let fixture = Self {
            _dir: dir,
            root,
            hub,
            canary,
            production,
            gail,
            service: FakeService::default(),
            launches: Arc::default(),
            envs: Arc::default(),
            model_bytes,
        };
        // Gail grants the rotation lease unless a test says otherwise.
        fixture.lease(true).await;
        Mock::given(method("DELETE"))
            .and(path("/v1/model-rotation/lease"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"released": true})))
            .mount(&fixture.gail)
            .await;
        fixture
    }

    async fn lease(&self, granted: bool) {
        Mock::given(method("POST"))
            .and(path("/v1/model-rotation/lease"))
            .and(header("authorization", "Bearer test-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "host": "qc00",
                "granted": granted,
                "holders": if granted { Vec::<&str>::new() } else { vec!["qc02"] },
                "expires_at_unix": now_unix() + 3600,
                "reason": if granted { "granted" } else { "conflicts with qc02 (same tier `cpu`)" },
            })))
            .mount(&self.gail)
            .await;
    }

    /// The purposes of the lease POSTs so far (`canary`, `swap`,
    /// `incumbent_eval`).
    async fn lease_purposes(&self) -> Vec<String> {
        self.gail
            .received_requests()
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|request| {
                request.url.path() == "/v1/model-rotation/lease"
                    && request.method.as_str() == "POST"
            })
            .filter_map(|request| {
                serde_json::from_slice::<Value>(&request.body)
                    .ok()
                    .and_then(|body| body["purpose"].as_str().map(str::to_string))
            })
            .collect()
    }

    async fn lease_requests(&self) -> Vec<String> {
        self.gail
            .received_requests()
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|request| request.url.path() == "/v1/model-rotation/lease")
            .map(|request| request.method.to_string())
            .collect()
    }

    fn desired(&self) -> DesiredModel {
        DesiredModel {
            model_id: "Qwen/Qwen4-35B-A3B".to_string(),
            alias: "qwen4:35b-a3b".to_string(),
            generation: Some(crate::model_rotation::Generation::new(4, 0)),
            repo: "ggml-org/Qwen4-35B-A3B-GGUF".to_string(),
            revision: Some("rev1".to_string()),
            quant: "Q4_K_M".to_string(),
            files: vec![crate::model_rotation::catalog::GgufFile {
                name: "Qwen4-35B-A3B-Q4_K_M.gguf".to_string(),
                size: self.model_bytes.len() as u64,
                sha256: Some(hex::encode(Sha256::digest(&self.model_bytes))),
            }],
            total_bytes: self.model_bytes.len() as u64,
            architecture: Some("qwen4_moe".to_string()),
            llama_cpp_pull: Some(33626),
            estimate: ResidentEstimate {
                basis: EstimateBasis::Conservative,
                weights_gib: 20.0,
                kv_cache_gib: 2.0,
                ram_gib: 22.0,
                vram_gib: 0.0,
                paged_from_disk_gib: 0.0,
            },
            extra_args: Vec::new(),
            gguf_architecture: None,
            min_llama_cpp_build: None,
            params_b: Some(35.0),
            active_params_b: Some(3.0),
            placement: None,
            speed: None,
            intelligence: None,
        }
    }

    fn write_plan(&self, mode: RotationMode, unique_tier: bool) {
        self.write_plan_with(mode, unique_tier, self.desired());
    }

    fn write_plan_with(&self, mode: RotationMode, unique_tier: bool, desired: DesiredModel) {
        let plan = RotationPlan {
            schema: crate::model_rotation::PLAN_SCHEMA.to_string(),
            plan_id: "plan1".to_string(),
            generated_at: "2026-12-10T00:00:00Z".to_string(),
            mode,
            catalog_fetched_at: None,
            latest: Default::default(),
            hosts: vec![HostPlan {
                host: "qc00".to_string(),
                profile: None,
                family: "qwen".to_string(),
                tier: "cpu".to_string(),
                unique_tier,
                allow_unique_tier_swap: false,
                action: PlanAction::Rotate,
                reason: "fits".to_string(),
                current_model: Some("qwen3.5:9b".to_string()),
                current_generation: None,
                desired: Some(desired),
                budget: Budget {
                    ram_gib: 33.0,
                    vram_gib: 0.0,
                    disk_free_gib: 80.0,
                    basis: Default::default(),
                },
                considered: Vec::new(),
                capacity: None,
                action_items: Vec::new(),
                blocked_by: None,
                routing: None,
                comparison: Vec::new(),
            }],
            notes: Vec::new(),
            vendors: Vec::new(),
            vendors_fetched_at: None,
            vendors_stale: false,
            builds: Vec::new(),
        };
        fs::write(
            self.root.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
    }

    fn executor(&self, mode: RotationMode, mem_available_gib: f64) -> Executor {
        self.executor_with(mode, mem_available_gib, host_facts())
    }

    fn executor_with(
        &self,
        mode: RotationMode,
        mem_available_gib: f64,
        facts: HostFacts,
    ) -> Executor {
        let config = ModelRotationConfig {
            plan_path: self.root.join("plan.json").display().to_string(),
            status_dir: self.root.join("status").display().to_string(),
            disk_margin_gib: 0.0,
            executor: RotationExecutorConfig {
                host_id: "qc00".to_string(),
                mode,
                gail_base_url: Some(self.gail.uri()),
                models_dir: self.root.join("models").display().to_string(),
                llama_server_bin: self.root.join("llama-server").display().to_string(),
                serve_args: vec!["--port".to_string(), "18080".to_string()],
                lock_path: self.root.join("hook.lock").display().to_string(),
                run_lock_path: self.root.join("run.lock").display().to_string(),
                canary_start_timeout_seconds: 30,
                hf_base: Some(self.hub.uri()),
                ..RotationExecutorConfig::default()
            },
            ..ModelRotationConfig::default()
        };
        Executor {
            config,
            client: Client::new(),
            launcher: Box::new(FakeLauncher {
                base_url: self.canary.uri(),
                launches: self.launches.clone(),
                envs: self.envs.clone(),
            }),
            service: Box::new(self.service.clone()),
            token: Some("test-token".to_string()),
            service_base: self.production.uri(),
            mem_available: Box::new(move || Some(mem_available_gib)),
            collect_facts: Arc::new(move |_| facts.clone()),
            health_poll: Duration::from_millis(20),
            lease_held: Default::default(),
            lease_renewal: Default::default(),
            lease_state: Default::default(),
        }
    }

    async fn production_serves(&self, models: &[&str]) {
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": models.iter().map(|id| json!({"id": id})).collect::<Vec<_>>(),
            })))
            .mount(&self.production)
            .await;
    }

    async fn gate(&self, idle: bool, failover: bool) {
        Mock::given(method("GET"))
            .and(path("/v1/model-rotation/gate"))
            .and(query_param("host", "qc00"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "host": "qc00",
                "allow": idle && failover,
                "idle": idle,
                "in_flight": if idle { 0 } else { 1 },
                "failover": failover,
                "healthy_peers": if failover { vec!["qc02"] } else { Vec::<&str>::new() },
                "unique_tier": false,
                "reason": "test",
            })))
            .mount(&self.gail)
            .await;
    }

    fn status(&self) -> HostStatus {
        serde_json::from_slice(&fs::read(self.root.join("status/qc00.json")).unwrap()).unwrap()
    }

    /// A previous run's status (carried baselines and failures).
    fn previous(&self, status: HostStatus) {
        fs::create_dir_all(self.root.join("status")).unwrap();
        fs::write(
            self.root.join("status/qc00.json"),
            serde_json::to_vec(&status).unwrap(),
        )
        .unwrap();
    }

    async fn chat_requests(&self, server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path() == "/v1/chat/completions")
            .count()
    }
}

#[tokio::test]
async fn plan_only_reports_without_downloading_or_launching() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let executor = fixture.executor(RotationMode::PlanOnly, 100.0);
    let (outcome, status) = executor.run_once().await;
    assert_eq!(outcome, Outcome::Done);
    assert_eq!(status.state, "planned");
    assert_eq!(
        status.mode,
        Some(RotationMode::PlanOnly),
        "executor caps the plan's mode"
    );
    assert!(!fixture.root.join("models").exists());
    assert!(fixture.launches.lock().unwrap().is_empty());
    assert_eq!(fixture.status().state, "planned", "status file written");
    // Facts are measured on every run; plan_only never loads production.
    let facts = status.facts.as_ref().unwrap();
    assert_eq!(facts.mem_total_gib, Some(125.7));
    assert_eq!(
        facts.current.as_ref().unwrap().models,
        vec!["qwen3.5:9b".to_string()]
    );
    assert_eq!(fixture.chat_requests(&fixture.production).await, 0);
}

#[tokio::test]
async fn canary_mode_downloads_verifies_and_canaries_without_touching_the_unit() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, true).await;
    answer_eval(&fixture.production, 9.0, &["code_trace"]).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let executor = fixture.executor(RotationMode::Rotate, 100.0);
    let (outcome, status) = executor.run_once().await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "canary_passed");
    assert_eq!(status.architecture.as_deref(), Some("qwen4_moe"));
    // The incumbent's baseline was measured on the production unit.
    let incumbent = status.incumbent_eval.as_ref().unwrap();
    assert_eq!(incumbent.alias, "qwen3.5:9b");
    assert_eq!(incumbent.score, 0.875);
    assert_eq!(status.usable, Some(true));
    let canary = status.canary.unwrap();
    assert!(canary.passed && canary.side_by_side && canary.json_ok && canary.usable);
    assert_eq!(canary.tokens_per_second, Some(18.5));
    assert_eq!(canary.prompt_tokens_per_second, Some(40.0));
    assert_eq!(canary.eval.as_ref().unwrap().score, 1.0);
    assert!(
        canary.mmap,
        "NVMe: the canary runs with mmap, as production"
    );
    let launches = fixture.launches.lock().unwrap();
    assert!(!launches[0].contains(&"--no-mmap".to_string()));
    assert!(launches[0].contains(&"qwen4:35b-a3b".to_string()));
    assert!(
        fixture.service.writes.lock().unwrap().is_empty(),
        "unit untouched"
    );
    // The verified file and its marker are in place; a second run re-uses them.
    let model = fixture
        .root
        .join("models/ggml-org__Qwen4-35B-A3B-GGUF/rev1/Qwen4-35B-A3B-Q4_K_M.gguf");
    assert_eq!(fs::read(&model).unwrap(), fixture.model_bytes);
    assert!(marker_path(&model).exists());
}

#[tokio::test]
async fn failed_canary_keeps_the_incumbent() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, true).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"content": "I cannot do that"}}],
            "timings": {"predicted_per_second": 30.0},
        })))
        .mount(&fixture.canary)
        .await;
    let executor = fixture.executor(RotationMode::Rotate, 100.0);
    let (outcome, status) = executor.run_once().await;
    assert_eq!(outcome, Outcome::Unhealthy);
    assert_eq!(status.state, "canary_failed");
    assert_eq!(
        status.canary.as_ref().unwrap().failure.as_deref(),
        Some("json")
    );
    assert!(fixture.service.writes.lock().unwrap().is_empty());
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 0);
    // Remembered, so the planner waits for a new revision.
    let failed = &fixture.status().failed_candidates;
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].kind, "canary_failed");
    assert_eq!(failed[0].revision.as_deref(), Some("rev1"));
    // A second failure replaces, not duplicates, the entry.
    let (_, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(status.failed_candidates.len(), 1);
}

#[tokio::test]
async fn a_slow_canary_passes_and_is_only_marked_unusable() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    answer_eval(&fixture.canary, 0.3, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "canary_passed");
    let canary = status.canary.unwrap();
    assert!(canary.passed);
    assert!(!canary.usable);
    assert!(canary.detail.contains("routing floor"), "{}", canary.detail);
    assert!(status.failed_candidates.is_empty());
}

#[tokio::test]
async fn an_eval_regression_fails_the_canary() {
    let fixture = Fixture::new().await;
    fixture.previous(HostStatus {
        host: "qc00".to_string(),
        incumbent_eval: Some(fresh_eval("qwen3.5:9b", 1.0)),
        ..HostStatus::default()
    });
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    // 0.625: above the 0.5 floor, more than 0.15 below the incumbent.
    answer_eval(&fixture.canary, 20.0, &["unit_price", "trading_advisory"]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Unhealthy);
    assert_eq!(status.state, "canary_failed");
    let canary = status.canary.as_ref().unwrap();
    assert_eq!(canary.failure.as_deref(), Some("eval_regression"));
    assert_eq!(canary.eval.as_ref().unwrap().score, 0.625);
    assert_eq!(
        fixture.chat_requests(&fixture.production).await,
        0,
        "a fresh baseline is reused"
    );
    assert_eq!(status.failed_candidates.len(), 1);
}

#[tokio::test]
async fn hdd_hosts_canary_without_mmap() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    answer_eval(&fixture.canary, 12.0, &[]).await;
    let mut facts = host_facts();
    facts.storage.class = StorageClass::Hdd;
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 100.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert!(!status.canary.unwrap().mmap);
    assert!(fixture.launches.lock().unwrap()[0].contains(&"--no-mmap".to_string()));
}

#[tokio::test]
async fn a_canary_runs_on_the_cpu_when_production_holds_the_vram() {
    let fixture = Fixture::new().await;
    let mut desired = fixture.desired();
    desired.estimate.ram_gib = 16.0;
    desired.estimate.vram_gib = 7.5;
    desired.extra_args = vec![
        "-ngl".into(),
        "999".into(),
        "--n-cpu-moe".into(),
        "36".into(),
    ];
    fixture.write_plan_with(RotationMode::Canary, false, desired);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    answer_eval(&fixture.canary, 3.0, &[]).await;
    let mut facts = host_facts();
    facts.gpus = vec![GpuFacts {
        name: "NVIDIA GeForce RTX 3060".to_string(),
        vram_total_gib: 12.0,
        vram_free_gib: 5.0,
        ..GpuFacts::default()
    }];
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 100.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    let canary = status.canary.unwrap();
    assert!(canary.cpu_only && canary.passed && canary.usable);
    let launch = fixture.launches.lock().unwrap()[0].clone();
    assert!(
        launch.windows(2).any(|pair| pair == ["-ngl", "0"]),
        "{launch:?}"
    );
    assert!(!launch.contains(&"--n-cpu-moe".to_string()));
    // Finding 4: no GPU context at all (no VRAM taken from production or a
    // co-tenant): no offload devices, no visible devices.
    assert!(
        launch.windows(2).any(|pair| pair == ["--device", "none"]),
        "{launch:?}"
    );
    let env = fixture.envs.lock().unwrap()[0].clone();
    assert!(
        env.contains(&("CUDA_VISIBLE_DEVICES".to_string(), String::new())),
        "{env:?}"
    );
}

#[tokio::test]
async fn cpu_only_placement_never_passes_an_unknown_flag() {
    let mut fixture_desired = Fixture::new().await.desired();
    fixture_desired.extra_args = vec!["-ngl".into(), "999".into()];
    let (args, env) = cpu_only_placement(true, &fixture_desired, None);
    assert_eq!(args, vec!["-ngl".to_string(), "0".to_string()]);
    assert!(
        env.iter()
            .any(|(key, value)| key == "CUDA_VISIBLE_DEVICES" && value.is_empty())
    );
    let (args, _) = cpu_only_placement(true, &fixture_desired, Some(DEVICE_NONE_MIN_BUILD - 1));
    assert!(!args.contains(&"--device".to_string()));
    let (args, env) = cpu_only_placement(false, &fixture_desired, Some(13141));
    assert_eq!(args, fixture_desired.extra_args);
    assert!(env.is_empty(), "a GPU canary keeps the devices");
}

#[tokio::test]
async fn gate_refuses_without_failover() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, false).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::NoFailover);
    assert_eq!(outcome.exit_code(), 11);
    assert_eq!(status.state, "no_failover");
    assert!(fixture.service.writes.lock().unwrap().is_empty());
}

#[tokio::test]
async fn busy_endpoint_and_held_lock_defer_the_swap() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(false, true).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, _) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Busy);
    // Another service hook holds the shared lock.
    let held = File::create(fixture.root.join("hook.lock")).unwrap();
    held.lock_exclusive().unwrap();
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Busy);
    assert!(status.detail.contains("held"), "{}", status.detail);
    held.unlock().unwrap();
    assert!(fixture.service.writes.lock().unwrap().is_empty());
}

#[tokio::test]
async fn failed_health_after_the_swap_rolls_back() {
    let fixture = Fixture::new().await;
    fixture
        .service
        .dropin
        .lock()
        .unwrap()
        .replace("# previous\n".to_string());
    fixture.write_plan(RotationMode::Rotate, false);
    // The unit keeps serving the old alias after the restart: the swap must
    // be detected as failed and undone.
    fixture.production_serves(&["qwen3.5:9b"]).await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&fixture.production)
        .await;
    fixture.gate(true, true).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Unhealthy);
    assert_eq!(status.state, "rolled_back");
    assert!(
        status.detail.contains("rollback healthy"),
        "{}",
        status.detail
    );
    let writes = fixture.service.writes.lock().unwrap().clone();
    assert_eq!(writes.len(), 2);
    assert!(
        writes[0]
            .as_deref()
            .unwrap()
            .contains("--alias qwen4:35b-a3b")
    );
    assert_eq!(
        writes[1].as_deref(),
        Some("# previous\n"),
        "previous drop-in restored"
    );
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 2);
    assert_eq!(status.failed_candidates[0].kind, "rolled_back");
}

#[tokio::test]
async fn healthy_swap_rotates_the_unit() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    // Before the swap the unit serves the incumbent, afterwards the new alias.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": "qwen3.5:9b"}]})),
        )
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&fixture.production)
        .await;
    fixture.production_serves(&["qwen4:35b-a3b"]).await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&fixture.production)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.production)
        .await;
    fixture.gate(true, true).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "rotated");
    let dropin = fixture.service.dropin.lock().unwrap().clone().unwrap();
    assert!(dropin.contains("ExecStart=\nExecStart="));
    assert!(dropin.contains("--alias qwen4:35b-a3b --port 18080"));
    assert!(dropin.contains("Qwen4-35B-A3B-Q4_K_M.gguf"));
    // The next run sees the new alias and does nothing.
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done);
    assert_eq!(status.state, "active");
}

#[tokio::test]
async fn unique_tier_never_swaps_in_place() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, true);
    fixture.production_serves(&["qwen3.8:27b"]).await;
    fixture.gate(true, false).await;
    // Too little memory for a side-by-side canary.
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Pending);
    assert_eq!(status.state, "canary_deferred_memory");
    assert!(fixture.service.writes.lock().unwrap().is_empty());
}

#[tokio::test]
async fn checksum_mismatch_is_rejected_and_retried_later() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    let mut plan: RotationPlan =
        serde_json::from_slice(&fs::read(fixture.root.join("plan.json")).unwrap()).unwrap();
    plan.hosts[0].desired.as_mut().unwrap().files[0].sha256 = Some("ab".repeat(32));
    fs::write(
        fixture.root.join("plan.json"),
        serde_json::to_vec(&plan).unwrap(),
    )
    .unwrap();
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending);
    assert!(
        status.detail.contains("sha256 mismatch"),
        "{}",
        status.detail
    );
    assert!(fixture.launches.lock().unwrap().is_empty());
}

#[tokio::test]
async fn refuses_a_llama_cpp_build_without_the_architecture() {
    let fixture = Fixture::new().await;
    fs::write(
        fixture.root.join("llama-server"),
        b"\x7fELF..qwen35\0qwen3moe\0",
    )
    .unwrap();
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Refused);
    assert_eq!(status.state, "refused_llama_cpp");
    assert!(status.detail.contains("PR 33626"), "{}", status.detail);
}

#[tokio::test]
async fn a_slow_swap_is_kept_not_rolled_back() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": "qwen3.5:9b"}]})),
        )
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&fixture.production)
        .await;
    fixture.production_serves(&["qwen4:35b-a3b"]).await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&fixture.production)
        .await;
    answer_eval(&fixture.production, 0.2, &[]).await;
    fixture.gate(true, true).await;
    answer_eval(&fixture.canary, 0.2, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "rotated");
    assert_eq!(status.usable, Some(false));
    assert!(
        status.detail.contains("not a rollback"),
        "{}",
        status.detail
    );
    assert_eq!(
        fixture.service.writes.lock().unwrap().len(),
        1,
        "no rollback"
    );
}

#[tokio::test]
async fn an_in_place_eval_failure_rolls_back() {
    let fixture = Fixture::new().await;
    fixture.previous(HostStatus {
        host: "qc00".to_string(),
        incumbent_eval: Some(fresh_eval("qwen3.5:9b", 0.875)),
        ..HostStatus::default()
    });
    fixture.write_plan(RotationMode::Rotate, false);
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": "qwen3.5:9b"}]})),
        )
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&fixture.production)
        .await;
    fixture.production_serves(&["qwen4:35b-a3b"]).await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&fixture.production)
        .await;
    // After the swap the new model answers only the JSON task.
    answer_eval(
        &fixture.production,
        15.0,
        &[
            "arithmetic_duration",
            "unit_price",
            "ordering",
            "code_trace",
            "code_json_array",
            "trading_advisory",
        ],
    )
    .await;
    fixture.gate(true, true).await;
    // Too little memory for a side-by-side canary: the swap checks in place.
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 10.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Unhealthy, "{status:?}");
    assert_eq!(status.state, "rolled_back");
    assert!(status.detail.contains("eval"), "{}", status.detail);
    assert_eq!(fixture.launches.lock().unwrap().len(), 0);
    assert_eq!(status.failed_candidates[0].kind, "rolled_back");
}

#[tokio::test]
async fn refuses_before_downloading_when_the_build_lacks_the_gguf_architecture() {
    let fixture = Fixture::new().await;
    let mut desired = fixture.desired();
    desired.gguf_architecture = Some("qwen4exp".to_string());
    desired.min_llama_cpp_build = Some(13141);
    fixture.write_plan_with(RotationMode::Canary, false, desired);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    // The binary contains the name (as the estate's b11670 does), but the
    // reported build is older than the plan's minimum.
    fs::write(
        fixture.root.join("llama-server"),
        b"\x7fELF..qwen35\0qwen4exp\0..",
    )
    .unwrap();
    let mut facts = host_facts();
    facts.llama_cpp.build = Some(11670);
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 100.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Refused);
    assert_eq!(status.state, "refused_llama_cpp");
    assert!(status.detail.contains("b11670"), "{}", status.detail);
    assert!(status.detail.contains(">= b13141"), "{}", status.detail);
    assert!(status.detail.contains("never builds"), "{}", status.detail);
    // Without a build number, a binary that lacks the architecture.
    fs::write(fixture.root.join("llama-server"), b"\x7fELF..qwen35\0").unwrap();
    let mut facts = host_facts();
    facts.llama_cpp.build = None;
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 100.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Refused);
    assert!(status.detail.contains("`qwen4exp`"), "{}", status.detail);
    assert!(
        fixture
            .hub
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "nothing downloaded"
    );
    assert!(fixture.launches.lock().unwrap().is_empty());
}

#[tokio::test]
async fn the_status_is_reported_to_gail() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::PlanOnly, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    Mock::given(method("POST"))
        .and(path("/v1/model-rotation/status"))
        .and(header("authorization", "Bearer test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"stored": true})))
        .expect(1)
        .mount(&fixture.gail)
        .await;
    let (outcome, _) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done);
    let requests = fixture.gail.received_requests().await.unwrap();
    let body: HostStatus = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body.host, "qc00");
    assert_eq!(body.facts.unwrap().mem_total_gib, Some(125.7));
}

#[test]
fn sanitize_bounds_reported_statuses() {
    let mut status = HostStatus {
        detail: "x".repeat(10_000),
        served_models: vec!["m".to_string(); 100],
        canary: Some(CanaryReport {
            resident_gib: Some(f64::NAN),
            ctx_size: Some(0),
            parallel: Some(1 << 20),
            ..CanaryReport::default()
        }),
        failed_candidates: vec![FailedCandidate::default(); 40],
        cleaned_up: vec!["x".repeat(4000); 100],
        ..HostStatus::default()
    };
    status.sanitize();
    assert_eq!(status.detail.len(), 2000);
    assert_eq!(status.served_models.len(), 16);
    let canary = status.canary.unwrap();
    assert_eq!(canary.resident_gib, None);
    assert_eq!((canary.ctx_size, canary.parallel), (None, None));
    assert_eq!(status.cleaned_up.len(), 32);
    assert_eq!(status.cleaned_up[0].len(), 512);
    assert_eq!(status.failed_candidates.len(), MAX_FAILED_CANDIDATES);
}

#[test]
fn systemd_quoting() {
    assert_eq!(systemd_quote("--alias"), "--alias");
    assert_eq!(systemd_quote("qwen4:35b-a3b"), "qwen4:35b-a3b");
    assert_eq!(systemd_quote("a b"), "\"a b\"");
    assert_eq!(systemd_quote("100%"), "\"100%%\"");
}

impl Fixture {
    async fn deny_lease(&self) {
        Mock::given(method("POST"))
            .and(path("/v1/model-rotation/lease"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "host": "qc00",
                "granted": false,
                "holders": ["qc02"],
                "reason": "conflicts with qc02 (same tier `cpu`)",
            })))
            .with_priority(1)
            .mount(&self.gail)
            .await;
    }

    async fn production_swaps_to(&self, alias: &str) {
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": "qwen3.5:9b"}]})),
            )
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&self.production)
            .await;
        self.production_serves(&[alias]).await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&self.production)
            .await;
    }
}

fn failed_before(desired: &DesiredModel) -> HostStatus {
    let mut previous = HostStatus {
        schema: crate::model_rotation::STATUS_SCHEMA.to_string(),
        host: "qc00".to_string(),
        incumbent_eval: Some(fresh_eval("qwen3.5:9b", 0.875)),
        facts: Some(host_facts()),
        served_models: vec!["qwen3.5:9b".to_string()],
        ..HostStatus::default()
    };
    previous.record_failure(desired, "rolled_back", "post-swap check: json");
    previous
}

/// Finding 2: a run that cannot read the plan (or finds no entry) still
/// carries the failures and the baseline, so the planner never re-picks a
/// candidate that just rolled back.
#[tokio::test]
async fn every_early_return_carries_failures_and_the_baseline() {
    let fixture = Fixture::new().await;
    fixture.previous(failed_before(&fixture.desired()));
    // No plan file at all.
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending);
    assert_eq!(status.state, "plan_unavailable");
    for status in [status, fixture.status()] {
        assert_eq!(status.failed_candidates.len(), 1, "{status:?}");
        assert_eq!(status.failed_candidates[0].kind, "rolled_back");
        assert_eq!(status.incumbent_eval.as_ref().unwrap().score, 0.875);
        assert!(status.facts.is_some(), "last facts kept (with their age)");
    }
    // A plan without this host.
    fixture.write_plan(RotationMode::Rotate, false);
    let raw = fs::read_to_string(fixture.root.join("plan.json")).unwrap();
    fs::write(
        fixture.root.join("plan.json"),
        raw.replace("\"qc00\"", "\"qc99\""),
    )
    .unwrap();
    let (_, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(status.state, "no_plan_entry");
    assert_eq!(status.failed_candidates.len(), 1);
    assert_eq!(fixture.status().failed_candidates.len(), 1);
}

/// Finding 3: requests that go unanswered (here 503 from a busy server)
/// are not wrong answers: the canary is inconclusive, never a failure
/// record, and the run is retried.
#[tokio::test]
async fn unanswered_canary_requests_are_inconclusive_not_failures() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.previous(HostStatus {
        incumbent_eval: Some(fresh_eval("qwen3.5:9b", 1.0)),
        ..HostStatus::default()
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&fixture.canary)
        .await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "canary_inconclusive");
    assert!(
        status.failed_candidates.is_empty(),
        "no ban for a busy server"
    );
    let canary = status.canary.unwrap();
    assert!(canary.inconclusive && !canary.passed);
    assert_eq!(canary.failure, None);
    assert_eq!(canary.ctx_size, Some(4096));
    assert_eq!(canary.parallel, Some(1));
}

/// Finding 3: an answered wrong JSON is still a functional failure.
#[tokio::test]
async fn answered_wrong_json_still_fails_the_canary() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    answer_eval(&fixture.canary, 18.5, &["json_object"]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Unhealthy);
    assert_eq!(status.canary.unwrap().failure.as_deref(), Some("json"));
    assert_eq!(status.failed_candidates.len(), 1);
}

/// Answer the first `answered` eval tasks correctly on `server`; the rest
/// time out (504).
async fn answer_some(server: &MockServer, answered: usize) {
    for task in TASKS.iter().take(answered) {
        let marker: String = task
            .prompt
            .lines()
            .next()
            .unwrap()
            .chars()
            .take(24)
            .collect();
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_string_contains(marker))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"content": reference_answer(task.id)}}],
                "timings": {"predicted_per_second": 18.5, "prompt_per_second": 40.0},
            })))
            .with_priority(1)
            .mount(server)
            .await;
    }
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(504))
        .mount(server)
        .await;
}

/// Round 2, item 1: an in-place check that goes (almost) unanswered is no
/// verdict, but the unit is not serving either (the advisor pool calls the
/// host directly): roll back, record no failure, and back off.
#[tokio::test]
async fn an_unanswered_in_place_check_rolls_back_without_a_failure() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_swaps_to("qwen4:35b-a3b").await;
    answer_some(&fixture.production, 0).await;
    fixture.gate(true, true).await;
    // Too little memory for a side-by-side canary: the check runs in place.
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "rolled_back_unanswered");
    assert!(status.detail.contains("unanswered"), "{}", status.detail);
    assert!(
        status.detail.contains("rollback healthy"),
        "{}",
        status.detail
    );
    assert_eq!(
        *fixture.service.restarts.lock().unwrap(),
        2,
        "swap + rollback"
    );
    assert_eq!(
        *fixture.service.dropin.lock().unwrap(),
        None,
        "incumbent back"
    );
    assert!(status.failed_candidates.is_empty(), "no ban");
    let waiting = status.inconclusive.clone().unwrap();
    assert!(waiting.is_for(&fixture.desired()));
    assert_eq!((waiting.stage.as_str(), waiting.count), ("in_place", 1));
    assert!(waiting.retry_after_unix >= now_unix() + 6 * 3600 - 5);
    // The next run waits: no lease, no restart, no download.
    fixture.production.reset().await;
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let swaps = |purposes: Vec<String>| purposes.iter().filter(|p| *p == "swap").count();
    let before = swaps(fixture.lease_purposes().await);
    assert_eq!(before, 1);
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "inconclusive_backoff");
    assert!(status.detail.contains("1 consecutive"), "{}", status.detail);
    assert_eq!(swaps(fixture.lease_purposes().await), before);
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 2);
    assert_eq!(status.inconclusive, Some(waiting), "carried");
}

/// Round 2, item 1: partly unanswered with every answer passing keeps the
/// swap (speed or a busy endpoint never rolls back).
#[tokio::test]
async fn a_mostly_answered_in_place_check_keeps_the_swap() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_swaps_to("qwen4:35b-a3b").await;
    let answered = TASKS.len().div_ceil(2);
    answer_some(&fixture.production, answered).await;
    fixture.gate(true, true).await;
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "rotated");
    assert!(status.detail.contains("unanswered"), "{}", status.detail);
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 1, "no rollback");
    assert!(status.failed_candidates.is_empty());
    assert_eq!(status.inconclusive, None);
}

/// Round 2, item 1: fewer than `in_place_min_answered_fraction` answered
/// rolls back.
#[tokio::test]
async fn a_mostly_unanswered_in_place_check_rolls_back() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_swaps_to("qwen4:35b-a3b").await;
    answer_some(&fixture.production, TASKS.len() / 2 - 1).await;
    fixture.gate(true, true).await;
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "rolled_back_unanswered");
    assert!(status.failed_candidates.is_empty());
}

/// Round 2, item 2: the backoff doubles per consecutive unanswered run, is
/// capped, and a different candidate starts again.
#[tokio::test]
async fn the_inconclusive_backoff_doubles_is_capped_and_resets() {
    let fixture = Fixture::new().await;
    let desired = fixture.desired();
    let mut status = HostStatus::default();
    let backoff = |status: &HostStatus| {
        let waiting = status.inconclusive.as_ref().unwrap();
        (
            waiting.count,
            waiting.retry_after_unix - waiting.last_at_unix,
        )
    };
    status.record_inconclusive(&desired, "canary", "x", 100, 350);
    assert_eq!(backoff(&status), (1, 100));
    status.record_inconclusive(&desired, "canary", "x", 100, 350);
    assert_eq!(backoff(&status), (2, 200));
    status.record_inconclusive(&desired, "canary", "x", 100, 350);
    assert_eq!(backoff(&status), (3, 350), "capped");
    for _ in 0..80 {
        status.record_inconclusive(&desired, "canary", "x", 100, 350);
    }
    assert_eq!(backoff(&status), (83, 350), "no overflow");
    let mut other = desired.clone();
    other.revision = Some("rev2".to_string());
    status.record_inconclusive(&other, "canary", "x", 100, 350);
    assert_eq!(backoff(&status), (1, 100), "a new candidate starts again");
    status.clear_inconclusive(&desired);
    assert!(
        status.inconclusive.is_some(),
        "only its own candidate clears it"
    );
    status.clear_inconclusive(&other);
    assert!(status.inconclusive.is_none());
    // The defaults: 6 h doubling to a week.
    let exec = RotationExecutorConfig::default();
    assert_eq!(
        (
            exec.inconclusive_retry_base_seconds,
            exec.inconclusive_retry_max_seconds
        ),
        (6 * 3600, 7 * 24 * 3600)
    );
}

/// Round 2, item 2: an inconclusive canary backs off instead of reloading
/// the candidate (and holding the lease) on every timer run.
#[tokio::test]
async fn an_inconclusive_canary_backs_off() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&fixture.canary)
        .await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "canary_inconclusive");
    assert!(status.detail.contains("retried after"), "{}", status.detail);
    let first = status.inconclusive.clone().unwrap();
    assert_eq!((first.stage.as_str(), first.count), ("canary", 1));
    let launches = fixture.launches.lock().unwrap().len();
    let canaries = |purposes: Vec<String>| purposes.iter().filter(|p| *p == "canary").count();
    let leases = canaries(fixture.lease_purposes().await);
    assert_eq!(leases, 1);
    // Within the backoff: nothing is loaded and no lease is asked for.
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending);
    assert_eq!(status.state, "inconclusive_backoff");
    assert_eq!(fixture.launches.lock().unwrap().len(), launches);
    assert_eq!(canaries(fixture.lease_purposes().await), leases);
    // Once it has passed, the canary runs again and the backoff doubles.
    let mut previous = fixture.status();
    previous.inconclusive.as_mut().unwrap().retry_after_unix = now_unix() - 1;
    fixture.previous(previous);
    let (_, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(status.state, "canary_inconclusive");
    assert_eq!(fixture.launches.lock().unwrap().len(), launches + 1);
    let second = status.inconclusive.unwrap();
    assert_eq!(second.count, 2);
    assert_eq!(
        second.retry_after_unix - second.last_at_unix,
        2 * RotationExecutorConfig::default().inconclusive_retry_base_seconds
    );
}

/// Finding 7: production's mapped weights are not spare memory for a
/// side-by-side canary.
#[tokio::test]
async fn the_canary_never_counts_productions_page_cache_as_spare() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let mut facts = host_facts();
    facts.current = Some(ServedFacts {
        pid: Some(4242),
        rss_gib: Some(42.0),
        rss_anon_gib: Some(2.0),
        rss_file_gib: Some(40.0),
        ..ServedFacts::default()
    });
    // 60 GiB available, 26 needed, but 40 of the 60 are production's weights.
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 60.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "canary_deferred_memory");
    assert!(fixture.launches.lock().unwrap().is_empty());
}

/// Made-routine finding a: memory is re-measured right before the restart;
/// a host that no longer has the room defers the swap.
#[tokio::test]
async fn the_swap_is_deferred_when_fresh_memory_no_longer_fits() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_swaps_to("qwen4:35b-a3b").await;
    fixture.gate(true, true).await;
    let mut facts = host_facts();
    facts.mem_available_gib = Some(10.0);
    facts.current = Some(ServedFacts {
        rss_gib: Some(3.0),
        rss_anon_gib: Some(2.0),
        ..ServedFacts::default()
    });
    let (outcome, status) = fixture
        .executor_with(RotationMode::Rotate, 4.0, facts)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "swap_deferred_memory");
    assert!(status.detail.contains("12.0 GiB now"), "{}", status.detail);
    assert!(fixture.service.writes.lock().unwrap().is_empty());
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 0);
}

/// Made-routine finding b: a unit that dies while loading is rolled back at
/// once, not after the start timeout.
#[tokio::test]
async fn a_unit_that_fails_to_load_is_rolled_back_at_once() {
    let fixture = Fixture::new().await;
    *fixture.service.crash_with_dropin.lock().unwrap() = true;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_swaps_to("qwen4:35b-a3b").await;
    fixture.gate(true, true).await;
    let mut executor = fixture.executor(RotationMode::Rotate, 4.0);
    executor.config.executor.canary_start_timeout_seconds = 600;
    let started = Instant::now();
    let (outcome, status) = executor.run_once().await;
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_eq!(outcome, Outcome::Unhealthy);
    assert_eq!(status.state, "rolled_back");
    assert!(
        status.detail.contains("failed during load") && status.detail.contains("rollback healthy"),
        "{}",
        status.detail
    );
    assert_eq!(status.failed_candidates[0].kind, "rolled_back");
    assert_eq!(fixture.service.dropin.lock().unwrap().clone(), None);
}

#[test]
fn unit_states_parse() {
    assert_eq!(parse_unit_state("active\nrunning\n"), UnitState::Up);
    assert_eq!(parse_unit_state("activating\nstart\n"), UnitState::Up);
    assert_eq!(parse_unit_state("failed\nfailed\n"), UnitState::Failed);
    assert_eq!(
        parse_unit_state("activating\nauto-restart\n"),
        UnitState::Failed
    );
    assert_eq!(parse_unit_state("inactive\ndead\n"), UnitState::Down);
    assert_eq!(parse_unit_state(""), UnitState::Unknown);
}

/// Made-routine finding c: without the lease (a peer of the tier, or the
/// big advisor, is rotating) nothing is launched or restarted; a held
/// lease is given back at the end of the run.
#[tokio::test]
async fn the_lease_serialises_canaries_and_swaps() {
    let fixture = Fixture::new().await;
    fixture.deny_lease().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, true).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Rotate, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Busy, "{status:?}");
    assert_eq!(status.state, "busy_lease");
    assert!(status.detail.contains("qc02"), "{}", status.detail);
    assert!(fixture.launches.lock().unwrap().is_empty());
    assert!(fixture.service.writes.lock().unwrap().is_empty());
    assert!(
        !fixture
            .lease_requests()
            .await
            .contains(&"DELETE".to_string()),
        "nothing to give back"
    );
    // Granted: the canary runs and the lease is released afterwards.
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    let requests = fixture.lease_requests().await;
    assert_eq!(requests.first().map(String::as_str), Some("POST"));
    assert_eq!(requests.last().map(String::as_str), Some("DELETE"));
}

/// Made-routine finding c: the incumbent eval loads the production slot,
/// so it waits for an idle endpoint (and the lease).
#[tokio::test]
async fn the_incumbent_eval_waits_for_an_idle_endpoint() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(false, true).await;
    answer_eval(&fixture.production, 9.0, &[]).await;
    answer_eval(&fixture.canary, 18.5, &[]).await;
    let (_, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert!(status.incumbent_eval.is_none());
    assert_eq!(fixture.chat_requests(&fixture.production).await, 0);
}

fn age(path: &Path, seconds: u64) {
    File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(std::time::SystemTime::now() - Duration::from_secs(seconds))
        .unwrap();
}

/// Finding 1: stranded downloads are cleaned up once the plan stops
/// wanting them; never what is unmarked, wanted, running or in the drop-in.
#[tokio::test]
async fn stranded_candidates_are_cleaned_up() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen4:35b-a3b"]).await;
    let models = fixture.root.join("models");
    let make = |dir: &str, file: &str, managed: bool| {
        let dir = models.join(dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(file), b"gguf").unwrap();
        if managed {
            fs::write(dir.join(facts::MANAGED_MARKER), b"1").unwrap();
            age(&dir.join(facts::MANAGED_MARKER), 3 * 24 * 3600);
        }
        dir
    };
    let stranded = make("other__Old-GGUF/r0", "Old-Q4_K_M.gguf.part", true);
    let fresh = make("other__New-GGUF/r0", "New.gguf", true);
    age(&fresh.join(facts::MANAGED_MARKER), 60);
    let unmanaged = make("ansible__Model-GGUF/main", "Model.gguf", false);
    let in_dropin = make("kept__Dropin-GGUF/r1", "a.gguf", true);
    let running = make("kept__Running-GGUF/r2", "m-00001-of-00002.gguf", true);
    let wanted = make(
        "ggml-org__Qwen4-35B-A3B-GGUF/rev1",
        "Other-Q8_0.gguf.part",
        true,
    );
    age(&wanted.join("Other-Q8_0.gguf.part"), 3 * 24 * 3600);
    fs::write(wanted.join("Qwen4-35B-A3B-Q4_K_M.gguf"), b"wanted").unwrap();
    age(&wanted.join("Qwen4-35B-A3B-Q4_K_M.gguf"), 3 * 24 * 3600);
    fixture.service.dropin.lock().unwrap().replace(format!(
        "[Service]\nExecStart=/llama-server --model {}\n",
        in_dropin.join("a.gguf").display()
    ));
    let mut facts = host_facts();
    facts.current = Some(ServedFacts {
        model_path: Some(running.join("m-00001-of-00002.gguf").display().to_string()),
        ..ServedFacts::default()
    });
    let (outcome, status) = fixture
        .executor_with(RotationMode::Canary, 100.0, facts.clone())
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "active");
    assert!(!stranded.exists(), "{:?}", status.cleaned_up);
    assert!(
        !models.join("other__Old-GGUF").exists(),
        "empty repo dir removed"
    );
    assert!(fresh.exists(), "still within the grace period");
    assert!(unmanaged.exists(), "never touches an unmarked directory");
    assert!(in_dropin.exists() && running.exists());
    assert!(!wanted.join("Other-Q8_0.gguf.part").exists());
    assert!(wanted.join("Qwen4-35B-A3B-Q4_K_M.gguf").exists());
    assert_eq!(status.cleaned_up.len(), 2, "{:?}", status.cleaned_up);
    // plan_only never deletes anything.
    let again = make("other__Old-GGUF/r0", "Old.gguf", true);
    fixture
        .executor_with(RotationMode::PlanOnly, 100.0, facts)
        .run_once()
        .await;
    assert!(again.exists());
}

/// Round 2, item 5: a lease Gail refuses outright (advisor roles unset)
/// stops the run as refused; one it could not record is retried later.
#[tokio::test]
async fn refused_and_unrecorded_leases() {
    for (refused, reason, outcome, state) in [
        (
            true,
            "advisor roles are unset for qc02",
            Outcome::Refused,
            "refused_lease",
        ),
        (
            false,
            "lease not recorded: disk full",
            Outcome::Pending,
            "lease_unavailable",
        ),
    ] {
        let fixture = Fixture::new().await;
        fixture.write_plan(RotationMode::Canary, false);
        fixture.production_serves(&["qwen3.5:9b"]).await;
        Mock::given(method("POST"))
            .and(path("/v1/model-rotation/lease"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "host": "qc00",
                "granted": false,
                "refused": refused,
                "holders": [],
                "reason": reason,
            })))
            .with_priority(1)
            .mount(&fixture.gail)
            .await;
        let (got, status) = fixture
            .executor(RotationMode::Canary, 100.0)
            .run_once()
            .await;
        assert_eq!(got, outcome, "{status:?}");
        assert_eq!(status.state, state);
        assert!(status.detail.contains(reason), "{}", status.detail);
        assert!(fixture.launches.lock().unwrap().is_empty(), "no canary");
    }
}

/// Round 2, item 3: the lease is renewed while held (short TTL) and the
/// renewals stop when it is released.
#[tokio::test]
async fn a_held_lease_is_renewed_until_released() {
    let fixture = Fixture::new().await;
    Mock::given(method("POST"))
        .and(path("/v1/model-rotation/lease"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "host": "qc00",
            "granted": true,
            "holders": [],
            "expires_at_unix": now_unix() + 3,
            "reason": "granted",
        })))
        .with_priority(1)
        .mount(&fixture.gail)
        .await;
    let executor = fixture.executor(RotationMode::Canary, 100.0);
    assert!(executor.acquire_lease("canary").await.unwrap().granted);
    let posts = |requests: Vec<String>| requests.iter().filter(|m| *m == "POST").count();
    tokio::time::sleep(Duration::from_millis(2600)).await;
    let renewed = posts(fixture.lease_requests().await);
    assert!(renewed >= 2, "{renewed} POSTs");
    executor.release_lease().await;
    let released = fixture.lease_requests().await;
    assert!(released.contains(&"DELETE".to_string()));
    tokio::time::sleep(Duration::from_millis(1600)).await;
    assert_eq!(posts(fixture.lease_requests().await), posts(released));
}

/// Final round, item 2: a refused renewal loses the lease, and so does
/// running out without one.
#[tokio::test]
async fn a_refused_renewal_loses_the_lease() {
    let fixture = Fixture::new().await;
    Mock::given(method("POST"))
        .and(path("/v1/model-rotation/lease"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "host": "qc00",
            "granted": true,
            "expires_at_unix": now_unix() + 3,
            "reason": "granted",
        })))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&fixture.gail)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/model-rotation/lease"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "host": "qc00",
            "granted": false,
            "holders": ["qc02"],
            "reason": "conflicts with qc02 (same tier `cpu`)",
        })))
        .with_priority(2)
        .mount(&fixture.gail)
        .await;
    let executor = fixture.executor(RotationMode::Rotate, 100.0);
    assert!(executor.lease_lost().is_some(), "nothing held yet");
    assert!(executor.acquire_lease("swap").await.unwrap().granted);
    assert_eq!(executor.lease_lost(), None);
    tokio::time::sleep(Duration::from_millis(1700)).await;
    let lost = executor.lease_lost().expect("the renewal was refused");
    assert!(lost.contains("refused"), "{lost}");
    // A lease that runs out without a renewal is lost too.
    executor.release_lease().await;
    executor
        .lease_held
        .store(true, std::sync::atomic::Ordering::SeqCst);
    executor
        .lease_state
        .valid_until_unix
        .store(now_unix() - 1, std::sync::atomic::Ordering::SeqCst);
    assert!(executor.lease_lost().unwrap().contains("ran out"));
}

/// Final round, item 2: the swap never restarts production without the
/// lease, even when it was granted earlier in the run.
#[tokio::test]
async fn the_swap_never_starts_without_the_lease() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, true).await;
    // Granted, but already over (as after renewals that kept failing).
    Mock::given(method("POST"))
        .and(path("/v1/model-rotation/lease"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "host": "qc00",
            "granted": true,
            "expires_at_unix": now_unix() - 1,
            "reason": "granted",
        })))
        .with_priority(1)
        .mount(&fixture.gail)
        .await;
    let (outcome, status) = fixture.executor(RotationMode::Rotate, 4.0).run_once().await;
    assert_eq!(outcome, Outcome::Pending, "{status:?}");
    assert_eq!(status.state, "lease_lost");
    assert!(status.detail.contains("not started"), "{}", status.detail);
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 0);
    assert!(fixture.service.writes.lock().unwrap().is_empty());
    assert!(status.failed_candidates.is_empty());
}

/// Final round, item 3: a second run on the host exits as busy without
/// touching anything, and never reports (a report ends the first run's
/// lease).
#[tokio::test]
async fn a_second_run_on_the_host_exits_busy() {
    use fs2::FileExt;
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    let mut previous = failed_before(&fixture.desired());
    previous.state = "running".to_string();
    fixture.previous(previous.clone());
    let held = fs::File::create(fixture.root.join("run.lock")).unwrap();
    held.lock_exclusive().unwrap();
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Busy);
    assert_eq!(status.state, "busy_run");
    assert!(fixture.launches.lock().unwrap().is_empty());
    assert!(fixture.lease_purposes().await.is_empty());
    assert_eq!(fixture.status().state, "running", "status file untouched");
    let reports = fixture
        .gail
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|request| request.url.path() == "/v1/model-rotation/status")
        .count();
    assert_eq!(reports, 0);
    // Once the first run ends, the next one runs normally.
    FileExt::unlock(&held).unwrap();
    let (_, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_ne!(status.state, "busy_run");
}
