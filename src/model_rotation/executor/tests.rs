use std::sync::{Arc, Mutex};

use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path, query_param},
};

use super::*;
use crate::model_rotation::{
    gguf::synthetic_gguf,
    planner::{Budget, EstimateBasis, ResidentEstimate},
};

/// Records drop-in writes and restarts instead of touching systemd.
#[derive(Clone, Default)]
struct FakeService {
    dropin: Arc<Mutex<Option<String>>>,
    writes: Arc<Mutex<Vec<Option<String>>>>,
    restarts: Arc<Mutex<usize>>,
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
}

/// A "llama-server" that is really a mock HTTP server.
struct FakeLauncher {
    base_url: String,
    launches: Arc<Mutex<Vec<Vec<String>>>>,
}

impl CanaryLauncher for FakeLauncher {
    fn launch(&self, _binary: &Path, args: &[String], _port: u16) -> io::Result<CanaryProcess> {
        self.launches.lock().unwrap().push(args.to_vec());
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
    model_bytes: Vec<u8>,
}

fn smoke_ok() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "choices": [{"message": {"content": "{\"ok\": true, \"n\": 7}"}}],
        "timings": {"predicted_per_second": 18.5},
    }))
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
        Self {
            _dir: dir,
            root,
            hub,
            canary,
            production,
            gail,
            service: FakeService::default(),
            launches: Arc::default(),
            model_bytes,
        }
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
            },
            extra_args: Vec::new(),
        }
    }

    fn write_plan(&self, mode: RotationMode, unique_tier: bool) {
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
                desired: Some(self.desired()),
                budget: Budget {
                    ram_gib: 33.0,
                    vram_gib: 0.0,
                    disk_free_gib: 80.0,
                },
                considered: Vec::new(),
            }],
        };
        fs::write(
            self.root.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
    }

    fn executor(&self, mode: RotationMode, mem_available_gib: f64) -> Executor {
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
            }),
            service: Box::new(self.service.clone()),
            token: Some("test-token".to_string()),
            service_base: self.production.uri(),
            mem_available: Box::new(move || Some(mem_available_gib)),
            health_poll: Duration::from_millis(20),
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
}

#[tokio::test]
async fn canary_mode_downloads_verifies_and_canaries_without_touching_the_unit() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.canary)
        .await;
    let executor = fixture.executor(RotationMode::Rotate, 100.0);
    let (outcome, status) = executor.run_once().await;
    assert_eq!(outcome, Outcome::Done, "{status:?}");
    assert_eq!(status.state, "canary_passed");
    assert_eq!(status.architecture.as_deref(), Some("qwen4_moe"));
    let canary = status.canary.unwrap();
    assert!(canary.passed && canary.side_by_side && canary.json_ok);
    assert_eq!(canary.tokens_per_second, Some(18.5));
    let launches = fixture.launches.lock().unwrap();
    assert!(launches[0].contains(&"--no-mmap".to_string()));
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
    assert!(fixture.service.writes.lock().unwrap().is_empty());
    assert_eq!(*fixture.service.restarts.lock().unwrap(), 0);
}

#[tokio::test]
async fn slow_canary_fails_the_tokens_per_second_floor() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Canary, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"content": "{\"ok\": true, \"n\": 7}"}}],
            "timings": {"predicted_per_second": 0.4},
        })))
        .mount(&fixture.canary)
        .await;
    let (outcome, status) = fixture
        .executor(RotationMode::Canary, 100.0)
        .run_once()
        .await;
    assert_eq!(outcome, Outcome::Unhealthy);
    assert!(status.detail.contains("below"), "{}", status.detail);
}

#[tokio::test]
async fn gate_refuses_without_failover() {
    let fixture = Fixture::new().await;
    fixture.write_plan(RotationMode::Rotate, false);
    fixture.production_serves(&["qwen3.5:9b"]).await;
    fixture.gate(true, false).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.canary)
        .await;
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
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.canary)
        .await;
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
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.canary)
        .await;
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
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(smoke_ok())
        .mount(&fixture.canary)
        .await;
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

#[test]
fn systemd_quoting() {
    assert_eq!(systemd_quote("--alias"), "--alias");
    assert_eq!(systemd_quote("qwen4:35b-a3b"), "qwen4:35b-a3b");
    assert_eq!(systemd_quote("a b"), "\"a b\"");
    assert_eq!(systemd_quote("100%"), "\"100%%\"");
}
