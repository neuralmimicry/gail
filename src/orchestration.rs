use std::{
    collections::{HashMap, HashSet},
    env,
    sync::Arc,
    time::Duration,
};

use axum::http::{HeaderMap, StatusCode, header::AUTHORIZATION};
use reqwest::Client;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{
    sync::{Mutex, Notify, OwnedSemaphorePermit, Semaphore, oneshot},
    task::JoinSet,
    time::{Instant, sleep},
};
use tracing::{info, warn};
use uuid::Uuid;
use zeroize::Zeroize;

use crate::{
    aarnn_bridge::{AarnnMirrorClient, AarnnMirrorExchange},
    adaptive_schema, aer, api_issues,
    config::{
        ApiTokenConfig, AuditLoggingConfig, GailConfig, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS,
        ProviderProfile,
    },
    errors::{GailError, Result, message_indicates_quota},
    hardware::{detect_hardware, log_hardware_profile},
    llm_ledger::{LlmLedger, LlmLedgerRecord},
    metrics::{CandidateMetricsSummary, HealthBucket, LocalUsageTelemetry, MetricsStore},
    model_credentials::ModelCredentialVault,
    models::{
        AarnnMirrorDirection, AerDecodeRequest, AerDecodeResponse, AerEncodeRequest,
        AerEncodeResponse, AuthContext, CandidateInvocationSummary, CandidateSummary,
        CompletionRequest, CompletionResponse, CompletionTrace, HealthResponse,
        NeuromorphicAnalyzeRequest, NeuromorphicPredictRequest, NeuromorphicPredictResponse,
        ProviderCompletionRequest, ReadinessResponse, SelectionMode, SpecialistAnalysisResponse,
        TranscriptionResponse,
    },
    nmc_telemetry::{NmcAgentSignal, NmcTelemetryClient},
    personal_data::Principal,
    prompt_budget::{PromptCompactionReport, compact_provider_request},
    provider_admission::{
        admission_endpoint_matches, admission_model_matches, admitted_for_kind, admitted_for_model,
    },
    providers::{
        ProviderHealth, ProviderInvocationResponse, TranscriptionInput, build_adapter,
        normalize_provider_type, provider_request_from_profile,
    },
    request_endpoints::{RequestEndpointPolicy, same_endpoint},
    routing::{default_routing_profiles, resolve_routing_profiles_path},
    specialists::{
        SpecialistEngine, analyze_specialist_engines, build_specialist_engines,
        specialist_engine_summaries,
    },
    trading::{TradingBridge, TradingBridgeHandle},
};

const DEFAULT_PROVIDER_HEALTH_TIMEOUT_SECONDS: u64 = 8;
const DEFAULT_READINESS_CACHE_TTL_SECONDS: u64 = 15;

/// Native llama.cpp readiness includes a real completion request.  A fixed
/// four-second deadline is too short for the CPU-only 4B endpoint while it is
/// loading or draining a previous request, so make the deadline configurable
/// and keep a bounded safe default for deployments that do not set it.
fn provider_health_timeout_seconds() -> u64 {
    env_int_any(
        &[
            "GAIL_PROVIDER_HEALTH_TIMEOUT_SECONDS",
            "REFINER_AI_PROVIDER_HEALTH_TIMEOUT_SECONDS",
        ],
        DEFAULT_PROVIDER_HEALTH_TIMEOUT_SECONDS,
    )
    .clamp(4, 60)
}

/// `/readyz` is called by both Kubernetes and external monitors.  Provider
/// readiness includes a real completion probe for native llama.cpp endpoints,
/// so it must not run inline for every kubelet request.  Keep the cache short
/// enough to notice a reboot or a failed model, while allowing the probe to
/// complete without making the Gail Service flap between ready and not-ready.
fn readiness_cache_ttl() -> Duration {
    Duration::from_secs(
        env_int_any(
            &[
                "GAIL_READINESS_CACHE_TTL_SECONDS",
                "REFINER_AI_READINESS_CACHE_TTL_SECONDS",
            ],
            DEFAULT_READINESS_CACHE_TTL_SECONDS,
        )
        .clamp(1, 120),
    )
}

fn completion_metric_source(response: &CompletionResponse) -> &'static str {
    if response
        .trace
        .as_ref()
        .is_some_and(|trace| trace.final_source.eq_ignore_ascii_case("aarnn"))
    {
        "snn"
    } else {
        "llm"
    }
}

fn completion_metric_success(response: &CompletionResponse) -> bool {
    response
        .trace
        .as_ref()
        .is_none_or(|trace| !trace.final_source.eq_ignore_ascii_case("degraded_policy"))
}

#[derive(Clone)]
pub struct GailService {
    inner: Arc<GailServiceInner>,
}

#[derive(Clone, Debug)]
pub(crate) struct ElmAdvisoryResult {
    pub task_id: String,
    pub model_digest: Option<String>,
    pub proposal: Option<f64>,
    pub uncertainty: Option<f64>,
    pub applied: bool,
    pub influence_cap: f64,
    pub reason: Option<String>,
    pub elapsed_ms: f64,
}

struct GailServiceInner {
    governance: crate::governance::Governance,
    config: GailConfig,
    client: Client,
    metrics: MetricsStore,
    llm_ledger: Option<LlmLedger>,
    specialists: Vec<SpecialistEngine>,
    aarnn_bridge: Option<AarnnMirrorClient>,
    nmc_telemetry: Option<NmcTelemetryClient>,
    trading_bridge: Option<TradingBridge>,
    _trading_bridge_handle: Option<TradingBridgeHandle>,
    model_credential_vault: Option<Arc<ModelCredentialVault>>,
    load_tracker: Arc<Mutex<LoadTracker>>,
    load_released: Arc<Notify>,
    round_robin_cursors: Arc<Mutex<HashMap<String, usize>>>,
    interactive_pool: Arc<Semaphore>,
    solver_pool: Arc<Semaphore>,
    trading_pool: Arc<Semaphore>,
    postgres_dsn: Option<String>,
    readiness_cache: ReadinessCache,
    /// Which caller-named `base_url`s are admitted, and which may receive
    /// server-held credentials (GAIL-G01).
    request_endpoints: RequestEndpointPolicy,
    model_rotation: Option<Arc<crate::model_rotation::runtime::ModelRotationRuntime>>,
    /// Live-versus-teacher admission (see `crate::teacher_gateway`). One
    /// gate is shared by the preliminary service the trading bridge holds
    /// and the final service, so advisor calls preempt teacher calls too.
    teacher_gate: Arc<crate::teacher_gateway::TeacherGate>,
    /// Planned advisor maintenance windows (`crate::advisor_maintenance`),
    /// loaded before the trading bridge makes its first routing decision.
    advisor_maintenance: crate::advisor_maintenance::AdvisorMaintenance,
    #[cfg(feature = "elm")]
    elm_runtime: Option<Arc<ElmRuntime>>,
}

#[cfg(feature = "elm")]
struct ElmRuntime {
    registry: Option<Arc<crate::elm::ModelRegistry>>,
    inference: Option<crate::elm::executor::InferenceExecutor>,
    inference_failures: Mutex<HashMap<String, u32>>,
    error: Option<String>,
}

#[derive(Default)]
struct ReadinessCache {
    state: Mutex<ReadinessCacheState>,
    refresh_finished: Notify,
}

#[derive(Default)]
struct ReadinessCacheState {
    value: Option<CachedReadiness>,
    refresh_in_progress: bool,
}

struct CachedReadiness {
    response: ReadinessResponse,
    refreshed_at: Instant,
}

#[derive(Clone, Debug)]
struct ProviderCandidate {
    profile: ProviderProfile,
    source: String,
    provider_type: String,
    configured_model: String,
    preferred: bool,
    weight: f64,
    specialties: HashSet<String>,
    roles: HashSet<String>,
    host_group: Option<String>,
    priority_bias: f64,
    usage_penalty_decay_seconds: f64,
    max_concurrent_requests: Option<usize>,
    resource_cost_cpu: f64,
    resource_cost_ram_mb: u64,
    resource_cost_vram_mb: u64,
    host_cpu_budget: Option<f64>,
    host_ram_budget_mb: Option<u64>,
    host_vram_budget_mb: Option<u64>,
    nmc_agent_id: Option<String>,
    nmc_host: Option<String>,
}

#[cfg(feature = "elm")]
fn routing_elm_feature_schema() -> crate::elm_config::FeatureSchema {
    crate::elm_config::FeatureSchema {
        id: "gail-routing-candidate-utility:v1".into(),
        version: 1,
        names: vec![
            "baseline_score",
            "configured_weight",
            "priority_bias",
            "specialty_overlap",
            "role_fit",
            "health_score",
            "preferred",
            "metrics_bonus",
            "model_size_bonus",
            "model_size_billions",
            "usage_penalty",
            "resource_penalty",
            "nmc_pressure",
            "candidate_pressure",
            "host_pressure",
            "queue_depth",
            "latency_seconds",
            "health_ok",
            "tokens_per_second",
            "throughput_missing",
            "provider_openai",
            "provider_gemini",
            "provider_ollama",
            "provider_nvidia",
            "provider_other",
            "nmc_constrained",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        units: vec![
            "score",
            "score",
            "score",
            "count",
            "score",
            "score",
            "boolean",
            "score",
            "score",
            "billions_of_parameters",
            "score",
            "score",
            "ratio",
            "ratio",
            "ratio",
            "requests",
            "seconds",
            "boolean",
            "tokens_per_second",
            "boolean",
            "boolean",
            "boolean",
            "boolean",
            "boolean",
            "boolean",
            "boolean",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
    }
}

#[derive(Debug)]
struct InvocationResult {
    candidate: ProviderCandidate,
    response: Option<ProviderInvocationResponse>,
    error: Option<String>,
    latency_ms: Option<u64>,
    queue_wait_ms: Option<u64>,
    quality: f64,
    score: f64,
}

#[derive(Clone, Debug, Serialize)]
struct EndpointTelemetryRow {
    candidate_id: String,
    provider: Option<String>,
    configured_model: Option<String>,
    resolved_model: Option<String>,
    endpoint_scope: String,
    endpoint_host: Option<String>,
    endpoint_port: Option<u16>,
    endpoint_suffix: Option<String>,
    successes: u64,
    failures: u64,
    total: u64,
    success_rate: Option<f64>,
    ewma_latency_ms: Option<f64>,
    ewma_queue_wait_ms: Option<f64>,
    ewma_inference_ms: Option<f64>,
    last_status: Option<String>,
    last_error: Option<String>,
    updated_at: Option<f64>,
}

#[derive(Clone, Debug)]
struct RankedCandidate {
    candidate: ProviderCandidate,
    score: f64,
    health_ok: bool,
    health_mode: Option<String>,
    generation_tokens_per_second: Option<f64>,
}

#[derive(Default)]
struct LoadTracker {
    candidate_in_flight: HashMap<String, usize>,
    candidate_waiting: HashMap<String, usize>,
    host_usage: HashMap<String, HostLoad>,
}

impl LoadTracker {
    fn release_reservation(&mut self, reservation: &LoadReservation) {
        if let Some(current) = self
            .candidate_in_flight
            .get(reservation.candidate_id.as_str())
            .copied()
        {
            if current <= 1 {
                self.candidate_in_flight
                    .remove(reservation.candidate_id.as_str());
            } else {
                self.candidate_in_flight
                    .insert(reservation.candidate_id.clone(), current - 1);
            }
        }
        if let Some(host_group) = reservation.host_group.as_ref() {
            let mut should_remove = false;
            if let Some(current) = self.host_usage.get_mut(host_group) {
                current.requests = current.requests.saturating_sub(1);
                current.cpu = (current.cpu - reservation.resource_cost_cpu).max(0.0);
                current.ram_mb = current
                    .ram_mb
                    .saturating_sub(reservation.resource_cost_ram_mb);
                current.vram_mb = current
                    .vram_mb
                    .saturating_sub(reservation.resource_cost_vram_mb);
                should_remove = current.requests == 0;
            }
            if should_remove {
                self.host_usage.remove(host_group);
            }
        }
    }

    fn release_waiting(&mut self, candidate_id: &str) {
        if let Some(current) = self.candidate_waiting.get(candidate_id).copied() {
            if current <= 1 {
                self.candidate_waiting.remove(candidate_id);
            } else {
                self.candidate_waiting
                    .insert(candidate_id.to_string(), current - 1);
            }
        }
    }
}

/// Counts one request queued for a candidate slot.
///
/// Every exit releases the count, including cancellation: the id stays in
/// the guard until `release()` holds the tracker lock, so a caller dropped
/// while `release()` waits for that lock still releases through `Drop`.
#[must_use = "dropping the guard releases the queued count immediately"]
struct CandidateWaitingGuard {
    service: GailService,
    candidate_id: Option<String>,
}

impl CandidateWaitingGuard {
    fn new(service: GailService, candidate_id: String) -> Self {
        Self {
            service,
            candidate_id: Some(candidate_id),
        }
    }

    async fn release(mut self) {
        let service = self.service.clone();
        let mut tracker = service.inner.load_tracker.lock().await;
        if let Some(candidate_id) = self.candidate_id.take() {
            tracker.release_waiting(&candidate_id);
        }
        drop(tracker);
        service.inner.load_released.notify_waiters();
    }
}

impl Drop for CandidateWaitingGuard {
    fn drop(&mut self) {
        let Some(candidate_id) = self.candidate_id.take() else {
            return;
        };
        // Release synchronously when the tracker is free so a cancelled
        // waiter never leaves a stale queue depth behind it; otherwise hand
        // the release to the runtime.
        if let Ok(mut tracker) = self.service.inner.load_tracker.try_lock() {
            tracker.release_waiting(&candidate_id);
            drop(tracker);
            self.service.inner.load_released.notify_waiters();
            return;
        }
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let service = self.service.clone();
                handle.spawn(async move {
                    service.release_candidate_waiting(candidate_id).await;
                });
            }
            Err(_) => warn!(
                candidate_id = %candidate_id,
                "candidate queue count dropped outside a Tokio runtime and was not released"
            ),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct HostLoad {
    requests: usize,
    cpu: f64,
    ram_mb: u64,
    vram_mb: u64,
}

#[derive(Clone, Debug, Default)]
struct CandidateLoadSnapshot {
    candidate_in_flight: usize,
    candidate_waiting: usize,
    candidate_limit_ratio: f64,
    candidate_limit_reached: bool,
    host_budget_ratio: f64,
    host_budget_reached: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct CandidateDispatchEstimate {
    samples: u64,
    useful_rate: f64,
    service_time_ms: f64,
    queue_depth: usize,
    candidate_parallelism: usize,
    estimated_completion_ms: f64,
    estimated_useful_completion_ms: f64,
}

#[derive(Clone, Debug)]
struct LoadReservation {
    candidate_id: String,
    host_group: Option<String>,
    resource_cost_cpu: f64,
    resource_cost_ram_mb: u64,
    resource_cost_vram_mb: u64,
}

/// Owns one candidate/host capacity reservation.
///
/// `reserve_candidate_load` creates the guard while it still holds the
/// tracker lock, so there is no await point at which a reservation exists
/// without an owner. Every exit releases it, including cancellation: the
/// reservation stays in the guard until `release()` holds the tracker lock,
/// so a caller dropped while `release()` waits for that lock still releases
/// through `Drop`. A leaked reservation keeps a candidate "full" for the
/// life of the process while its backend sits idle.
#[must_use = "dropping the guard releases the reservation immediately"]
struct LoadReservationGuard {
    service: GailService,
    reservation: Option<LoadReservation>,
}

impl LoadReservationGuard {
    fn new(service: GailService, reservation: LoadReservation) -> Self {
        Self {
            service,
            reservation: Some(reservation),
        }
    }

    async fn release(mut self) {
        let service = self.service.clone();
        let mut tracker = service.inner.load_tracker.lock().await;
        if let Some(reservation) = self.reservation.take() {
            tracker.release_reservation(&reservation);
        }
        drop(tracker);
        service.inner.load_released.notify_waiters();
    }
}

impl Drop for LoadReservationGuard {
    fn drop(&mut self) {
        let Some(reservation) = self.reservation.take() else {
            return;
        };
        // Release synchronously when the tracker is free, so capacity is
        // back before the cancelled task finishes unwinding; otherwise hand
        // the release to the runtime.
        if let Ok(mut tracker) = self.service.inner.load_tracker.try_lock() {
            tracker.release_reservation(&reservation);
            drop(tracker);
            self.service.inner.load_released.notify_waiters();
            return;
        }
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let service = self.service.clone();
                handle.spawn(async move {
                    service.release_candidate_load(reservation).await;
                });
            }
            Err(_) => warn!(
                candidate_id = %reservation.candidate_id,
                "candidate load reservation dropped outside a Tokio runtime and was not released"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkloadClass {
    Interactive,
    Solver,
    Trading,
}

impl WorkloadClass {
    fn label(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Solver => "solver",
            Self::Trading => "trading",
        }
    }
}

#[derive(Clone, Debug)]
struct RoundRobinContext {
    provider_key: String,
    model_key: String,
    key: String,
    group_size: usize,
}

impl GailService {
    pub fn metrics(&self) -> MetricsStore {
        self.inner.metrics.clone()
    }

    pub(crate) fn teacher_gate(&self) -> &Arc<crate::teacher_gateway::TeacherGate> {
        &self.inner.teacher_gate
    }
    pub async fn new(config: GailConfig) -> Result<Self> {
        let encryption_key = env::var("GAIL_MODEL_CREDENTIALS_ENCRYPTION_KEY").ok();
        Self::new_with_model_credential_key(config, encryption_key).await
    }

    /// Creates the service with a runtime encryption key for model-provider
    /// credentials. The key is not read from Gail's YAML configuration.
    pub async fn new_with_model_credential_key(
        config: GailConfig,
        encryption_key: Option<String>,
    ) -> Result<Self> {
        let maintenance = crate::advisor_maintenance::AdvisorMaintenance::open(&config, "serve");
        Self::build(config, encryption_key, maintenance).await
    }

    /// The service with a given maintenance registry (tests share an
    /// in-memory one between several simulated processes).
    pub async fn new_with_advisor_maintenance(
        config: GailConfig,
        maintenance: crate::advisor_maintenance::AdvisorMaintenance,
    ) -> Result<Self> {
        Self::build(config, None, maintenance).await
    }

    async fn build(
        mut config: GailConfig,
        mut encryption_key: Option<String>,
        advisor_maintenance: crate::advisor_maintenance::AdvisorMaintenance,
    ) -> Result<Self> {
        // Before anything routes (the trading bridge starts below), so a
        // restart in the middle of a window never sends work to a stopped
        // endpoint.
        advisor_maintenance.load_before_routing().await;
        config.elm.normalize()?;
        #[cfg(feature = "elm")]
        let elm_runtime = if config.elm.enabled() {
            let root = config.elm.registry_path.clone();
            let max_bytes = config.elm.lifecycle.artifact_max_bytes;
            match tokio::task::spawn_blocking(move || {
                crate::elm::ModelRegistry::open(root, max_bytes)
            })
            .await
            {
                Ok(Ok(registry)) => match crate::elm::executor::InferenceExecutor::new(
                    config.elm.budgets.max_training_threads.min(4),
                    config.elm.budgets.max_inference_queue,
                ) {
                    Ok(inference) => Some(Arc::new(ElmRuntime {
                        registry: Some(Arc::new(registry)),
                        inference: Some(inference),
                        inference_failures: Mutex::new(HashMap::new()),
                        error: None,
                    })),
                    Err(error) => Some(Arc::new(ElmRuntime {
                        registry: Some(Arc::new(registry)),
                        inference: None,
                        inference_failures: Mutex::new(HashMap::new()),
                        error: Some(error.to_string()),
                    })),
                },
                Ok(Err(error)) => Some(Arc::new(ElmRuntime {
                    registry: None,
                    inference: None,
                    inference_failures: Mutex::new(HashMap::new()),
                    error: Some(error.to_string()),
                })),
                Err(error) => Some(Arc::new(ElmRuntime {
                    registry: None,
                    inference: None,
                    inference_failures: Mutex::new(HashMap::new()),
                    error: Some(error.to_string()),
                })),
            }
        } else {
            None
        };
        let governance = crate::governance::Governance::new(&config.governance, &config.security)?;
        let request_endpoints =
            RequestEndpointPolicy::from_config(&config, local_ollama_fallback_base_url().as_str())?;
        tracing::info!(
            allowed_request_endpoints = request_endpoints.allowed_len(),
            "request base_url policy: configured provider endpoints plus security.allowed_request_endpoints"
        );
        adaptive_schema::configure_persistence(config.storage.adaptive_schema_path.clone()).await;
        api_issues::configure_persistence(
            config.storage.api_issues_path.clone(),
            config.storage.postgres_dsn.clone(),
        )
        .await;
        let client = Client::builder()
            .use_rustls_tls()
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(8)
            .tcp_keepalive(Duration::from_secs(30))
            .user_agent(format!("gail/{}", env!("CARGO_PKG_VERSION")))
            .build()?;
        let hardware = detect_hardware().await;
        log_hardware_profile("api_service", &hardware);
        let llm_ledger = LlmLedger::from_config(&config).await;
        // LlmLedger::from_config performs the shared schema migration when
        // the ledger is enabled.  Do not run the same DDL a second time here:
        // on a fresh rollout that duplicated migration can deadlock against
        // the mirror/trainer workers.  Comparative validation uses the same
        // tables, so it does not need a separate migration.
        let metrics = MetricsStore::new(config.storage.metrics_path.clone()).await?;
        let model_credential_vault_result = if let Some(key) = encryption_key.as_deref() {
            ModelCredentialVault::open(&config.storage.model_credentials_path, key)
                .await
                .map(Arc::new)
                .map(Some)
                .map_err(|_| {
                    GailError::invalid_config(
                        "could not open the encrypted model-provider credential store",
                    )
                })
        } else {
            Ok(None)
        };
        if let Some(key) = &mut encryption_key {
            key.zeroize();
        }
        let model_credential_vault = model_credential_vault_result?;
        let specialists = build_specialist_engines(&config, client.clone());
        let aarnn_bridge = AarnnMirrorClient::from_config(&config, client.clone(), &specialists);
        let nmc_telemetry = NmcTelemetryClient::from_config(&config, client.clone());
        let load_tracker = Arc::new(Mutex::new(LoadTracker::default()));
        let load_released = Arc::new(Notify::new());
        let teacher_gate = Arc::new(crate::teacher_gateway::TeacherGate::default());
        let round_robin_cursors = Arc::new(Mutex::new(HashMap::new()));
        let suggested_interactive_pool = suggested_pool_size(
            hardware.cpu_cores,
            config.orchestration.interactive_pool_max_in_flight,
            2,
        );
        let suggested_solver_pool = suggested_pool_size(
            hardware.cpu_cores,
            config.orchestration.solver_pool_max_in_flight,
            3,
        );
        let interactive_pool = Arc::new(Semaphore::new(
            env_int_any(
                &[
                    "GAIL_INTERACTIVE_POOL_MAX_IN_FLIGHT",
                    "REFINER_AI_INTERACTIVE_POOL_MAX_IN_FLIGHT",
                ],
                suggested_interactive_pool as u64,
            )
            .max(1) as usize,
        ));
        let solver_pool = Arc::new(Semaphore::new(
            env_int_any(
                &[
                    "GAIL_SOLVER_POOL_MAX_IN_FLIGHT",
                    "REFINER_AI_SOLVER_POOL_MAX_IN_FLIGHT",
                ],
                suggested_solver_pool as u64,
            )
            .max(1) as usize,
        ));
        let postgres_dsn = config.storage.postgres_dsn.clone();
        let trading_pool = Arc::new(Semaphore::new(
            env_int_any(
                &["GAIL_TRADING_POOL_MAX_IN_FLIGHT"],
                config.orchestration.trading_pool_max_in_flight as u64,
            )
            .max(1) as usize,
        ));
        tracing::info!(
            interactive_pool_size = interactive_pool.available_permits(),
            solver_pool_size = solver_pool.available_permits(),
            trading_pool_size = trading_pool.available_permits(),
            "configured workload pool capacities"
        );

        // Construct a preliminary service (without trading) to pass into the trading bridge.
        let preliminary = Self {
            inner: Arc::new(GailServiceInner {
                governance: governance.clone(),
                config: config.clone(),
                client: client.clone(),
                metrics: metrics.clone(),
                llm_ledger: llm_ledger.clone(),
                specialists: specialists.clone(),
                aarnn_bridge: aarnn_bridge.clone(),
                nmc_telemetry: nmc_telemetry.clone(),
                trading_bridge: None,
                _trading_bridge_handle: None,
                model_credential_vault: model_credential_vault.clone(),
                load_tracker: load_tracker.clone(),
                load_released: load_released.clone(),
                round_robin_cursors: round_robin_cursors.clone(),
                interactive_pool: interactive_pool.clone(),
                solver_pool: solver_pool.clone(),
                trading_pool: trading_pool.clone(),
                postgres_dsn: postgres_dsn.clone(),
                readiness_cache: ReadinessCache::default(),
                request_endpoints: request_endpoints.clone(),
                model_rotation: None,
                teacher_gate: teacher_gate.clone(),
                advisor_maintenance: advisor_maintenance.clone(),
                #[cfg(feature = "elm")]
                elm_runtime: elm_runtime.clone(),
            }),
        };

        // Start trading bridge if configured.
        let (trading_bridge, trading_bridge_handle) = if config.trading.is_viable() {
            tracing::info!("trading: bridge is enabled — starting background loop");
            let trading_cfg = config.trading.clone();
            let (bridge, handle) = TradingBridge::start(trading_cfg, preliminary).await;
            (Some(bridge), Some(handle))
        } else {
            (None, None)
        };

        let model_rotation = config
            .model_rotation
            .enabled
            .then(|| crate::model_rotation::runtime::ModelRotationRuntime::new(&config));
        if let Some(runtime) = model_rotation.as_ref() {
            tracing::info!(
                mode = runtime.config().mode.as_str(),
                endpoints = runtime.config().endpoints.len(),
                "model rotation: runtime enabled"
            );
            // No probe, eval, canary, swap or alias route touches an
            // endpoint while a maintenance window holds it out.
            let maintenance = advisor_maintenance.clone();
            runtime.set_exclusion(Arc::new(move |profile: &ProviderProfile| {
                maintenance.excludes_profile(profile)
            }));
            runtime.spawn();
        }
        advisor_maintenance.set_probe(crate::advisor_maintenance::http_probe(client.clone()));
        advisor_maintenance.spawn(true);
        let service = Self {
            inner: Arc::new(GailServiceInner {
                governance,
                config,
                client,
                metrics,
                llm_ledger,
                specialists,
                aarnn_bridge,
                nmc_telemetry,
                trading_bridge,
                _trading_bridge_handle: trading_bridge_handle,
                model_credential_vault,
                load_tracker,
                load_released,
                round_robin_cursors,
                interactive_pool,
                solver_pool,
                trading_pool,
                postgres_dsn,
                readiness_cache: ReadinessCache::default(),
                request_endpoints,
                model_rotation,
                teacher_gate,
                advisor_maintenance,
                #[cfg(feature = "elm")]
                elm_runtime,
            }),
        };
        #[cfg(feature = "elm")]
        if let Some(registry) = service
            .inner
            .elm_runtime
            .as_ref()
            .and_then(|runtime| runtime.registry.as_ref())
            .cloned()
        {
            tokio::spawn(async move {
                let mut refresh_interval = tokio::time::interval(Duration::from_secs(2));
                loop {
                    refresh_interval.tick().await;
                    let follower = registry.clone();
                    match tokio::task::spawn_blocking(move || follower.refresh()).await {
                        Ok(Ok(true)) => {
                            info!(
                                revision = registry.revision(),
                                "ELM serving snapshot refreshed from the durable registry"
                            )
                        }
                        Ok(Ok(false)) => {}
                        Ok(Err(error)) => {
                            warn!(error = %error, "ELM registry refresh failed; retaining the last complete serving snapshot")
                        }
                        Err(error) => {
                            warn!(error = %error, "ELM registry refresh task failed")
                        }
                    }
                }
            });
        }
        Ok(service)
    }

    pub fn config(&self) -> &GailConfig {
        &self.inner.config
    }

    /// The shared outbound HTTP client.
    pub fn http_client(&self) -> &Client {
        &self.inner.client
    }

    pub fn governance(&self) -> &crate::governance::Governance {
        &self.inner.governance
    }

    /// Business advice uses the existing registry identity and horizon. This
    /// adds no bypass around the normal ELM per-decision gates.
    #[cfg(feature = "elm")]
    pub(crate) fn business_model_matches(&self, task: &str, digest: &str, horizon: u64) -> bool {
        self.inner
            .elm_runtime
            .as_ref()
            .and_then(|r| r.registry.as_ref())
            .and_then(|r| r.champion(task))
            .is_some_and(|artifact| {
                artifact.content_sha256 == digest
                    && artifact.metadata.horizon_seconds == Some(horizon)
                    && artifact.metadata.domain_scope == "capacity"
                    && !artifact.metadata.fixture_only
            })
    }

    /// Whether the caller acts for the operator's own trading: a client
    /// named in `trading.admin_client_ids`. An empty list names nobody.
    pub(crate) fn personal_data_principal(&self, auth: &AuthContext) -> Principal {
        let operator = auth.client_id.as_deref().is_some_and(|client| {
            self.inner
                .config
                .trading
                .admin_client_ids
                .iter()
                .any(|id| id == client)
        });
        if operator {
            Principal::Operator
        } else {
            Principal::Other
        }
    }

    pub(crate) fn elm_status_value(&self, principal: Principal) -> Value {
        let mut status = json!({
            "build_supported": cfg!(feature = "elm"),
            "enabled": self.inner.config.elm.enabled(),
            "mode": self.inner.config.elm.mode,
            "online_updates": false,
            "effective_config": {
                "tasks": self.inner.config.elm.tasks.iter().map(|(name, task)| (name.clone(), json!({
                    "mode": task.mode,
                    "allowed": task.allowed,
                    "max_stage": task.max_stage,
                    "promotion_policy": task.promotion_policy,
                    "rollout_fraction": task.rollout_fraction,
                    "influence_cap": task.influence_cap,
                }))).collect::<serde_json::Map<_, _>>(),
                "budgets": {
                    "max_training_jobs": self.inner.config.elm.budgets.max_training_jobs,
                    "max_training_threads": self.inner.config.elm.budgets.max_training_threads,
                    "max_training_memory_mb": self.inner.config.elm.budgets.max_training_memory_mb,
                    "max_inference_queue": self.inner.config.elm.budgets.max_inference_queue,
                    "max_hidden_units": self.inner.config.elm.budgets.max_hidden_units,
                    "inference_deadline_ms": self.inner.config.elm.budgets.inference_deadline_ms,
                },
                "authority": {
                    "allow_live_influence": self.inner.config.elm.trading.allow_live_influence,
                    "allow_raw_text": self.inner.config.elm.data.allow_raw_text,
                    "allow_cross_tenant_training": self.inner.config.elm.data.allow_cross_tenant_training,
                },
            },
        });
        #[cfg(feature = "elm")]
        if let Some(runtime) = self.inner.elm_runtime.as_ref() {
            status["registry"] = runtime
                .registry
                .as_ref()
                .map(|registry| registry.status_json(principal))
                .unwrap_or(Value::Null);
            status["ready"] = json!(runtime.registry.is_some() && runtime.inference.is_some());
            if let Some(error) = runtime.error.as_ref() {
                status["error"] = json!(error);
            }
        } else {
            status["ready"] = json!(!self.inner.config.elm.enabled());
        }
        #[cfg(not(feature = "elm"))]
        {
            let _ = principal;
            status["ready"] = json!(!self.inner.config.elm.enabled());
            if self.inner.config.elm.enabled() {
                status["error"] = json!(
                    "ELM is configured but this Gail binary was built without the `elm` feature"
                );
            }
        }
        status
    }

    /// Render bounded-cardinality ELM gate state for Grafana and Prometheus.
    /// Model identifiers and tenant data remain in authorised status/log paths.
    fn elm_prometheus_metrics(&self) -> String {
        const TASKS: &[&str] = &[
            "routing_candidate_utility",
            "quant_net_edge",
            "trading_advisory",
            "training_resource_estimate",
            "mirror_priority",
            "aarnn_activity_readout",
        ];
        let mut output = String::from(
            "# HELP gail_elm_task_gate_active Whether a named ELM decision gate is enabled for a task.\n# TYPE gail_elm_task_gate_active gauge\n",
        );
        output.push_str(
            "# HELP gail_elm_gate_process_active Whether a named ELM or Gail authority gate process participates in a task's decision path.\n# TYPE gail_elm_gate_process_active gauge\n",
        );
        output.push_str(
            "# HELP gail_elm_task_influence_cap Maximum effective ELM influence after configured authority caps.\n# TYPE gail_elm_task_influence_cap gauge\n",
        );
        output.push_str(
            "# HELP gail_elm_canary_decisions_remaining Durable canary decision budget remaining for the current task model.\n# TYPE gail_elm_canary_decisions_remaining gauge\n",
        );

        for task_id in TASKS {
            let mode = self.inner.config.elm.effective_mode(task_id);
            let mode_name = match mode {
                crate::elm_config::ElmMode::Off => "off",
                crate::elm_config::ElmMode::Collect => "collect",
                crate::elm_config::ElmMode::Shadow => "shadow",
                crate::elm_config::ElmMode::Auto => "auto",
            };
            let task = self.inner.config.elm.tasks.get(*task_id);
            let stage_ceiling = task.map_or("shadow", |task| match task.max_stage {
                crate::elm_config::ModelStage::Candidate => "candidate",
                crate::elm_config::ModelStage::Trained => "trained",
                crate::elm_config::ModelStage::Evaluated => "evaluated",
                crate::elm_config::ModelStage::Qualified => "qualified",
                crate::elm_config::ModelStage::Shadow => "shadow",
                crate::elm_config::ModelStage::Canary => "canary",
                crate::elm_config::ModelStage::Active => "active",
            });
            let policy = task.and_then(|task| {
                self.inner
                    .config
                    .elm
                    .promotion_policies
                    .get(&task.promotion_policy)
            });
            let (model_stage, model_qualified, inference_ready, canary_remaining) = {
                #[cfg(feature = "elm")]
                {
                    let runtime = self.inner.elm_runtime.as_ref();
                    let registry = runtime.and_then(|runtime| runtime.registry.as_ref());
                    let artifact = registry.and_then(|registry| registry.champion(task_id));
                    let record = artifact
                        .as_ref()
                        .and_then(|artifact| registry?.record(&artifact.metadata.model_id));
                    let stage = record
                        .as_ref()
                        .map_or("none", |record| match &record.stage {
                            crate::elm::LifecycleStage::Candidate => "candidate",
                            crate::elm::LifecycleStage::Trained => "trained",
                            crate::elm::LifecycleStage::Evaluated => "evaluated",
                            crate::elm::LifecycleStage::Qualified => "qualified",
                            crate::elm::LifecycleStage::Shadow => "shadow",
                            crate::elm::LifecycleStage::Canary => "canary",
                            crate::elm::LifecycleStage::Active => "active",
                            crate::elm::LifecycleStage::Rejected => "rejected",
                            crate::elm::LifecycleStage::Quarantined => "quarantined",
                            crate::elm::LifecycleStage::Retired => "retired",
                            crate::elm::LifecycleStage::RolledBack => "rolled_back",
                        });
                    let qualified = artifact.as_ref().is_some_and(|artifact| {
                        !artifact.metadata.fixture_only
                            && record.as_ref().is_some_and(|record| {
                                matches!(
                                    &record.stage,
                                    crate::elm::LifecycleStage::Qualified
                                        | crate::elm::LifecycleStage::Shadow
                                        | crate::elm::LifecycleStage::Canary
                                        | crate::elm::LifecycleStage::Active
                                )
                            })
                    });
                    let remaining = match (artifact.as_ref(), registry, policy) {
                        (Some(artifact), Some(registry), Some(policy))
                            if record.as_ref().is_some_and(|record| {
                                record.stage == crate::elm::LifecycleStage::Canary
                            }) =>
                        {
                            let maximum = policy.canary_max_decisions.unwrap_or(0) as u64;
                            maximum.saturating_sub(
                                registry.canary_decisions(&artifact.metadata.model_id),
                            )
                        }
                        _ => 0,
                    };
                    (
                        stage,
                        qualified,
                        runtime.is_some_and(|runtime| {
                            runtime.registry.is_some() && runtime.inference.is_some()
                        }),
                        remaining,
                    )
                }
                #[cfg(not(feature = "elm"))]
                {
                    ("unsupported", false, false, 0)
                }
            };
            let task_allowed = task.is_some_and(|task| task.allowed);
            let policy_complete = policy.is_some_and(|policy| policy.is_complete());
            let rollout_within_policy = task.is_some_and(|task| {
                task.rollout_fraction > 0.0
                    && policy
                        .and_then(|policy| policy.canary_fraction)
                        .is_some_and(|limit| task.rollout_fraction <= limit)
            });
            let is_trading = matches!(*task_id, "quant_net_edge" | "trading_advisory");
            let live_trading_authority = !is_trading
                || (self.inner.config.trading.live_execution_enabled
                    && self.inner.config.elm.trading.allow_live_influence);
            let configured_cap = task.map_or(0.0, |task| {
                task.influence_cap.min(
                    policy
                        .and_then(|policy| policy.authorised_influence)
                        .unwrap_or(0.0),
                )
            });
            let influence_cap = if is_trading {
                self.inner.config.elm.trading.effective_influence_cap(
                    configured_cap,
                    self.inner.config.trading.live_execution_enabled,
                )
            } else {
                configured_cap
            };
            let gates = [
                ("build_feature_support", cfg!(feature = "elm")),
                ("mode_auto", mode == crate::elm_config::ElmMode::Auto),
                ("task_allowed", task_allowed),
                (
                    "automatic_training",
                    self.inner.config.elm.lifecycle.automatic_training,
                ),
                (
                    "automatic_promotion",
                    self.inner.config.elm.lifecycle.automatic_promotion,
                ),
                ("promotion_policy_complete", policy_complete),
                ("qualified_model_available", model_qualified),
                ("canary_stage", model_stage == "canary"),
                ("active_stage", model_stage == "active"),
                ("inference_ready", inference_ready),
                ("rollout_within_policy", rollout_within_policy),
                ("canary_budget_available", canary_remaining > 0),
                ("influence_authorised", influence_cap > 0.0),
                ("live_trading_authority", live_trading_authority),
            ];
            for (gate, active) in gates {
                output.push_str(&format!(
                    "gail_elm_task_gate_active{{task=\"{task_id}\",gate=\"{gate}\",mode=\"{mode_name}\",model_stage=\"{model_stage}\",stage_ceiling=\"{stage_ceiling}\"}} {}\n",
                    u8::from(active)
                ));
            }
            #[cfg(feature = "elm")]
            for process in crate::elm::gates::active_gate_processes(task_id) {
                output.push_str(&format!(
                    "gail_elm_gate_process_active{{task=\"{task_id}\",process=\"{process}\",mode=\"{mode_name}\",model_stage=\"{model_stage}\",stage_ceiling=\"{stage_ceiling}\"}} 1\n"
                ));
            }
            output.push_str(&format!(
                "gail_elm_task_influence_cap{{task=\"{task_id}\"}} {influence_cap}\n"
            ));
            output.push_str(&format!(
                "gail_elm_canary_decisions_remaining{{task=\"{task_id}\",stage=\"{model_stage}\"}} {canary_remaining}\n"
            ));
        }
        output
    }

    pub(crate) fn elm_models_value(&self, principal: Principal) -> Value {
        self.elm_status_value(principal)
            .get("registry")
            .cloned()
            .unwrap_or(Value::Null)
    }

    /// A model's evaluation report. A report on personal trading data is not
    /// found for anybody but the operator.
    pub(crate) fn elm_evaluation_value(
        &self,
        model_id: &str,
        principal: Principal,
    ) -> Option<Value> {
        #[cfg(feature = "elm")]
        {
            let registry = self.inner.elm_runtime.as_ref()?.registry.as_ref()?;
            registry
                .may_serve(model_id, principal)
                .then(|| registry.evaluation_json(model_id).ok())
                .flatten()
        }
        #[cfg(not(feature = "elm"))]
        {
            let _ = (model_id, principal);
            None
        }
    }

    pub(crate) fn trading_elm_fingerprint(&self) -> Option<String> {
        #[cfg(feature = "elm")]
        {
            let runtime = self.inner.elm_runtime.as_ref()?;
            let registry = runtime.registry.as_ref()?;
            if self.inner.config.trading.live_execution_enabled
                && !self.inner.config.elm.trading.allow_live_influence
            {
                return None;
            }
            let tasks = [
                "routing_candidate_utility",
                "quant_net_edge",
                "trading_advisory",
            ];
            let mut decision_models = Vec::new();
            for task_id in tasks {
                let Some(task) = self.inner.config.elm.tasks.get(task_id) else {
                    continue;
                };
                if !task.allowed
                    || task.max_stage < crate::elm_config::ModelStage::Canary
                    || task.influence_cap <= 0.0
                    || self.inner.config.elm.effective_mode(task_id)
                        != crate::elm_config::ElmMode::Auto
                {
                    continue;
                }
                let Some(artifact) = registry.champion(task_id) else {
                    continue;
                };
                let Some(record) = registry.record(&artifact.metadata.model_id) else {
                    continue;
                };
                if matches!(
                    record.stage,
                    crate::elm::LifecycleStage::Canary | crate::elm::LifecycleStage::Active
                ) && !artifact.metadata.fixture_only
                {
                    let policy = self
                        .inner
                        .config
                        .elm
                        .promotion_policies
                        .get(&task.promotion_policy);
                    let authorised_cap = policy
                        .and_then(|value| value.authorised_influence)
                        .unwrap_or(0.0)
                        .min(task.influence_cap);
                    if self.inner.config.elm.trading.effective_influence_cap(
                        authorised_cap,
                        self.inner.config.trading.live_execution_enabled,
                    ) <= 0.0
                    {
                        continue;
                    }
                    decision_models.push((task_id, artifact.content_sha256.clone(), task, policy));
                }
            }
            if decision_models.is_empty() {
                return None;
            }
            let bytes = serde_json::to_vec(&decision_models).ok()?;
            Some(hex::encode(Sha256::digest(bytes)))
        }
        #[cfg(not(feature = "elm"))]
        {
            None
        }
    }

    #[allow(clippy::too_many_arguments)] // The advisory keeps its data and policy context explicit.
    pub(crate) async fn elm_advisory(
        &self,
        decision_id: &str,
        task_id: &str,
        principal: Principal,
        tenant_scope: &str,
        feature_schema: &crate::elm_config::FeatureSchema,
        feature_values: &[f64],
        feature_timestamp: u64,
        target_unit: &str,
        baseline_decision: Option<&str>,
    ) -> Option<ElmAdvisoryResult> {
        #[cfg(feature = "elm")]
        {
            use crate::elm::{
                gates::{DecisionContext, admit},
                model::TaskKind,
            };
            use std::time::{SystemTime, UNIX_EPOCH};

            let task = self.inner.config.elm.effective_mode(task_id);
            if task == crate::elm_config::ElmMode::Off
                || task == crate::elm_config::ElmMode::Collect
            {
                return None;
            }
            let runtime = self.inner.elm_runtime.as_ref()?;
            let registry = runtime.registry.as_ref()?;
            let executor = runtime.inference.as_ref()?;
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |value| value.as_secs());
            let context = DecisionContext {
                decision_id,
                task_id,
                principal,
                tenant_scope,
                feature_schema,
                feature_values,
                feature_timestamp,
                now,
                remaining_deadline_ms: self.inner.config.elm.budgets.inference_deadline_ms,
                baseline_decision,
                hard_policy_eligible: true,
                resource_available: true,
                rollout_bucket: u64::from_le_bytes(
                    sha2::Sha256::digest(decision_id.as_bytes())[..8]
                        .try_into()
                        .unwrap_or([0; 8]),
                ),
            };
            let gated = admit(&self.inner.config.elm, registry, &context);
            let is_trading_task = matches!(task_id, "quant_net_edge" | "trading_advisory");
            let influence_cap = if is_trading_task {
                self.inner.config.elm.trading.effective_influence_cap(
                    gated.influence_cap,
                    self.inner.config.trading.live_execution_enabled,
                )
            } else {
                gated.influence_cap
            };
            let Some(artifact) = gated.artifact else {
                tracing::info!(
                    decision_id,
                    task = task_id,
                    mode = ?gated.mode,
                    outcome = "baseline_selected",
                    reason = ?gated.reason,
                    model_stage = "unavailable",
                    active_gate_processes = ?crate::elm::gates::active_gate_processes(task_id),
                    model_called = false,
                    "ELM advisory gate retained Gail's existing decision path"
                );
                return Some(ElmAdvisoryResult {
                    task_id: task_id.into(),
                    model_digest: None,
                    proposal: None,
                    uncertainty: None,
                    applied: false,
                    influence_cap: 0.0,
                    reason: Some(format!(
                        "{:?}",
                        gated
                            .reason
                            .unwrap_or(crate::elm::gates::GateReason::QualifiedModelUnavailable)
                    )),
                    elapsed_ms: 0.0,
                });
            };
            if artifact.task_kind != TaskKind::Regression
                || artifact.metadata.target_units.first().map(String::as_str) != Some(target_unit)
            {
                return Some(ElmAdvisoryResult {
                    task_id: task_id.into(),
                    model_digest: Some(artifact.content_sha256.clone()),
                    proposal: None,
                    uncertainty: None,
                    applied: false,
                    influence_cap: 0.0,
                    reason: Some("target_semantics_mismatch".into()),
                    elapsed_ms: 0.0,
                });
            }
            if !self.claim_elm_canary_decision(registry, &artifact).await {
                return Some(ElmAdvisoryResult {
                    task_id: task_id.into(),
                    model_digest: Some(artifact.content_sha256.clone()),
                    proposal: None,
                    uncertainty: None,
                    applied: false,
                    influence_cap: 0.0,
                    reason: Some("canary_budget_exhausted".into()),
                    elapsed_ms: 0.0,
                });
            }
            let started = std::time::Instant::now();
            let model_stage = registry
                .record(&artifact.metadata.model_id)
                .map(|record| record.stage);
            let result = executor
                .predict(
                    artifact.clone(),
                    feature_values.to_vec(),
                    Duration::from_millis(self.inner.config.elm.budgets.inference_deadline_ms),
                )
                .await;
            match result {
                Ok(prediction) => {
                    let proposal = prediction.values.first().copied();
                    let uncertainty = artifact
                        .calibration
                        .as_ref()
                        .and_then(|item| item.residual_radius);
                    let numerically_valid = proposal.is_some_and(f64::is_finite)
                        && uncertainty.is_some_and(f64::is_finite);
                    self.record_elm_inference_result(
                        task_id,
                        &artifact.content_sha256,
                        numerically_valid,
                        true,
                    )
                    .await;
                    let applied = !gated.shadow
                        && influence_cap > 0.0
                        && gated.mode == crate::elm_config::ElmMode::Auto;
                    let reason = if proposal.is_none_or(|value| !value.is_finite()) {
                        Some("invalid_prediction".into())
                    } else if uncertainty.is_none_or(|value| !value.is_finite()) {
                        Some("uncertainty_unavailable".into())
                    } else if is_trading_task && gated.influence_cap > 0.0 && influence_cap == 0.0 {
                        Some("trading_influence_disabled".into())
                    } else if !applied {
                        Some("shadow_or_stage_ceiling".into())
                    } else {
                        None
                    };
                    tracing::info!(decision_id, task = task_id, mode = ?gated.mode, outcome = if applied && reason.is_none() { "applied" } else { "shadowed" }, reason = ?reason, model_stage = ?model_stage, active_gate_processes = ?crate::elm::gates::active_gate_processes(task_id), model_digest = %artifact.content_sha256, model_called = true, influence_cap = if applied && reason.is_none() { influence_cap } else { 0.0 }, elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0, "ELM advisory decision");
                    Some(ElmAdvisoryResult {
                        task_id: task_id.into(),
                        model_digest: Some(artifact.content_sha256.clone()),
                        proposal,
                        uncertainty,
                        applied: applied && reason.is_none(),
                        influence_cap: if applied && reason.is_none() {
                            influence_cap
                        } else {
                            0.0
                        },
                        reason,
                        elapsed_ms: started.elapsed().as_secs_f64() * 1_000.0,
                    })
                }
                Err(error) => {
                    self.record_elm_inference_result(
                        task_id,
                        &artifact.content_sha256,
                        false,
                        !matches!(error, crate::elm::ElmError::QueueFull),
                    )
                    .await;
                    Some(ElmAdvisoryResult {
                        task_id: task_id.into(),
                        model_digest: Some(artifact.content_sha256.clone()),
                        proposal: None,
                        uncertainty: None,
                        applied: false,
                        influence_cap: 0.0,
                        reason: Some(format!("inference_error:{error}")),
                        elapsed_ms: started.elapsed().as_secs_f64() * 1_000.0,
                    })
                }
            }
        }
        #[cfg(not(feature = "elm"))]
        {
            let _ = (
                decision_id,
                task_id,
                principal,
                tenant_scope,
                feature_schema,
                feature_values,
                feature_timestamp,
                target_unit,
                baseline_decision,
            );
            None
        }
    }

    #[cfg(feature = "elm")]
    async fn claim_elm_canary_decision(
        &self,
        registry: &Arc<crate::elm::ModelRegistry>,
        artifact: &crate::elm::ElmArtifact,
    ) -> bool {
        let Some(record) = registry.record(&artifact.metadata.model_id) else {
            return false;
        };
        if record.stage != crate::elm::LifecycleStage::Canary {
            return true;
        }
        let maximum = self
            .inner
            .config
            .elm
            .tasks
            .get(&record.task_id)
            .and_then(|task| {
                self.inner
                    .config
                    .elm
                    .promotion_policies
                    .get(&task.promotion_policy)
            })
            .and_then(|policy| policy.canary_max_decisions)
            .and_then(|value| u64::try_from(value).ok())
            .unwrap_or(0);
        let model_id = artifact.metadata.model_id.clone();
        let registry = registry.clone();
        match tokio::task::spawn_blocking(move || {
            registry.claim_canary_decision(&model_id, maximum)
        })
        .await
        {
            Ok(Ok(claimed)) => claimed,
            Ok(Err(error)) => {
                warn!(model_id = %artifact.metadata.model_id, error = %error, "could not persist ELM canary decision claim");
                false
            }
            Err(error) => {
                warn!(model_id = %artifact.metadata.model_id, error = %error, "ELM canary decision claim task failed");
                false
            }
        }
    }

    #[cfg(feature = "elm")]
    async fn record_elm_inference_result(
        &self,
        task_id: &str,
        model_digest: &str,
        valid_result: bool,
        count_failure: bool,
    ) {
        let Some(runtime) = self.inner.elm_runtime.as_ref() else {
            return;
        };
        if valid_result {
            runtime.inference_failures.lock().await.remove(task_id);
            return;
        }
        if !count_failure || !self.inner.config.elm.lifecycle.automatic_rollback {
            return;
        }
        let should_rollback = {
            let mut failures = runtime.inference_failures.lock().await;
            let count = failures.entry(task_id.to_string()).or_default();
            *count = count.saturating_add(1);
            if *count >= 3 {
                *count = 0;
                true
            } else {
                false
            }
        };
        if !should_rollback {
            return;
        }
        let Some(registry) = runtime.registry.as_ref().cloned() else {
            return;
        };
        let task = task_id.to_string();
        let digest = model_digest.to_string();
        let idempotency_key = format!("inference-failure:{task}:{digest}");
        tokio::task::spawn_blocking(move || {
            let Some(champion) = registry.champion(&task) else {
                return;
            };
            if champion.content_sha256 != digest {
                return;
            }
            let Some(record) = registry.record(&champion.metadata.model_id) else {
                return;
            };
            if !matches!(
                record.stage,
                crate::elm::LifecycleStage::Active | crate::elm::LifecycleStage::Canary
            ) {
                return;
            }
            match registry.rollback_champion(
                &task,
                &idempotency_key,
                registry.revision(),
                "three consecutive bounded inference failures",
            ) {
                Ok(event) => tracing::error!(
                    task = %event.task_id,
                    model_id = %event.rolled_back_model_id,
                    fallback_model_id = ?event.fallback_model_id,
                    "automatically rolled back an ELM after repeated inference failures"
                ),
                Err(error) => {
                    tracing::warn!(task = %task, error = %error, "automatic ELM rollback did not commit")
                }
            }
        });
    }

    pub fn model_credential_vault(&self) -> Option<Arc<ModelCredentialVault>> {
        self.inner.model_credential_vault.clone()
    }

    fn aarnn_bridge(&self) -> Option<&AarnnMirrorClient> {
        self.inner.aarnn_bridge.as_ref()
    }

    /// Queue a speech (audio spikes + text) mirror into AARNN without blocking
    /// the caller. Returns false when the AARNN bridge is not configured.
    pub fn mirror_speech_background(&self, pair: crate::aarnn_bridge::SpeechMirrorPair) -> bool {
        let Some(bridge) = self.aarnn_bridge().cloned() else {
            return false;
        };
        static INFLIGHT: once_cell::sync::Lazy<std::sync::Arc<tokio::sync::Semaphore>> =
            once_cell::sync::Lazy::new(|| std::sync::Arc::new(tokio::sync::Semaphore::new(8)));
        // Bounded: if 8 speech mirrors are already in flight, drop rather than queue unboundedly.
        let Ok(permit) = INFLIGHT.clone().try_acquire_owned() else {
            tracing::warn!(pair_id = %pair.pair_id, "speech mirror dropped: AARNN mirror backlog full");
            return false;
        };
        tokio::spawn(async move {
            let _permit = permit;
            let trace = bridge.mirror_speech(pair).await;
            if let Some(error) = trace.error {
                tracing::warn!(error = %error, "speech mirror to AARNN failed");
            }
        });
        true
    }

    fn llm_ledger(&self) -> Option<&LlmLedger> {
        self.inner.llm_ledger.as_ref()
    }

    fn nmc_telemetry(&self) -> Option<&NmcTelemetryClient> {
        self.inner.nmc_telemetry.as_ref()
    }

    fn audit_logging(&self) -> &AuditLoggingConfig {
        &self.inner.config.audit_logging
    }

    fn audit_max_chars(&self) -> usize {
        self.audit_logging().max_chars.max(1)
    }

    /// Admit or refuse a caller-supplied `base_url` (GAIL-G01).
    ///
    /// Returns the endpoint to use (`None` when the caller named none). Any
    /// other endpoint is a 400 error, raised before any outbound request.
    /// See [`crate::request_endpoints`].
    fn admit_request_endpoint(&self, base_url: Option<&str>) -> Result<Option<String>> {
        self.inner.request_endpoints.admit(base_url)
    }

    /// True when `base_url` was named by a caller and is not a configured
    /// endpoint for `provider_type`, so adapters must not attach server-held
    /// credentials to it.
    fn is_caller_endpoint(&self, provider_type: &str, base_url: Option<&str>) -> bool {
        !self
            .inner
            .request_endpoints
            .server_credentials_allowed(provider_type, base_url)
    }

    /// Resolve a direct request back to its configured profile when possible.
    /// This reuses host budgets, endpoint identity, context limits and telemetry
    /// metadata instead of silently discarding them at the direct API boundary.
    ///
    /// The request's `base_url` is admitted first. When it is not a
    /// configured endpoint for the requested provider type, the profile
    /// carries only the caller's credentials and is marked
    /// `caller_endpoint`, so the adapter never falls back to environment
    /// keys.
    fn direct_provider_profile(
        &self,
        request: &ProviderCompletionRequest,
    ) -> Result<ProviderProfile> {
        let admitted_base = self.admit_request_endpoint(request.base_url.as_deref())?;
        let caller_endpoint =
            self.is_caller_endpoint(request.provider.as_str(), admitted_base.as_deref());
        let requested_provider = normalize_provider_type(&request.provider);
        let requested_model = request.model.as_deref().unwrap_or_default().trim();
        let requested_base = admitted_base.as_deref().unwrap_or_default().trim();
        let configured = if caller_endpoint {
            None
        } else {
            self.inner.config.providers.iter().find(|profile| {
                let configured_base = profile.base_url.as_deref().unwrap_or_default().trim();
                normalize_provider_type(&profile.provider_type) == requested_provider
                    && profile.model.as_deref().unwrap_or_default().trim() == requested_model
                    && (configured_base == requested_base
                        || (!requested_base.is_empty()
                            && !configured_base.is_empty()
                            && same_endpoint(configured_base, requested_base)))
            })
        };
        let mut profile = configured.cloned().unwrap_or_default();
        profile.name = if profile.name.trim().is_empty() {
            request.provider.clone()
        } else {
            profile.name
        };
        profile.provider_type = request.provider.clone();
        profile.model = request.model.clone().or(profile.model);
        profile.api_key = request.api_key.clone().or(profile.api_key);
        profile.access_token = request.access_token.clone().or(profile.access_token);
        profile.base_url = admitted_base.or(profile.base_url);
        profile.caller_endpoint = caller_endpoint;
        // Keep the configured source when the request names a configured
        // endpoint.  Direct callers (notably trading) still need the trained
        // model admission/readiness policy; replacing this with
        // `request_direct` made a stale replica indistinguishable from a
        // normal provider at this boundary.
        if profile.source.is_none() {
            profile.source = Some("request_direct".to_string());
        }
        Ok(profile)
    }

    /// Whether `profile` may serve `workload_class`. The profile's own
    /// `workloads` decide when set. Otherwise a configured profile on the
    /// same endpoint that restricts its workloads applies, so naming a
    /// restricted endpoint by URL cannot bypass its allow-list.
    fn profile_allows_workload(
        &self,
        profile: &ProviderProfile,
        workload_class: WorkloadClass,
    ) -> bool {
        self.workload_restriction(profile, workload_class).is_none()
    }

    /// The profile whose `workloads` allow-list keeps `profile` from serving
    /// `workload_class`: `profile` itself, or the configured profile on its
    /// endpoint. `None` when the class is allowed.
    fn workload_restriction(
        &self,
        profile: &ProviderProfile,
        workload_class: WorkloadClass,
    ) -> Option<ProviderProfile> {
        if profile.workloads.is_some() {
            return (!profile.allows_workload(workload_class.label())).then(|| profile.clone());
        }
        self.endpoint_workload_restriction(
            profile.base_url.as_deref().unwrap_or_default(),
            workload_class,
        )
    }

    /// Refuse a request that names `profile` itself (by profile name, not
    /// provider type) when the profile's `workloads` exclude the request's
    /// workload class, instead of rerouting it to another endpoint.
    pub(crate) fn check_named_provider_workload(
        &self,
        request: &CompletionRequest,
        profile: &ProviderProfile,
    ) -> Result<()> {
        let prompt_text = flatten_prompt_text(&request.messages, request.system.as_deref());
        let workload_class = completion_workload_class(request, prompt_text.as_str());
        match self.workload_restriction(profile, workload_class) {
            Some(restriction) => Err(workload_excluded_error(&restriction, workload_class)),
            None => Ok(()),
        }
    }

    /// What Gail uses natively on `profile` for a request in
    /// `workload_class`: native tools only for the classes in
    /// `native_tools_workloads` (the provider's, else the orchestration
    /// default, which leaves out trading); never native `json_schema` or
    /// thinking for trading.
    fn workload_capabilities(
        &self,
        profile: &ProviderProfile,
        workload_class: WorkloadClass,
    ) -> crate::agentic::ProviderCapabilities {
        let mut capabilities = crate::agentic::provider_capabilities(profile);
        let label = workload_class.label();
        capabilities.native_tools &= profile
            .native_tools_workloads
            .as_ref()
            .unwrap_or(&self.inner.config.orchestration.native_tools_workloads)
            .iter()
            .any(|item| item.trim().eq_ignore_ascii_case(label));
        if workload_class == WorkloadClass::Trading {
            capabilities.json_schema = false;
            capabilities.thinking = false;
        }
        capabilities
    }

    /// [`Self::workload_capabilities`] for a workload label
    /// (`interactive`, `solver` or `trading`).
    pub(crate) fn workload_capabilities_for(
        &self,
        profile: &ProviderProfile,
        workload: &str,
    ) -> Option<crate::agentic::ProviderCapabilities> {
        [
            WorkloadClass::Interactive,
            WorkloadClass::Solver,
            WorkloadClass::Trading,
        ]
        .into_iter()
        .find(|class| class.label() == workload)
        .map(|class| self.workload_capabilities(profile, class))
    }

    /// The workload classes `profile` may serve, as configuration labels.
    pub(crate) fn profile_workload_labels(&self, profile: &ProviderProfile) -> Vec<&'static str> {
        [
            WorkloadClass::Interactive,
            WorkloadClass::Solver,
            WorkloadClass::Trading,
        ]
        .into_iter()
        .filter(|class| self.profile_allows_workload(profile, *class))
        .map(WorkloadClass::label)
        .collect()
    }

    /// The configured profile, if any, whose `workloads` allow-list excludes
    /// `workload_class` on the endpoint `base_url`.
    fn endpoint_workload_restriction(
        &self,
        base_url: &str,
        workload_class: WorkloadClass,
    ) -> Option<ProviderProfile> {
        let base_url = base_url.trim();
        if base_url.is_empty() {
            return None;
        }
        self.inner
            .config
            .providers
            .iter()
            .filter(|profile| !profile.allows_workload(workload_class.label()))
            .find(|profile| {
                profile
                    .base_url
                    .as_deref()
                    .is_some_and(|configured| same_endpoint(configured, base_url))
            })
            .cloned()
    }

    pub(crate) async fn trained_candidate_is_admitted(&self, profile: &ProviderProfile) -> bool {
        if !is_trained_llamacpp_profile(profile) {
            return true;
        }
        if !self.inner.config.comparative_validation.enabled {
            return true;
        }
        let Some(dsn) = self.inner.postgres_dsn.as_deref() else {
            return false;
        };
        let Some(model_version) = active_snapshot_id_for_routing(&self.inner.config) else {
            return false;
        };
        let Some(endpoint) = profile.base_url.as_deref() else {
            return false;
        };
        let Some(model) = profile.model.as_deref() else {
            return false;
        };
        match admitted_for_model(
            dsn,
            model_version.as_str(),
            self.inner
                .config
                .comparative_validation
                .admission_ttl_seconds,
        )
        .await
        {
            Ok(admissions) => admissions.iter().any(|admission| {
                admission.kind == "trained"
                    && admission_model_matches(admission.model.as_str(), model)
                    && admission_endpoint_matches(admission.endpoint.as_str(), endpoint)
            }),
            Err(error) => {
                tracing::debug!(error = %error, "direct trained-provider admission lookup failed");
                false
            }
        }
    }

    /// The context window Gail budgets prompts against for `profile`: the
    /// configured `context_window_tokens`, else the local default for local
    /// endpoints, else `None` (provider-managed).
    pub(crate) fn effective_context_window_tokens(
        &self,
        profile: &ProviderProfile,
    ) -> Option<usize> {
        profile.context_window_tokens.or_else(|| {
            profile_uses_local_context_default(profile).then(|| {
                let configured = self
                    .inner
                    .config
                    .orchestration
                    .default_local_context_window_tokens as u64;
                let explicit = env_int_any(
                    &[
                        "GAIL_LOCAL_CONTEXT_WINDOW_TOKENS",
                        "GAIL_OLLAMA_CONTEXT_WINDOW_TOKENS",
                        "GAIL_OLLAMA_NUM_CTX",
                    ],
                    configured,
                );
                if explicit == 0 {
                    configured as usize
                } else {
                    explicit as usize
                }
            })
        })
    }

    /// Apply the provider-specific prompt budget before queueing network work.
    fn prepare_provider_request(
        &self,
        profile: &ProviderProfile,
        request: &mut ProviderCompletionRequest,
    ) -> Option<PromptCompactionReport> {
        if !env_bool_any(
            &["GAIL_PROMPT_COMPACTION_ENABLED"],
            self.inner.config.orchestration.prompt_compaction_enabled,
        ) {
            return None;
        }
        let context_window_tokens = self.effective_context_window_tokens(profile)?;
        let chars_per_token = env_int_any(
            &["GAIL_PROMPT_CHARS_PER_TOKEN"],
            self.inner.config.orchestration.prompt_chars_per_token as u64,
        ) as usize;
        let safety_margin_tokens = env_int_any(
            &["GAIL_PROMPT_SAFETY_MARGIN_TOKENS"],
            self.inner.config.orchestration.prompt_safety_margin_tokens as u64,
        ) as usize;
        let report = compact_provider_request(
            request,
            context_window_tokens,
            chars_per_token,
            safety_margin_tokens,
        );
        if let Some(report) = report.as_ref() {
            tracing::warn!(
                provider = %profile.provider_type,
                model = %profile.model.as_deref().unwrap_or("default"),
                context_window_tokens = report.context_window_tokens,
                input_budget_tokens = report.input_budget_tokens,
                estimated_tokens_before = report.estimated_tokens_before,
                estimated_tokens_after = report.estimated_tokens_after,
                omitted_messages = report.omitted_messages,
                omitted_chars = report.omitted_chars,
                "compacted oversized provider prompt before dispatch"
            );
        }
        report
    }

    /// Reuse Gail's live health/load/latency ranker for direct consumers such
    /// as trading, which otherwise select a configured endpoint statically.
    pub(crate) async fn provider_runtime_routing_score(
        &self,
        profile: ProviderProfile,
        workflow: &str,
        role: &str,
    ) -> (ProviderProfile, f64, bool) {
        let candidate = ProviderCandidate::from_profile(profile.clone());
        let mut tags = workflow_tags(workflow, role, "");
        tags.insert(normalize_key(workflow, "general"));
        let ranked = self
            .rank_candidate(
                candidate,
                Uuid::new_v4().to_string().as_str(),
                "unknown",
                workflow,
                workflow,
                role,
                None,
                &tags,
            )
            .await;
        (profile, ranked.score, ranked.health_ok)
    }

    fn truncate_audit_text(&self, value: &str) -> String {
        value.chars().take(self.audit_max_chars()).collect()
    }

    fn optional_audit_text(&self, value: Option<&str>) -> Option<String> {
        if crate::business_context::learning_suppressed() {
            return None;
        }
        value
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| self.truncate_audit_text(item))
    }

    fn json_for_audit<T: Serialize>(&self, value: &T) -> String {
        if crate::business_context::learning_suppressed() {
            return "<content capture disabled>".into();
        }
        match serde_json::to_string(value) {
            Ok(serialized) => self.truncate_audit_text(serialized.as_str()),
            Err(error) => self.truncate_audit_text(format!("<<serialize-error:{error}>>").as_str()),
        }
    }

    fn log_llm_audit_record(&self, record: &LlmLedgerRecord) {
        let audit = self.audit_logging();
        if !audit.enabled {
            return;
        }
        let prompt_text = if audit.log_llm_prompts && audit.store_llm_content {
            self.optional_audit_text(Some(record.prompt_text.as_str()))
        } else {
            None
        };
        let response_text = if audit.log_llm_responses && audit.store_llm_content {
            self.optional_audit_text(record.response_text.as_deref())
        } else {
            None
        };
        let system_prompt = if audit.log_llm_prompts && audit.store_llm_content {
            self.optional_audit_text(record.system_prompt.as_deref())
        } else {
            None
        };
        info!(
            audit_stream = "llm",
            request_id = %record.request_id,
            conversation_id = %record.conversation_id,
            workflow = %record.workflow,
            role = %record.role,
            status = %record.status,
            request_category = ?record.request_category,
            provider_requested = ?record.provider_requested,
            model_requested = ?record.model_requested,
            provider_resolved = ?record.provider_resolved,
            model_resolved = ?record.model_resolved,
            latency_ms = ?record.latency_ms,
            error_text = ?record.error_text,
            system_prompt = ?system_prompt,
            prompt_text = ?prompt_text,
            response_text = ?response_text,
            "GAIL_AUDIT_LLM_INTERACTION"
        );
    }

    fn log_aer_encode_audit(
        &self,
        ts_us: u64,
        base_addr: u32,
        request_events: Option<&[aer::AerEvent]>,
        request_spikes: Option<&[u8]>,
        encoded_events: &[aer::AerEvent],
        payload_hex: &str,
    ) {
        let audit = self.audit_logging();
        if !(audit.enabled && audit.log_aer_payloads) {
            return;
        }
        let request_events_json = request_events.map(|items| self.json_for_audit(&items));
        let request_spikes_json = request_spikes.map(|items| self.json_for_audit(&items));
        let encoded_events_json = self.json_for_audit(&encoded_events);
        info!(
            audit_stream = "aer",
            direction = "encode",
            ts_us,
            base_addr,
            request_events = ?request_events_json,
            request_spikes = ?request_spikes_json,
            encoded_events = %encoded_events_json,
            payload_hex = %self.truncate_audit_text(payload_hex),
            payload_bytes = payload_hex.len() / 2,
            event_count = encoded_events.len(),
            "GAIL_AUDIT_AER_ENCODE"
        );
    }

    fn log_aer_decode_audit(
        &self,
        payload_hex: &str,
        base_addr: Option<u32>,
        length: Option<usize>,
        events: &[aer::AerEvent],
        spikes: &[u8],
    ) {
        let audit = self.audit_logging();
        if !(audit.enabled && audit.log_aer_payloads) {
            return;
        }
        let events_json = self.json_for_audit(&events);
        let spikes_json = self.json_for_audit(&spikes);
        info!(
            audit_stream = "aer",
            direction = "decode",
            payload_hex = %self.truncate_audit_text(payload_hex),
            payload_bytes = payload_hex.len() / 2,
            base_addr = ?base_addr,
            length = ?length,
            events = %events_json,
            spikes = %spikes_json,
            event_count = events.len(),
            active_spikes = spikes.iter().filter(|value| **value > 0).count(),
            "GAIL_AUDIT_AER_DECODE"
        );
    }

    pub fn trading_bridge(&self) -> Option<&TradingBridge> {
        self.inner.trading_bridge.as_ref()
    }

    pub fn model_rotation(
        &self,
    ) -> Option<&Arc<crate::model_rotation::runtime::ModelRotationRuntime>> {
        self.inner.model_rotation.as_ref()
    }

    /// Planned advisor maintenance windows of this process.
    pub fn advisor_maintenance(&self) -> &crate::advisor_maintenance::AdvisorMaintenance {
        &self.inner.advisor_maintenance
    }

    /// Requests in flight to `profile` and requests waiting for its capacity.
    pub(crate) async fn profile_load(&self, profile: &ProviderProfile) -> (usize, usize) {
        let candidate_id = ProviderCandidate::from_profile(profile.clone()).candidate_id();
        let tracker = self.inner.load_tracker.lock().await;
        (
            tracker
                .candidate_in_flight
                .get(&candidate_id)
                .copied()
                .unwrap_or(0),
            tracker
                .candidate_waiting
                .get(&candidate_id)
                .copied()
                .unwrap_or(0),
        )
    }

    /// Requests Gail has in flight or waiting on a configured profile's
    /// endpoint (the model-rotation quiet gate).
    pub async fn profile_in_flight(&self, profile: &ProviderProfile) -> usize {
        let candidate_id = ProviderCandidate::from_profile(profile.clone()).candidate_id();
        let tracker = self.inner.load_tracker.lock().await;
        tracker
            .candidate_in_flight
            .get(&candidate_id)
            .copied()
            .unwrap_or(0)
            + tracker
                .candidate_waiting
                .get(&candidate_id)
                .copied()
                .unwrap_or(0)
    }

    pub fn authorize(&self, headers: &HeaderMap, required_scope: &str) -> Result<AuthContext> {
        let Some(token_config) = self.matching_token(headers, required_scope) else {
            return Err(GailError::unauthorized());
        };
        Ok(AuthContext {
            client_id: Some(token_config.client_id.clone()),
        })
    }

    /// Like [`Self::authorize`], but only a token that lists `required_scope`
    /// itself: an unscoped token or a `*` wildcard does not qualify (for
    /// writes that act for one host, such as model-rotation reports).
    pub fn authorize_explicit(
        &self,
        headers: &HeaderMap,
        required_scope: &str,
    ) -> Result<AuthContext> {
        let token = headers
            .get(AUTHORIZATION)
            .and_then(|header| header.to_str().ok())
            .and_then(|header| header.strip_prefix("Bearer "))
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .ok_or_else(GailError::unauthorized)?;
        let config = self
            .inner
            .config
            .security
            .api_tokens
            .iter()
            .find(|config| {
                crate::advisor_maintenance::token_matches(&config.token, token)
                    && config
                        .scopes
                        .iter()
                        .any(|scope| scope.eq_ignore_ascii_case(required_scope))
            })
            .ok_or_else(GailError::unauthorized)?;
        Ok(AuthContext {
            client_id: Some(config.client_id.clone()),
        })
    }

    pub fn can_access_health_unauthenticated(&self) -> bool {
        self.inner.config.security.allow_unauthenticated_health
    }

    pub fn can_access_metrics_unauthenticated(&self) -> bool {
        self.inner.config.security.allow_unauthenticated_metrics
    }

    pub async fn health(&self) -> HealthResponse {
        HealthResponse {
            ok: true,
            service: "gail".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            build: crate::build_info::current(),
        }
    }

    /// Return application readiness without allowing slow provider probes to
    /// make the Kubernetes Service flap. The first request after startup
    /// performs a real provider probe. Once a result exists, callers receive
    /// the bounded snapshot immediately; expiry starts one background refresh
    /// and callers continue to receive the last result until that refresh
    /// completes. Concurrent cold-start callers coalesce behind one probe.
    pub async fn readiness(&self) -> ReadinessResponse {
        let ttl = readiness_cache_ttl();
        loop {
            let mut state = self.inner.readiness_cache.state.lock().await;
            if let Some(cached) = state.value.as_ref() {
                let response = cached.response.clone();
                if cached.refreshed_at.elapsed() < ttl {
                    return response;
                }

                if !state.refresh_in_progress {
                    state.refresh_in_progress = true;
                    let service = self.clone();
                    tokio::spawn(async move {
                        let _ = service.refresh_readiness().await;
                    });
                }
                return response;
            }

            if state.refresh_in_progress {
                // Register before releasing the mutex so a completion cannot
                // notify between the state check and waiter registration.
                let notified = self.inner.readiness_cache.refresh_finished.notified();
                drop(state);
                notified.await;
                continue;
            }

            state.refresh_in_progress = true;
            drop(state);
            return self.refresh_readiness().await;
        }
    }

    async fn refresh_readiness(&self) -> ReadinessResponse {
        let providers = self.provider_summaries(true).await;
        let providers_checked = providers.len();
        let providers_ready = providers
            .iter()
            .filter(|provider| provider["health"]["ok"].as_bool() == Some(true))
            .count();
        let ready =
            self.inner.config.orchestration.enabled && providers_checked > 0 && providers_ready > 0;
        let reason = if !self.inner.config.orchestration.enabled {
            "orchestration_disabled".to_string()
        } else if providers_checked == 0 {
            "no_configured_providers".to_string()
        } else if providers_ready == 0 {
            "no_application_ready_providers".to_string()
        } else {
            "application_ready".to_string()
        };
        let response = ReadinessResponse {
            ready,
            service: "gail".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            build: crate::build_info::current(),
            providers_checked,
            providers_ready,
            reason,
        };

        let mut state = self.inner.readiness_cache.state.lock().await;
        state.value = Some(CachedReadiness {
            response: response.clone(),
            refreshed_at: Instant::now(),
        });
        state.refresh_in_progress = false;
        drop(state);
        self.inner.readiness_cache.refresh_finished.notify_waiters();
        response
    }

    pub async fn provider_prometheus_metrics(&self) -> String {
        let mut rendered = self.inner.metrics.prometheus_metrics().await;
        rendered.push_str(&crate::aarnn_bridge::AarnnMirrorClient::evaluation_prometheus_metrics());
        rendered.push_str(&self.elm_prometheus_metrics());
        rendered
    }

    pub async fn direct_complete(
        &self,
        mut request: ProviderCompletionRequest,
    ) -> Result<CompletionResponse> {
        // Refuse a caller endpoint before governance, accounting or any
        // outbound request (GAIL-G01).
        request.base_url = self.admit_request_endpoint(request.base_url.as_deref())?;
        // An endpoint in a planned maintenance window is expected-absent:
        // refuse at once, before accounting, so no timeout is waited on and
        // nothing counts against it.
        if let Ok(profile) = self.direct_provider_profile(&request)
            && let Some(excluded) = self
                .inner
                .advisor_maintenance
                .exclusion_for_profile(&profile)
        {
            return Err(GailError::upstream(
                profile.provider_type.as_str(),
                Some(StatusCode::SERVICE_UNAVAILABLE),
                excluded.message(),
            ));
        }
        // Trading advisors and other direct callers preempt teacher work
        // exactly like orchestrated completions (`crate::teacher_gateway`).
        let _live_request = (!crate::teacher_gateway::is_teacher_traffic())
            .then(|| self.inner.teacher_gate.begin_live());
        if !self.governance().checks_completion() {
            return self.direct_complete_unguarded(request).await;
        }
        let source = request.source.clone();
        self.governance()
            .completion(
                serde_json::to_value(&request)?,
                source.as_deref(),
                self.direct_complete_unguarded(request),
            )
            .await
    }

    async fn direct_complete_unguarded(
        &self,
        request: ProviderCompletionRequest,
    ) -> Result<CompletionResponse> {
        // Teacher calls (`crate::teacher_gateway`) are not user traffic: no
        // request-flow or response-time accounting.
        if crate::teacher_gateway::is_teacher_traffic() {
            return self.direct_complete_inner(request).await;
        }
        // Owns the received/in-progress accounting: a caller that drops this
        // future (advisor straggler abort, client disconnect) is recorded as
        // cancelled instead of staying "in progress" forever.
        let request_flow = self.inner.metrics.begin_request().await;
        let api_source = request
            .source
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        let prompt_tokens_estimate =
            estimate_request_prompt_tokens(&request.messages, request.system.as_deref());
        let processing_time_estimate_ms =
            self.inner.metrics.ai_response_time_estimate_ms("all").await;
        let started = Instant::now();
        let result = self.direct_complete_inner(request).await;
        let terminal_ok = result.as_ref().is_ok_and(completion_metric_success);
        let timed_out = result
            .as_ref()
            .err()
            .map(|error| error.to_string().to_ascii_lowercase().contains("timeout"))
            .unwrap_or(false);
        let _ = request_flow.finish(terminal_ok, timed_out).await;
        let source = result
            .as_ref()
            .map(completion_metric_source)
            .unwrap_or("llm");
        let _ = self
            .inner
            .metrics
            .record_ai_response_time_with_prompt(
                source,
                started.elapsed().as_millis() as u64,
                terminal_ok,
                Some(prompt_tokens_estimate),
            )
            .await;
        let _ = self
            .inner
            .metrics
            .record_api_source_response_time(
                api_source.as_str(),
                started.elapsed().as_millis() as u64,
                terminal_ok,
                Some(prompt_tokens_estimate),
            )
            .await;
        result.map(|mut response| {
            response.processing_time_estimate_ms = processing_time_estimate_ms;
            response
        })
    }

    async fn direct_complete_inner(
        &self,
        request: ProviderCompletionRequest,
    ) -> Result<CompletionResponse> {
        let mut effective_request = request.clone();
        if effective_request.workflow.is_none() {
            effective_request.workflow = Some("direct".to_string());
        }
        if effective_request.role.is_none() {
            effective_request.role = Some("assistant".to_string());
        }
        // Classify from the actual prompt before taking a workload permit. A
        // number of OpenAI-compatible callers use the generic direct/assistant
        // route even for long research or solver work; classifying only from
        // workflow/role would incorrectly consume interactive capacity.
        let prompt_text = flatten_prompt_text(
            &effective_request.messages,
            effective_request.system.as_deref(),
        );
        let workload_class = classify_workload_with_context(
            effective_request.workflow.as_deref().unwrap_or("direct"),
            effective_request.role.as_deref().unwrap_or("assistant"),
            effective_request.request_category.as_deref(),
            effective_request.request_profile.as_deref(),
            effective_request.source.as_deref(),
            Some(prompt_text.as_str()),
        );
        if effective_request.min_model_size_b.is_none() {
            effective_request.min_model_size_b = self.model_floor_b(workload_class);
        }
        if effective_request.strict_no_downgrade.is_none() {
            effective_request.strict_no_downgrade = Some(self.strict_no_downgrade());
        }
        let request_id = Uuid::new_v4().to_string();
        info!(request_id = %request_id, workflow = ?effective_request.workflow, role = ?effective_request.role, request_category = ?effective_request.request_category, source = ?effective_request.source, lifecycle = "received", "GAIL_ORCHESTRATION_LIFECYCLE");
        info!(request_id = %request_id, lifecycle = "queued", "GAIL_ORCHESTRATION_LIFECYCLE");
        let profile = self.direct_provider_profile(&effective_request)?;
        // Counted in flight for the maintenance drain; refused if a window
        // opened after the early check.
        let _maintenance_call = self
            .inner
            .advisor_maintenance
            .guard_profile(&profile)
            .map_err(|excluded| {
                GailError::upstream(
                    profile.provider_type.as_str(),
                    Some(StatusCode::SERVICE_UNAVAILABLE),
                    excluded.message(),
                )
            })?;
        if let Some(restriction) = self.workload_restriction(&profile, workload_class) {
            return Err(workload_excluded_error(&restriction, workload_class));
        }
        if !self.trained_candidate_is_admitted(&profile).await {
            return Err(GailError::upstream(
                profile.provider_type.as_str(),
                Some(StatusCode::SERVICE_UNAVAILABLE),
                format!(
                    "trained provider {}/{} is not currently admitted for the active snapshot",
                    profile.model.as_deref().unwrap_or("unknown"),
                    profile.base_url.as_deref().unwrap_or("unknown endpoint")
                ),
            ));
        }
        crate::agentic::apply_workload_capabilities(
            &self.workload_capabilities(&profile, workload_class),
            &mut effective_request,
            workload_class == WorkloadClass::Trading,
        );
        self.prepare_provider_request(&profile, &mut effective_request);
        if !effective_request.messages.iter().any(|message| {
            message.role.eq_ignore_ascii_case("user") && !message.flattened_text().trim().is_empty()
        }) {
            return Err(GailError::bad_request(
                "direct provider requests require at least one non-empty user message",
            ));
        }
        let expected_json = expected_json(
            &effective_request.messages,
            effective_request.system.as_deref(),
        );
        let candidate = ProviderCandidate::from_profile(profile.clone());
        let workload_permit = match self.acquire_workload_permit(workload_class).await {
            Some(permit) => permit,
            None => {
                return Err(GailError::upstream(
                    "gail",
                    Some(StatusCode::SERVICE_UNAVAILABLE),
                    format!(
                        "{} workload pool is saturated; retry after {}ms",
                        workload_class.label(),
                        self.workload_pool_wait_timeout_ms_for(workload_class)
                    ),
                ));
            }
        };
        let Some(load_reservation_guard) = self
            .reserve_candidate_load_with_backpressure(&candidate)
            .await
        else {
            drop(workload_permit);
            return Err(GailError::upstream(
                "gail",
                Some(StatusCode::SERVICE_UNAVAILABLE),
                format!(
                    "provider/host capacity remained saturated after {}ms",
                    self.candidate_queue_wait_timeout_ms()
                ),
            ));
        };
        let mirror_input = self
            .spawn_aarnn_mirror(self.build_aarnn_exchange(
                request_id.as_str(),
                request_id.as_str(),
                "direct",
                "assistant",
                AarnnMirrorDirection::Input,
                Some(effective_request.provider.as_str()),
                effective_request.model.as_deref(),
                effective_request.request_category.as_deref(),
                effective_request.system.as_deref(),
                None,
                prompt_text.as_str(),
                &effective_request.messages,
            ))
            .await;
        let adapter = build_adapter(self.inner.client.clone(), &profile)?;
        info!(request_id = %request_id, candidate_id = %candidate.candidate_id(), lifecycle = "dispatched", "GAIL_ORCHESTRATION_LIFECYCLE");
        // Adapters apply `timeout_seconds` per HTTP attempt and retry
        // timeouts, so without this bound a hung backend holds the candidate
        // slot for several timeout windows. Mirror the orchestrated path,
        // which bounds each candidate invocation by the same window.
        let response_result = match effective_request.timeout_seconds.map(|value| value.max(1)) {
            Some(timeout_seconds) => match tokio::time::timeout(
                Duration::from_secs(timeout_seconds),
                adapter.complete(&effective_request),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => Err(GailError::upstream(
                    candidate.provider_type.as_str(),
                    Some(StatusCode::GATEWAY_TIMEOUT),
                    format!("direct provider request exceeded its {timeout_seconds}s timeout"),
                )),
            },
            None => adapter.complete(&effective_request).await,
        };
        drop(workload_permit);
        load_reservation_guard.release().await;
        let mut response = match response_result {
            Ok(response) => response,
            Err(error) => {
                if error.is_timeout() {
                    let _ = self
                        .inner
                        .metrics
                        .record_orchestration_event("timeout", None)
                        .await;
                    warn!(request_id = %request_id, lifecycle = "timed_out", "GAIL_ORCHESTRATION_LIFECYCLE");
                }
                let category = runtime_failure_health_bucket(Some(&error.to_string()), None)
                    .mode
                    .unwrap_or_else(|| "runtime_error".to_string());
                api_issues::observe_provider_failure(
                    candidate.provider_type.as_str(),
                    candidate.configured_model.as_str(),
                    "direct",
                    "assistant",
                    category.as_str(),
                    "warning",
                    &error.to_string(),
                    Some(self.health_ttl_seconds()),
                )
                .await;
                self.record_llm_interaction(LlmLedgerRecord {
                    request_id: request_id.clone(),
                    conversation_id: request_id.clone(),
                    workflow: "direct".to_string(),
                    role: "assistant".to_string(),
                    provider_requested: Some(effective_request.provider.clone()),
                    model_requested: effective_request.model.clone(),
                    provider_resolved: None,
                    model_resolved: None,
                    request_category: effective_request.request_category.clone(),
                    system_prompt: effective_request.system.clone(),
                    prompt_text: prompt_text.clone(),
                    response_text: None,
                    message_roles: effective_request
                        .messages
                        .iter()
                        .map(|message| message.role.clone())
                        .collect(),
                    status: "error".to_string(),
                    error_text: Some(error.to_string()),
                    latency_ms: None,
                    usage: None,
                    raw: None,
                    metadata: Some(json!({
                        "source": "direct_complete",
                    })),
                    created_ts: current_ts(),
                })
                .await;
                return Err(error);
            }
        };
        // Reasoning never stays in the text, except that trading replies
        // (including the trading advisor's) are returned exactly as sent.
        if workload_class != WorkloadClass::Trading {
            crate::agentic::move_leading_reasoning(&mut response);
        }
        // A tool call with no text is a complete reply.
        if !response.has_output() {
            let _ = self
                .inner
                .metrics
                .record_orchestration_event("empty_plan", None)
                .await;
            let error = GailError::upstream(
                response.provider.as_str(),
                Some(StatusCode::BAD_GATEWAY),
                format!(
                    "empty response text from {}/{}",
                    response.provider, response.model
                ),
            );
            api_issues::observe_provider_failure(
                candidate.provider_type.as_str(),
                candidate.configured_model.as_str(),
                "direct",
                "assistant",
                "empty_response",
                "warning",
                &error.to_string(),
                Some(self.health_ttl_seconds()),
            )
            .await;
            self.record_llm_interaction(LlmLedgerRecord {
                request_id: request_id.clone(),
                conversation_id: request_id.clone(),
                workflow: "direct".to_string(),
                role: "assistant".to_string(),
                provider_requested: Some(effective_request.provider.clone()),
                model_requested: effective_request.model.clone(),
                provider_resolved: Some(response.provider.clone()),
                model_resolved: Some(response.model.clone()),
                request_category: effective_request.request_category.clone(),
                system_prompt: effective_request.system.clone(),
                prompt_text: prompt_text.clone(),
                response_text: None,
                message_roles: effective_request
                    .messages
                    .iter()
                    .map(|message| message.role.clone())
                    .collect(),
                status: "error".to_string(),
                error_text: Some(error.to_string()),
                latency_ms: Some(response.latency_ms),
                usage: response
                    .usage
                    .as_ref()
                    .and_then(|value| serde_json::to_value(value).ok()),
                raw: response.raw.clone(),
                metadata: Some(json!({
                    "source": "direct_complete",
                    "reason": "empty_response",
                })),
                created_ts: current_ts(),
            })
            .await;
            return Err(error);
        }
        api_issues::observe_provider_recovery(
            candidate.provider_type.as_str(),
            candidate.configured_model.as_str(),
        )
        .await;
        let quality = invocation_quality(&response, expected_json);
        let reply_text = crate::agentic::reply_record_text(&response.text, response.tool_calls());
        let mirror_output = self
            .run_aarnn_output_mirror(
                request_id.as_str(),
                request_id.as_str(),
                "direct",
                "assistant",
                Some(response.provider.as_str()),
                Some(response.model.as_str()),
                effective_request.request_category.as_deref(),
                effective_request.system.as_deref(),
                Some(prompt_text.as_str()),
                reply_text.as_str(),
                &effective_request.messages,
            )
            .await;
        let mirror_input = self.await_aarnn_mirror_task(mirror_input).await;
        let aarnn_evaluation =
            self.aarnn_bridge()
                .zip(mirror_output.as_ref())
                .map(|(bridge, trace)| {
                    serde_json::to_value(bridge.evaluate_candidate(
                        trace,
                        response.text.as_str(),
                        prompt_text.as_str(),
                    ))
                    .unwrap_or(Value::Null)
                });
        let mut text = response.text.clone();
        let mut provider = response.provider.clone();
        let mut model = response.model.clone();
        let mut latency_ms = response.latency_ms;
        let mut usage = response.usage.clone();
        let mut raw = response.raw.clone();
        let mut reasoning_content = response.reasoning_content.clone();
        let mut finish_reason = response.finish_reason.clone();
        let mut final_source = "llm".to_string();
        let aarnn_admitted = if let Some(trace) = mirror_output.as_ref() {
            self.aarnn_candidate_admitted(trace).await
        } else {
            false
        };
        // Optionally promote an AARNN candidate reply over the LLM response when
        // the bridge confidence gates are explicitly configured to allow it.
        // A tool-call reply is never replaced by text.
        if let (Some(bridge), Some(output_trace)) = (self.aarnn_bridge(), mirror_output.as_ref())
            && response.tool_calls().is_none()
            && ((bridge.should_promote_candidate(
                output_trace,
                response.text.as_str(),
                prompt_text.as_str(),
            )) || (aarnn_admitted
                && bridge.should_promote_admitted_candidate(
                    output_trace,
                    response.text.as_str(),
                    prompt_text.as_str(),
                )))
            && let Some(reply_text) = bridge.promoted_reply(output_trace)
        {
            text = reply_text;
            provider = "aarnn".to_string();
            model = bridge.response_model().to_string();
            latency_ms = latency_ms.saturating_add(output_trace.latency_ms);
            usage = None;
            raw = Some(json!({
                "selected_source": "aarnn",
                "aarnn_candidate": output_trace.candidate.clone(),
                "llm_provider": response.provider,
                "llm_model": response.model,
                "llm_raw": response.raw,
            }));
            reasoning_content = None;
            finish_reason = None;
            final_source = "aarnn".to_string();
        }
        let trace = if mirror_input.is_some() || mirror_output.is_some() {
            Some(CompletionTrace {
                workflow: "direct".to_string(),
                role: "assistant".to_string(),
                task_tags: vec!["direct".to_string()],
                selection_mode: SelectionMode::Fastest,
                returned_early: false,
                early_success_enabled: false,
                early_success_settle_seconds: 0.0,
                selected: candidate.summary(Some(response.model.as_str())),
                candidates: vec![CandidateInvocationSummary {
                    summary: candidate.summary(Some(response.model.as_str())),
                    latency_ms: Some(response.latency_ms),
                    quality,
                    score: quality,
                    status: "ok".to_string(),
                    error: None,
                }],
                metrics_store_path: self.inner.metrics.path(),
                specialist_engines: None,
                final_source,
                final_provider: provider.clone(),
                final_model: model.clone(),
                aarnn_mirroring: self
                    .aarnn_bridge()
                    .map(|bridge| bridge.build_trace(mirror_input.clone(), mirror_output.clone())),
            })
        } else {
            None
        };
        let completion_response = CompletionResponse {
            request_id,
            text,
            provider,
            model,
            latency_ms,
            processing_time_estimate_ms: None,
            usage,
            trace,
            raw,
            tool_calls: response.tool_calls.clone(),
            reasoning_content,
            finish_reason,
        };
        info!(request_id = %completion_response.request_id, lifecycle = "provider_completed", parsed_valid = true, "GAIL_ORCHESTRATION_LIFECYCLE");
        info!(request_id = %completion_response.request_id, lifecycle = "selected", "GAIL_ORCHESTRATION_LIFECYCLE");
        self.record_llm_interaction(LlmLedgerRecord {
            request_id: completion_response.request_id.clone(),
            conversation_id: completion_response.request_id.clone(),
            workflow: "direct".to_string(),
            role: "assistant".to_string(),
            provider_requested: Some(effective_request.provider),
            model_requested: effective_request.model,
            provider_resolved: Some(completion_response.provider.clone()),
            model_resolved: Some(completion_response.model.clone()),
            request_category: effective_request.request_category,
            system_prompt: effective_request.system,
            prompt_text,
            response_text: Some(crate::agentic::reply_record_text(
                &completion_response.text,
                completion_response.tool_calls.as_deref(),
            )),
            message_roles: effective_request
                .messages
                .iter()
                .map(|message| message.role.clone())
                .collect(),
            status: "ok".to_string(),
            error_text: None,
            latency_ms: Some(completion_response.latency_ms),
            usage: completion_response
                .usage
                .as_ref()
                .and_then(|value| serde_json::to_value(value).ok()),
            raw: completion_response.raw.clone(),
            metadata: Some(json!({
                "source": "direct_complete",
                "request_max_tokens": effective_request.max_tokens,
                "request_temperature": effective_request.temperature,
                "final_source": completion_response
                    .trace
                    .as_ref()
                    .map(|trace| trace.final_source.clone()),
                "aarnn_evaluation": aarnn_evaluation,
                (crate::aarnn_bridge::INLINE_DELIVERY_METADATA_KEY):
                    crate::aarnn_bridge::inline_delivery_metadata(
                        mirror_input.as_ref(),
                        mirror_output.as_ref(),
                    ),
            })),
            created_ts: current_ts(),
        })
        .await;
        Ok(completion_response)
    }

    pub async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionResponse> {
        // Refuse a caller endpoint before governance, accounting or any
        // outbound request (GAIL-G01). Request candidates built from it are
        // marked as caller endpoints in `request_candidate`.
        request.base_url = self.admit_request_endpoint(request.base_url.as_deref())?;
        // Every completion except a teacher call marks Gail busy for its
        // whole lifetime, governance included: teacher calls are refused
        // meanwhile and a running one is preempted (`crate::teacher_gateway`).
        let _live_request = (!crate::teacher_gateway::is_teacher_traffic())
            .then(|| self.inner.teacher_gate.begin_live());
        if !self.governance().checks_completion() {
            return self.complete_unguarded(request).await;
        }
        let source = request.source.clone();
        self.governance()
            .completion(
                serde_json::to_value(&request)?,
                source.as_deref(),
                self.complete_unguarded(request),
            )
            .await
    }

    async fn complete_unguarded(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        // Teacher calls (`crate::teacher_gateway`) are not user traffic: no
        // request-flow or response-time accounting.
        if crate::teacher_gateway::is_teacher_traffic() {
            return self.complete_inner(request).await;
        }
        // Owns the received/in-progress accounting: a caller that drops this
        // future (advisor straggler abort, client disconnect) is recorded as
        // cancelled instead of staying "in progress" forever.
        let request_flow = self.inner.metrics.begin_request().await;
        let api_source = request
            .source
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        let prompt_tokens_estimate =
            estimate_request_prompt_tokens(&request.messages, request.system.as_deref());
        let processing_time_estimate_ms =
            self.inner.metrics.ai_response_time_estimate_ms("all").await;
        let started = Instant::now();
        let result = self.complete_inner(request).await;
        let terminal_ok = result.as_ref().is_ok_and(completion_metric_success);
        let timed_out = result
            .as_ref()
            .err()
            .map(|error| error.to_string().to_ascii_lowercase().contains("timeout"))
            .unwrap_or(false);
        let _ = request_flow.finish(terminal_ok, timed_out).await;
        let source = result
            .as_ref()
            .map(completion_metric_source)
            .unwrap_or("llm");
        let _ = self
            .inner
            .metrics
            .record_ai_response_time_with_prompt(
                source,
                started.elapsed().as_millis() as u64,
                terminal_ok,
                Some(prompt_tokens_estimate),
            )
            .await;
        let _ = self
            .inner
            .metrics
            .record_api_source_response_time(
                api_source.as_str(),
                started.elapsed().as_millis() as u64,
                terminal_ok,
                Some(prompt_tokens_estimate),
            )
            .await;
        result.map(|mut response| {
            response.processing_time_estimate_ms = processing_time_estimate_ms;
            response
        })
    }

    async fn complete_inner(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let request_id = request
            .request_id
            .as_deref()
            .map(str::trim)
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= 128
                    && value.chars().all(|ch| ch.is_ascii_graphic())
            })
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let api_source = normalize_key(request.source.as_deref().unwrap_or("unknown"), "unknown");
        let workflow = normalize_key(request.workflow.as_deref().unwrap_or("general"), "general");
        let role = normalize_key(request.role.as_deref().unwrap_or("general"), "general");
        let prompt_text = flatten_prompt_text(&request.messages, request.system.as_deref());
        let workload_class = completion_workload_class(&request, prompt_text.as_str());
        // Consecutive turns of one session prefer the endpoint that served
        // the previous turn, so its prompt cache is reused. Trading routing
        // is left as it is.
        let session_key = crate::agentic::session_affinity_key(
            request.source.as_deref(),
            request.extensions.prompt_cache_key.as_deref(),
        )
        .filter(|_| workload_class != WorkloadClass::Trading);
        let session_candidate = session_key
            .as_deref()
            .and_then(crate::agentic::session_affinity_candidate);
        let model_floor_b = self.model_floor_b(workload_class);
        let strict_no_downgrade = self.strict_no_downgrade();
        let selection_mode = request
            .selection_mode
            .clone()
            .unwrap_or_else(|| self.selection_mode());
        let include_configured = request
            .include_configured
            .unwrap_or_else(|| self.include_configured_candidates());
        let max_candidates = request
            .max_candidates
            .unwrap_or_else(|| self.max_parallel_candidates());
        let early_success_enabled = self.early_success_enabled(&workflow, &role, &selection_mode);
        let early_success_settle_seconds =
            self.early_success_settle_seconds(&workflow, &role, &selection_mode);
        let early_success_min_quality = self.early_success_min_quality();
        // `fastest` intentionally races endpoint replicas; other modes avoid
        // paying twice for equivalent model work in the same wave.
        let deduplicate_wave_models =
            self.deduplicate_model_candidates() && selection_mode != SelectionMode::Fastest;

        let mut provider_request = ProviderCompletionRequest {
            provider: request
                .preferred_provider
                .clone()
                .unwrap_or_else(|| "openai".to_string()),
            model: request.preferred_model.clone(),
            api_key: request.preferred_api_key.clone(),
            access_token: request.preferred_access_token.clone(),
            base_url: request.base_url.clone(),
            messages: request.messages.clone(),
            system: request.system.clone(),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            timeout_seconds: request.timeout_seconds,
            reasoning_effort: request.reasoning_effort.clone(),
            request_category: request.request_category.clone(),
            workflow: Some(workflow.clone()),
            role: Some(role.clone()),
            min_model_size_b: model_floor_b,
            strict_no_downgrade: Some(strict_no_downgrade),
            source: request.source.clone(),
            request_profile: request.request_profile.clone(),
            extensions: request.extensions.clone(),
        };

        let prompt_tokens_estimate = estimate_prompt_tokens(&prompt_text);
        let mut task_tags = workflow_tags(&workflow, &role, &prompt_text);
        if let Some(category) = request
            .request_category
            .as_deref()
            .or(provider_request.request_category.as_deref())
        {
            for tag in category.split(|ch: char| !ch.is_ascii_alphanumeric()) {
                let normalized = normalize_key(tag, "");
                if !normalized.is_empty() {
                    task_tags.insert(normalized);
                }
            }
        }
        let request_profile = derive_request_profile(
            request.request_profile.as_deref(),
            &workflow,
            &role,
            request.request_category.as_deref(),
            &task_tags,
        );
        // Keep the platform default large enough for current planning and
        // review workloads. Provider/context compaction still reduces this
        // value when a selected model cannot accept the full budget.
        let requested_output_tokens = request.max_tokens.unwrap_or(16_384).max(1);
        let mut specialist_meta = None;
        // A teacher call must answer from the teacher model alone and must
        // not stimulate the AARNN specialists (`crate::teacher_gateway`).
        if !self.inner.specialists.is_empty()
            && !crate::teacher_gateway::is_teacher_traffic()
            && (task_tags.contains("neuromorphic") || self.always_route_specialists())
        {
            let analyze_request = NeuromorphicAnalyzeRequest {
                text: prompt_text.clone(),
                workflow: Some(workflow.clone()),
                role: Some(role.clone()),
            };
            let specialist_started = Instant::now();
            let analysis =
                analyze_specialist_engines(&self.inner.specialists, &analyze_request).await;
            let _ = self
                .inner
                .metrics
                .record_ai_response_time(
                    "snn",
                    specialist_started.elapsed().as_millis() as u64,
                    true,
                )
                .await;
            if analysis.relevant {
                task_tags.insert("neuromorphic".to_string());
                task_tags.insert("aer".to_string());
                task_tags.extend(analysis.combined_specialties.iter().cloned());
                if !analysis.context.is_empty() {
                    provider_request.system = Some(match provider_request.system {
                        Some(system) if !system.trim().is_empty() => {
                            format!("{system}\n\n{}", analysis.context)
                        }
                        _ => analysis.context.clone(),
                    });
                }
                info!(
                    workflow = %workflow,
                    role = %role,
                    engine_count = analysis.engine_count,
                    "attached neuromorphic specialist context"
                );
            }
            specialist_meta = Some(analysis);
        }
        let mirrored_prompt_text = flatten_prompt_text(
            &provider_request.messages,
            provider_request.system.as_deref(),
        );
        let mirror_input = self
            .spawn_aarnn_mirror(self.build_aarnn_exchange(
                request_id.as_str(),
                request_id.as_str(),
                workflow.as_str(),
                role.as_str(),
                AarnnMirrorDirection::Input,
                Some(provider_request.provider.as_str()),
                provider_request.model.as_deref(),
                provider_request.request_category.as_deref(),
                provider_request.system.as_deref(),
                None,
                mirrored_prompt_text.as_str(),
                &provider_request.messages,
            ))
            .await;

        let mut candidates = self.build_candidates(&request, include_configured);
        self.retain_admitted_dynamic_candidates(&request, &mut candidates)
            .await;
        // Providers with a `workloads` allow-list never serve another class.
        // Every later stage (ranking, session affinity, waves, fallback
        // waves) draws from this list. An explicit model route keeps its
        // existing pool semantics: an allowed replica of the same model may
        // serve it, and a 400 follows only when none is left.
        let mut workload_excluded: Vec<ProviderProfile> = Vec::new();
        candidates.retain(|candidate| {
            match self.workload_restriction(&candidate.profile, workload_class) {
                Some(restriction) => {
                    workload_excluded.push(restriction);
                    false
                }
                None => true,
            }
        });
        if !workload_excluded.is_empty() {
            info!(
                request_id = %request_id,
                workflow = %workflow,
                role = %role,
                workload = workload_class.label(),
                removed = workload_excluded.len(),
                providers = %workload_excluded
                    .iter()
                    .map(|profile| profile.name.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
                "filtered candidates whose workload allow-list excludes this request"
            );
        }
        if candidates.is_empty()
            && let Some(restricted) = workload_excluded.first()
        {
            return Err(workload_excluded_error(restricted, workload_class));
        }
        if let Some(min_model_size_b) = model_floor_b.filter(|value| *value > 0.0) {
            let before = candidates.len();
            candidates.retain(|candidate| candidate_meets_model_floor(candidate, min_model_size_b));
            let removed = before.saturating_sub(candidates.len());
            if removed > 0 {
                info!(
                    workflow = %workflow,
                    role = %role,
                    removed,
                    min_model_size_b,
                    "filtered candidates below configured model floor"
                );
            }
        }
        let before_role_filter = candidates.len();
        candidates.retain(|candidate| candidate_supports_role(candidate, role.as_str()));
        let role_filtered = before_role_filter.saturating_sub(candidates.len());
        if role_filtered > 0 {
            info!(
                request_id = %request_id,
                workflow = %workflow,
                role = %role,
                removed = role_filtered,
                "filtered candidates that do not declare the requested workflow role"
            );
        }
        if candidates.is_empty() {
            return Err(GailError::bad_request(
                if let Some(min_model_size_b) = model_floor_b.filter(|value| *value > 0.0) {
                    format!(
                        "no LLM providers are configured or supplied for orchestration after enforcing model floor >= {min_model_size_b:.2}b"
                    )
                } else {
                    "no LLM providers are configured or supplied for orchestration".to_string()
                },
            ));
        }
        let mut ranked = Vec::new();
        let mut rank_join_set = JoinSet::new();
        for candidate in candidates.drain(..) {
            let service = self.clone();
            let api_source_clone = api_source.clone();
            let request_profile_clone = request_profile.clone();
            let workflow_clone = workflow.clone();
            let role_clone = role.clone();
            let request_category_clone = request.request_category.clone();
            let task_tags_clone = task_tags.clone();
            let request_id_clone = request_id.clone();
            rank_join_set.spawn(async move {
                service
                    .rank_candidate(
                        candidate,
                        &request_id_clone,
                        &api_source_clone,
                        &request_profile_clone,
                        &workflow_clone,
                        &role_clone,
                        request_category_clone.as_deref(),
                        &task_tags_clone,
                    )
                    .await
            });
        }
        while let Some(result) = rank_join_set.join_next().await {
            match result {
                Ok(item) => ranked.push(item),
                Err(error) => {
                    tracing::warn!(error = %error, "candidate ranking task failed");
                }
            }
        }
        ranked.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let dispatch_estimates = self
            .dispatch_estimates(
                &ranked,
                &api_source,
                &request_profile,
                &workflow,
                &role,
                request.request_category.as_deref(),
                requested_output_tokens,
            )
            .await;
        // Routing tags describe provider specialities; they are not a response
        // contract.  In particular, the assistant_requirements profile carries
        // a `json` speciality so structured requirements prompts can find the
        // right providers, but Refiner's normal assistant request is still
        // conversational.  An explicit prompt/system instruction, or an
        // explicit `json` request category, activates the JSON quality gate.
        let expected_json = expected_json(
            &provider_request.messages,
            provider_request.system.as_deref(),
        ) || request_category_expects_json(request.request_category.as_deref());
        let timeout_cap = self.candidate_timeout_cap(
            workload_class,
            &workflow,
            &role,
            expected_json,
            &task_tags,
            &prompt_text,
        );
        let wave_size = max_candidates.max(1);
        let mut results = Vec::new();
        let mut attempted_candidate_ids = HashSet::new();
        let mut throttled_provider_types = HashSet::new();
        let mut returned_early = false;
        let mut wave_index = 0usize;
        loop {
            let unattempted = ranked
                .iter()
                .filter(|item| {
                    !attempted_candidate_ids.contains(&candidate_attempt_key(&item.candidate))
                        && !throttled_provider_types.contains(&item.candidate.provider_type)
                })
                .cloned()
                .collect::<Vec<_>>();
            // Do not spend a request's entire timeout budget on a candidate
            // whose queue-adjusted useful ETA is already beyond that budget,
            // while a healthy candidate inside the budget can take it. The
            // ETA alone never rejects a request: when no healthy candidate
            // is inside the budget, the wave sends one ranked, bounded
            // request to the best healthy candidate over it (see the
            // fallback below). Learned latency can be stale or contaminated
            // by a transient host failure, so that fallback uses the
            // health/throughput ranking rather than the ETA ordering; the
            // invocation timeout still protects the request if the pool is
            // genuinely degraded. This matters for solver JSON requests: a
            // single saturated native llama.cpp host must not block all
            // subsequent fallback waves.
            let WaveDispatchPool {
                mut remaining,
                all_over_budget,
                skipped_over_budget,
                over_budget_fallback,
            } = wave_dispatch_pool(&unattempted, &dispatch_estimates, timeout_cap);
            let mut bounded_fallback = all_over_budget;
            if all_over_budget {
                info!(
                    request_id = %request_id,
                    workflow = %workflow,
                    role = %role,
                    timeout_cap_seconds = ?timeout_cap,
                    "all remaining candidates exceed the useful dispatch budget; using a ranked bounded fallback"
                );
            } else if skipped_over_budget > 0 {
                info!(
                    request_id = %request_id,
                    workflow = %workflow,
                    role = %role,
                    timeout_cap_seconds = ?timeout_cap,
                    skipped_candidates = skipped_over_budget,
                    "excluding candidates whose useful dispatch ETA exceeds the request timeout"
                );
            }
            let mut forced_selected: Option<Vec<ProviderCandidate>> = None;
            if remaining.is_empty() && !unattempted.is_empty() {
                if results.is_empty()
                    && should_probe_transient_backoff_candidates(
                        &workflow,
                        &role,
                        expected_json,
                        &task_tags,
                        &prompt_text,
                    )
                {
                    let transient_backoff = unattempted
                        .iter()
                        .filter(|item| ranked_candidate_is_transient_backoff(item))
                        .cloned()
                        .collect::<Vec<_>>();
                    if !transient_backoff.is_empty() {
                        let probe_target =
                            transient_backoff_probe_target(wave_size, transient_backoff.len());
                        info!(
                            workflow = %workflow,
                            role = %role,
                            probe_candidates = probe_target,
                            backoff_candidates = %preview_labels(
                                transient_backoff
                                    .iter()
                                    .map(|item| item.candidate.candidate_id())
                                    .collect::<Vec<_>>(),
                                6
                            ),
                            "all providers are in transient adaptive backoff; forcing a probe attempt"
                        );
                        forced_selected = Some(select_ranked_candidates(
                            transient_backoff,
                            probe_target,
                            deduplicate_wave_models,
                        ));
                    }
                }
                let no_forced_probe =
                    forced_selected.as_ref().map(|items| items.is_empty()) != Some(false);
                if no_forced_probe && !over_budget_fallback.is_empty() {
                    // Every candidate inside the budget is in backoff and no
                    // transient probe runs, but healthy candidates were left
                    // out only by the ETA estimate. Send one bounded request
                    // to the best of them rather than answering 503.
                    info!(
                        request_id = %request_id,
                        workflow = %workflow,
                        role = %role,
                        timeout_cap_seconds = ?timeout_cap,
                        fallback_candidates = %preview_labels(
                            over_budget_fallback
                                .iter()
                                .map(|item| item.candidate.candidate_id())
                                .collect::<Vec<_>>(),
                            6
                        ),
                        "every candidate within the useful dispatch budget is in adaptive backoff; using a ranked bounded fallback over healthy candidates"
                    );
                    remaining = over_budget_fallback;
                    bounded_fallback = true;
                } else if results.is_empty() && no_forced_probe {
                    let message = "all suitable providers are currently in adaptive backoff; retry after the recorded mitigation window".to_string();
                    let retry_after_seconds = self.adaptive_backoff_retry_after(&unattempted).await;
                    api_issues::observe_orchestration_failure(
                            &workflow,
                            &role,
                            &message,
                            json!({
                                "attempted_candidate_count": attempted_candidate_ids.len(),
                                "throttled_provider_types": sorted_strings(throttled_provider_types.clone()),
                                "backoff_candidates": unattempted
                                    .iter()
                                    .map(|item| item.candidate.candidate_id())
                                    .collect::<Vec<_>>(),
                                "backoff_modes": unattempted
                                    .iter()
                                    .map(|item| item.health_mode.clone())
                                    .collect::<Vec<_>>(),
                                "retry_after_seconds": retry_after_seconds,
                            }),
                        )
                        .await;
                    if should_return_degraded_fallback(
                        &request,
                        include_configured,
                        &workflow,
                        &role,
                        expected_json,
                        &task_tags,
                        &prompt_text,
                    ) {
                        info!(
                            workflow = %workflow,
                            role = %role,
                            "returning Gail degraded safety fallback because every provider is in adaptive backoff"
                        );
                        let degraded = self.degraded_completion_response(
                            request_id,
                            &workflow,
                            &role,
                            &task_tags,
                            &selection_mode,
                            returned_early,
                            early_success_enabled,
                            early_success_settle_seconds,
                            expected_json,
                            &prompt_text,
                            vec![message],
                            ranked_candidate_summaries(&unattempted),
                            specialist_meta.as_ref(),
                            attempted_candidate_ids.len(),
                            sorted_strings(throttled_provider_types.clone()),
                        );
                        self.record_completion_interaction(
                            &request,
                            &provider_request,
                            mirrored_prompt_text.as_str(),
                            workflow.as_str(),
                            role.as_str(),
                            &degraded,
                            "degraded",
                        )
                        .await;
                        return Ok(degraded);
                    }
                    let error =
                        GailError::upstream("gail", Some(StatusCode::SERVICE_UNAVAILABLE), message);
                    return Err(match retry_after_seconds {
                        Some(seconds) => error.with_retry_after_seconds(seconds),
                        None => error,
                    });
                }
            }
            let session_pick = (wave_index == 0 && forced_selected.is_none() && !bounded_fallback)
                .then_some(session_candidate.as_deref())
                .flatten()
                .and_then(|candidate_id| {
                    remaining.iter().find(|item| {
                        item.health_ok && item.candidate.candidate_id() == candidate_id
                    })
                })
                .map(|item| item.candidate.clone());
            let selected = if let Some(forced) = forced_selected {
                forced
            } else if bounded_fallback {
                select_ranked_candidates(remaining, wave_size.min(1), deduplicate_wave_models)
            } else if selection_mode == SelectionMode::RoundRobin {
                self.select_round_robin_candidates(
                    remaining,
                    wave_size,
                    &workflow,
                    &role,
                    &dispatch_estimates,
                )
                .await
            } else {
                select_adaptive_candidates(
                    remaining,
                    wave_size,
                    deduplicate_wave_models,
                    &dispatch_estimates,
                )
            };
            let selected = prefer_session_candidate(selected, session_pick);
            if selected.is_empty() {
                if results.is_empty() {
                    return Err(GailError::bad_request(
                        "no provider candidates were selected",
                    ));
                }
                break;
            }
            let _ = self
                .inner
                .metrics
                .record_orchestration_event("candidate_selection", None)
                .await;
            wave_index += 1;
            for candidate in &selected {
                attempted_candidate_ids.insert(candidate_attempt_key(candidate));
            }

            let capacity_forecasts = selected
                .iter()
                .filter_map(|candidate| {
                    let estimate = dispatch_estimates.get(&candidate.candidate_id())?;
                    Some(format!(
                        "{}:queue={} lanes={} eta_ms={:.0} useful_eta_ms={:.0} service_ms={:.0} useful_rate={:.2}",
                        candidate.candidate_id(),
                        estimate.queue_depth,
                        estimate.candidate_parallelism,
                        estimate.estimated_completion_ms,
                        estimate.estimated_useful_completion_ms,
                        estimate.service_time_ms,
                        estimate.useful_rate,
                    ))
                })
                .collect::<Vec<_>>();

            info!(
                request_id = %request_id,
                workflow = %workflow,
                role = %role,
                fallback_wave = wave_index,
                timeout_cap_seconds = ?timeout_cap,
                candidates = %preview_labels(selected.iter().map(|item| item.label(None)).collect::<Vec<_>>(), 6),
                candidate_ids = %preview_labels(selected.iter().map(ProviderCandidate::candidate_id).collect::<Vec<_>>(), 6),
                candidate_hosts = %preview_labels(selected.iter().map(candidate_host_label).collect::<Vec<_>>(), 6),
                throttled_providers = %preview_labels(sorted_strings(throttled_provider_types.iter().cloned()), 6),
                tags = %preview_labels(task_tags.iter().cloned().collect::<Vec<_>>(), 8),
                capacity_forecasts = %preview_labels(capacity_forecasts, 6),
                "dispatching Gail orchestration"
            );
            info!(request_id = %request_id, workflow = %workflow, role = %role, lifecycle = "dispatched", "GAIL_ORCHESTRATION_LIFECYCLE");
            if wave_index > 1 {
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event("fallback", None)
                    .await;
            }

            let mut wave_results = if selected.len() == 1 {
                let wait_for_capacity =
                    !ranked_candidate_is_capacity_available(&ranked, &selected[0]);
                vec![
                    self.invoke_candidate(
                        selected[0].clone(),
                        provider_request.clone(),
                        expected_json,
                        timeout_cap,
                        workload_class,
                        wait_for_capacity,
                    )
                    .await,
                ]
            } else {
                let capacity_available_ids = ranked
                    .iter()
                    .filter(|item| item.health_ok)
                    .map(|item| item.candidate.candidate_id())
                    .collect::<HashSet<_>>();
                self.invoke_candidates(
                    selected.clone(),
                    provider_request.clone(),
                    expected_json,
                    selection_mode.clone(),
                    early_success_enabled,
                    early_success_settle_seconds,
                    early_success_min_quality,
                    timeout_cap,
                    workload_class,
                    capacity_available_ids,
                )
                .await?
            };

            returned_early |= wave_results.len() < selected.len() && selected.len() > 1;
            let wave_has_success = wave_results.iter().any(|result| {
                result.response.is_some() && result.quality >= early_success_min_quality
            });
            let backoff_providers = wave_results
                .iter()
                .filter(|result| result.response.is_none())
                .filter_map(|result| {
                    let error = result.error.as_deref()?;
                    if error_should_backoff_provider_family(&result.candidate, error) {
                        Some(result.candidate.provider_type.clone())
                    } else {
                        None
                    }
                })
                .collect::<HashSet<_>>();
            if !backoff_providers.is_empty() {
                throttled_provider_types.extend(backoff_providers.iter().cloned());
                info!(
                request_id = %request_id,
                workflow = %workflow,
                    role = %role,
                    fallback_wave = wave_index,
                    throttled_providers = %preview_labels(sorted_strings(backoff_providers.into_iter()), 6),
                    "provider family in runtime backoff; trying fallback candidates"
                );
            }
            results.append(&mut wave_results);
            if wave_has_success {
                break;
            }
        }

        let mut successful = Vec::new();
        let mut failures = Vec::new();
        // A teacher call (`crate::teacher_gateway`) must not move routing
        // scores or endpoint health: its long generations are not evidence
        // about how the endpoint serves live traffic.
        let record_candidate_telemetry = !crate::teacher_gateway::is_teacher_traffic();
        for result in results.iter_mut() {
            // An endpoint held out for maintenance is expected-absent: its
            // outcome is not evidence about its health or score.
            let record_candidate_telemetry = record_candidate_telemetry
                && !result
                    .error
                    .as_deref()
                    .is_some_and(crate::advisor_maintenance::is_maintenance_error)
                && !self
                    .inner
                    .advisor_maintenance
                    .suppresses_telemetry(&result.candidate.profile);
            if result.response.is_some() && result.quality < early_success_min_quality {
                result.error = Some(format!(
                    "response quality {:.3} was below the useful-response threshold {:.3}",
                    result.quality, early_success_min_quality
                ));
                result.response = None;
            }
            let candidate_summary = result
                .candidate
                .summary(result.response.as_ref().map(|value| value.model.as_str()));
            if let Some(response) = result.response.as_ref() {
                let latency_penalty = response.latency_ms as f64 / 5000.0;
                let metrics_bonus = self
                    .inner
                    .metrics
                    .score_bonus_for_context(
                        candidate_summary.candidate_id.as_str(),
                        &api_source,
                        &request_profile,
                        &workflow,
                        &role,
                        request.request_category.as_deref(),
                    )
                    .await;
                result.score = result.quality - latency_penalty.min(1.25) + metrics_bonus;
                let mut telemetry = local_usage_telemetry(response);
                telemetry.prompt_tokens_estimate = Some(prompt_tokens_estimate);
                if let Some(queue_wait_ms) = result.queue_wait_ms {
                    telemetry.queue_wait_ms = Some(
                        telemetry
                            .queue_wait_ms
                            .unwrap_or(0)
                            .saturating_add(queue_wait_ms),
                    );
                }
                if record_candidate_telemetry {
                    self.inner
                        .metrics
                        .record_result_with_context(
                            &candidate_summary,
                            &api_source,
                            &request_profile,
                            &workflow,
                            &role,
                            request.request_category.as_deref(),
                            true,
                            Some(response.latency_ms),
                            Some(telemetry),
                            result.quality,
                            None,
                        )
                        .await?;
                    self.inner
                        .metrics
                        .record_health(
                            &candidate_summary,
                            HealthBucket {
                                ok: Some(true),
                                mode: Some("runtime_completion".to_string()),
                                checked_at: None,
                                latency_ms: Some(response.latency_ms),
                                message: Some("ok".to_string()),
                            },
                        )
                        .await?;
                    api_issues::observe_provider_recovery(
                        candidate_summary.provider.as_str(),
                        candidate_summary.configured_model.as_str(),
                    )
                    .await;
                }
                successful.push(candidate_summary);
            } else {
                // A dispatch-time reservation race means another request won
                // the slot between ranking and invocation.  It is normal
                // scheduler contention, not evidence that the endpoint is
                // unhealthy.  Keep it in orchestration telemetry so capacity
                // tuning can see it, but do not count it as a provider
                // failure or overwrite a healthy endpoint's health bucket.
                if is_dispatch_capacity_race(result.error.as_deref()) {
                    let _ = self
                        .inner
                        .metrics
                        .record_orchestration_event("capacity_race", None)
                        .await;
                    continue;
                }
                let health_bucket =
                    runtime_failure_health_bucket(result.error.as_deref(), result.latency_ms);
                if result
                    .error
                    .as_deref()
                    .is_some_and(|error| error.to_ascii_lowercase().contains("timeout"))
                {
                    let _ = self
                        .inner
                        .metrics
                        .record_orchestration_event("timeout", None)
                        .await;
                    warn!(request_id = %request_id, lifecycle = "timed_out", "GAIL_ORCHESTRATION_LIFECYCLE");
                }
                let category = health_bucket
                    .mode
                    .clone()
                    .unwrap_or_else(|| "runtime_error".to_string());
                let failure_message = result
                    .error
                    .clone()
                    .unwrap_or_else(|| "unknown error".to_string());
                if record_candidate_telemetry {
                    self.inner
                        .metrics
                        .record_result_with_context(
                            &candidate_summary,
                            &api_source,
                            &request_profile,
                            &workflow,
                            &role,
                            request.request_category.as_deref(),
                            false,
                            result.latency_ms,
                            Some(LocalUsageTelemetry {
                                prompt_tokens_estimate: Some(prompt_tokens_estimate),
                                queue_wait_ms: result.queue_wait_ms,
                                ..LocalUsageTelemetry::default()
                            }),
                            -1.0,
                            result.error.as_deref(),
                        )
                        .await?;
                    self.inner
                        .metrics
                        .record_health(&candidate_summary, health_bucket)
                        .await?;
                    api_issues::observe_provider_failure(
                        candidate_summary.provider.as_str(),
                        candidate_summary.configured_model.as_str(),
                        &workflow,
                        &role,
                        &category,
                        severity_for_issue_category(&category),
                        &failure_message,
                        Some(self.health_ttl_seconds()),
                    )
                    .await;
                }
                failures.push(failure_message);
            }
        }

        let Some(chosen_index) = results
            .iter()
            .enumerate()
            .filter(|(_, result)| result.response.is_some())
            .max_by(|(_, left), (_, right)| {
                left.score
                    .partial_cmp(&right.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index)
        else {
            let message = failures
                .last()
                .cloned()
                .unwrap_or_else(|| "LLM orchestration returned no responses".to_string());
            api_issues::observe_orchestration_failure(
                &workflow,
                &role,
                &message,
                json!({
                    "failures": failures.clone(),
                    "attempted_candidate_count": attempted_candidate_ids.len(),
                    "throttled_provider_types": sorted_strings(throttled_provider_types.clone()),
                }),
            )
            .await;
            if should_return_degraded_fallback(
                &request,
                include_configured,
                &workflow,
                &role,
                expected_json,
                &task_tags,
                &prompt_text,
            ) {
                info!(
                    workflow = %workflow,
                    role = %role,
                    "returning Gail degraded safety fallback because every provider failed"
                );
                let degraded = self.degraded_completion_response(
                    request_id,
                    &workflow,
                    &role,
                    &task_tags,
                    &selection_mode,
                    returned_early,
                    early_success_enabled,
                    early_success_settle_seconds,
                    expected_json,
                    &prompt_text,
                    failures,
                    invocation_summaries_from_results(&results),
                    specialist_meta.as_ref(),
                    attempted_candidate_ids.len(),
                    sorted_strings(throttled_provider_types.clone()),
                );
                self.record_completion_interaction(
                    &request,
                    &provider_request,
                    mirrored_prompt_text.as_str(),
                    workflow.as_str(),
                    role.as_str(),
                    &degraded,
                    "degraded",
                )
                .await;
                return Ok(degraded);
            }
            return Err(GailError::upstream(
                "gail",
                orchestration_failure_status(message.as_str()),
                message,
            ));
        };

        let chosen = results.swap_remove(chosen_index);
        let chosen_response = chosen.response.expect("chosen successful result");
        if let Some(key) = session_key.as_deref() {
            crate::agentic::record_session_affinity(key, &chosen.candidate.candidate_id());
        }
        // A tool-call reply is mirrored and recorded as its rendered calls.
        let chosen_reply_text =
            crate::agentic::reply_record_text(&chosen_response.text, chosen_response.tool_calls());
        let selected_summary = chosen
            .candidate
            .summary(Some(chosen_response.model.as_str()));
        let mirror_output = self
            .run_aarnn_output_mirror(
                request_id.as_str(),
                request_id.as_str(),
                workflow.as_str(),
                role.as_str(),
                Some(chosen_response.provider.as_str()),
                Some(chosen_response.model.as_str()),
                provider_request.request_category.as_deref(),
                provider_request.system.as_deref(),
                Some(mirrored_prompt_text.as_str()),
                chosen_reply_text.as_str(),
                &provider_request.messages,
            )
            .await;
        let mirror_input = self.await_aarnn_mirror_task(mirror_input).await;
        let candidate_summaries = std::iter::once((
            selected_summary.clone(),
            chosen.latency_ms,
            chosen.quality,
            chosen.score,
            chosen.error.clone(),
            true,
        ))
        .chain(results.into_iter().map(|result| {
            let summary = result
                .candidate
                .summary(result.response.as_ref().map(|value| value.model.as_str()));
            (
                summary,
                result.latency_ms,
                result.quality,
                result.score,
                result.error,
                result.response.is_some(),
            )
        }))
        .map(
            |(summary, latency_ms, quality, score, error, ok)| CandidateInvocationSummary {
                summary,
                latency_ms,
                quality,
                score,
                status: if ok { "ok" } else { "error" }.to_string(),
                error,
            },
        )
        .collect::<Vec<_>>();

        info!(
            request_id = %request_id,
            workflow = %workflow,
            role = %role,
            provider = %chosen_response.provider,
            model = %chosen_response.model,
            candidate_id = %chosen.candidate.candidate_id(),
            candidate_host = %candidate_host_label(&chosen.candidate),
            returned_early,
            "selected Gail orchestration result"
        );

        let mut text = chosen_response.text.clone();
        let mut provider = chosen_response.provider.clone();
        let mut model = chosen_response.model.clone();
        let mut latency_ms = chosen_response.latency_ms;
        let mut usage = chosen_response.usage.clone();
        let mut raw = chosen_response.raw.clone();
        let mut reasoning_content = chosen_response.reasoning_content.clone();
        let mut finish_reason = chosen_response.finish_reason.clone();
        let mut final_source = "llm".to_string();
        let aarnn_admitted = if let Some(trace) = mirror_output.as_ref() {
            self.aarnn_candidate_admitted(trace).await
        } else {
            false
        };
        // Optionally promote an AARNN candidate reply over the selected LLM
        // candidate when confidence/quality gates pass. A tool-call reply is
        // never replaced by text.
        if let (Some(bridge), Some(output_trace)) = (self.aarnn_bridge(), mirror_output.as_ref())
            && chosen_response.tool_calls().is_none()
            && ((bridge.should_promote_candidate(
                output_trace,
                chosen_response.text.as_str(),
                mirrored_prompt_text.as_str(),
            )) || (aarnn_admitted
                && bridge.should_promote_admitted_candidate(
                    output_trace,
                    chosen_response.text.as_str(),
                    mirrored_prompt_text.as_str(),
                )))
            && let Some(reply_text) = bridge.promoted_reply(output_trace)
        {
            text = reply_text;
            provider = "aarnn".to_string();
            model = bridge.response_model().to_string();
            latency_ms = latency_ms.saturating_add(output_trace.latency_ms);
            usage = None;
            raw = Some(json!({
                "selected_source": "aarnn",
                "aarnn_candidate": output_trace.candidate.clone(),
                "llm_provider": chosen_response.provider,
                "llm_model": chosen_response.model,
                "llm_raw": chosen_response.raw,
            }));
            reasoning_content = None;
            finish_reason = None;
            final_source = "aarnn".to_string();
        }

        let trace = CompletionTrace {
            workflow: workflow.clone(),
            role: role.clone(),
            task_tags: sorted_strings(task_tags),
            selection_mode: selection_mode.clone(),
            returned_early,
            early_success_enabled,
            early_success_settle_seconds,
            selected: selected_summary,
            candidates: candidate_summaries,
            metrics_store_path: self.inner.metrics.path(),
            specialist_engines: specialist_meta
                .as_ref()
                .and_then(|value| serde_json::to_value(value).ok()),
            final_source,
            final_provider: provider.clone(),
            final_model: model.clone(),
            aarnn_mirroring: self
                .aarnn_bridge()
                .map(|bridge| bridge.build_trace(mirror_input.clone(), mirror_output.clone())),
        };

        let completion_response = CompletionResponse {
            request_id,
            text,
            provider,
            model,
            latency_ms,
            processing_time_estimate_ms: None,
            usage,
            trace: Some(trace),
            raw,
            tool_calls: chosen_response.tool_calls.clone(),
            reasoning_content,
            finish_reason,
        };
        self.record_completion_interaction(
            &request,
            &provider_request,
            mirrored_prompt_text.as_str(),
            workflow.as_str(),
            role.as_str(),
            &completion_response,
            "ok",
        )
        .await;
        Ok(completion_response)
    }

    #[allow(clippy::too_many_arguments)]
    fn degraded_completion_response(
        &self,
        request_id: String,
        workflow: &str,
        role: &str,
        task_tags: &HashSet<String>,
        selection_mode: &SelectionMode,
        returned_early: bool,
        early_success_enabled: bool,
        early_success_settle_seconds: f64,
        expected_json: bool,
        prompt_text: &str,
        failures: Vec<String>,
        mut candidate_summaries: Vec<CandidateInvocationSummary>,
        specialist_meta: Option<&SpecialistAnalysisResponse>,
        attempted_candidate_count: usize,
        throttled_provider_types: Vec<String>,
    ) -> CompletionResponse {
        let selected_summary = degraded_candidate_summary(role);
        candidate_summaries.insert(
            0,
            CandidateInvocationSummary {
                summary: selected_summary.clone(),
                latency_ms: Some(0),
                quality: 0.0,
                score: 0.0,
                status: "ok".to_string(),
                error: None,
            },
        );
        let text = degraded_fallback_text(expected_json, workflow, role, prompt_text, &failures);
        let trace = CompletionTrace {
            workflow: workflow.to_string(),
            role: role.to_string(),
            task_tags: sorted_strings(task_tags.clone()),
            selection_mode: selection_mode.clone(),
            returned_early,
            early_success_enabled,
            early_success_settle_seconds,
            selected: selected_summary,
            candidates: candidate_summaries,
            metrics_store_path: self.inner.metrics.path(),
            specialist_engines: specialist_meta.and_then(|value| serde_json::to_value(value).ok()),
            final_source: "degraded_policy".to_string(),
            final_provider: "gail".to_string(),
            final_model: "degraded_safety".to_string(),
            aarnn_mirroring: None,
        };
        CompletionResponse {
            request_id,
            text,
            provider: "gail".to_string(),
            model: "degraded_safety".to_string(),
            latency_ms: 0,
            processing_time_estimate_ms: None,
            usage: None,
            trace: Some(trace),
            raw: Some(json!({
                "selected_source": "degraded_policy",
                "reason": "all_provider_candidates_failed",
                "attempted_candidate_count": attempted_candidate_count,
                "throttled_provider_types": throttled_provider_types,
                "failures": failures,
                "safety_action": "hold_no_trade",
            })),
            tool_calls: None,
            reasoning_content: None,
            finish_reason: None,
        }
    }

    pub async fn transcribe(
        &self,
        provider: String,
        model: Option<String>,
        api_key: Option<String>,
        access_token: Option<String>,
        base_url: Option<String>,
        input: TranscriptionInput,
    ) -> Result<TranscriptionResponse> {
        // Same endpoint policy as completions (GAIL-G01): refuse before
        // uploading, and keep server-held keys off caller endpoints.
        let base_url = self.admit_request_endpoint(base_url.as_deref())?;
        let caller_endpoint = self.is_caller_endpoint(provider.as_str(), base_url.as_deref());
        let profile = ProviderProfile {
            name: provider.clone(),
            provider_type: provider,
            model,
            api_key,
            access_token,
            base_url,
            roles: Vec::new(),
            specialties: Vec::new(),
            weight: 0.0,
            preferred: true,
            source: Some("request_transcribe".to_string()),
            caller_endpoint,
            ..ProviderProfile::default()
        };
        let adapter = build_adapter(self.inner.client.clone(), &profile)?;
        let response = adapter.transcribe(&input).await?;
        Ok(TranscriptionResponse {
            request_id: Uuid::new_v4().to_string(),
            text: response.text,
            provider: response.provider,
            model: response.model,
            latency_ms: response.latency_ms,
            usage: response.usage,
        })
    }

    pub async fn analyze_neuromorphic(
        &self,
        request: NeuromorphicAnalyzeRequest,
    ) -> Result<SpecialistAnalysisResponse> {
        let processing_time_estimate_ms =
            self.inner.metrics.ai_response_time_estimate_ms("snn").await;
        let started = Instant::now();
        let mut response = analyze_specialist_engines(&self.inner.specialists, &request).await;
        let latency_ms = started.elapsed().as_millis() as u64;
        let _ = self
            .inner
            .metrics
            .record_ai_response_time("snn", latency_ms, true)
            .await;
        response.processing_time_estimate_ms = processing_time_estimate_ms;
        Ok(response)
    }

    pub async fn predict_neuromorphic(
        &self,
        request: NeuromorphicPredictRequest,
    ) -> Result<NeuromorphicPredictResponse> {
        let processing_time_estimate_ms =
            self.inner.metrics.ai_response_time_estimate_ms("snn").await;
        let started = Instant::now();
        let result = match self.select_specialist(request.engine_name.as_deref()) {
            Ok(engine) => engine.predict_request(&request).await,
            Err(error) => Err(error),
        };
        let latency_ms = started.elapsed().as_millis() as u64;
        let _ = self
            .inner
            .metrics
            .record_ai_response_time("snn", latency_ms, result.is_ok())
            .await;
        result.map(|mut response| {
            response.processing_time_estimate_ms = processing_time_estimate_ms;
            response
        })
    }

    pub fn encode_aer(&self, request: AerEncodeRequest) -> Result<AerEncodeResponse> {
        let ts_us = request.ts_us.unwrap_or(0);
        let request_events_snapshot = request.events.clone();
        let request_spikes_snapshot = request.spikes.clone();
        let events = if let Some(events) = request.events {
            events
        } else {
            aer::spikes_to_events(
                ts_us,
                request.base_addr,
                &request.spikes.unwrap_or_default(),
            )
        };
        let payload = aer::encode_events(&events);
        let payload_hex = aer::payload_hex(&payload);
        self.log_aer_encode_audit(
            ts_us,
            request.base_addr,
            request_events_snapshot.as_deref(),
            request_spikes_snapshot.as_deref(),
            events.as_slice(),
            payload_hex.as_str(),
        );
        Ok(AerEncodeResponse {
            payload_hex,
            event_count: events.len(),
        })
    }

    pub fn decode_aer(&self, request: AerDecodeRequest) -> Result<AerDecodeResponse> {
        let payload_hex_snapshot = request.payload_hex.clone();
        let base_addr_snapshot = request.base_addr;
        let length_snapshot = request.length;
        let payload = hex::decode(request.payload_hex)
            .map_err(|error| GailError::bad_request(error.to_string()))?;
        let events = aer::decode_events(&payload)?;
        let spikes = match (request.base_addr, request.length) {
            (Some(base_addr), Some(length)) => aer::decode_spikes(&payload, base_addr, length)?,
            (Some(base_addr), None) => aer::decode_spikes_auto(&payload, base_addr)?,
            (None, Some(length)) => {
                let base_addr = events.first().map(|event| event.addr).unwrap_or_default();
                aer::decode_spikes(&payload, base_addr, length)?
            }
            (None, None) => {
                let base_addr = events.first().map(|event| event.addr).unwrap_or_default();
                aer::decode_spikes_auto(&payload, base_addr)?
            }
        };
        self.log_aer_decode_audit(
            payload_hex_snapshot.as_str(),
            base_addr_snapshot,
            length_snapshot,
            events.as_slice(),
            spikes.as_slice(),
        );
        Ok(AerDecodeResponse { events, spikes })
    }

    pub async fn orchestration_status_value(
        &self,
        candidate_limit: usize,
        probe_engines: bool,
        probe_providers: bool,
    ) -> Value {
        let providers = self.provider_summaries(probe_providers).await;
        let engines = specialist_engine_summaries(
            &self.inner.config,
            self.inner.client.clone(),
            probe_engines,
        )
        .await;
        let metrics = self.inner.metrics.summary(candidate_limit.max(1)).await;
        let processing_time_estimate_ms =
            self.inner.metrics.ai_response_time_estimate_ms("all").await;
        let endpoint_telemetry =
            summarize_endpoint_telemetry(&self.inner.metrics.summary(256).await.candidates);
        let dispatch_load = self.dispatch_load_snapshot().await;
        let api_issues = api_issues::snapshot().await;
        let model_inventory = self.first_ollama_inventory().await;
        let routing_profiles_path = resolve_routing_profiles_path(None::<&std::path::Path>)
            .ok()
            .map(|path| path.display().to_string());
        let routing_profiles_version = default_routing_profiles().version;
        let aarnn_bridge = AarnnMirrorClient::status(&self.inner.config, &self.inner.specialists);
        let nmc_telemetry = if let Some(client) = self.nmc_telemetry() {
            serde_json::to_value(client.status().await).unwrap_or(Value::Null)
        } else {
            serde_json::to_value(NmcTelemetryClient::status_from_config(&self.inner.config))
                .unwrap_or(Value::Null)
        };
        json!({
            "enabled": self.inner.config.orchestration.enabled,
            "routing_profiles_path": routing_profiles_path,
            "routing_profiles_version": routing_profiles_version,
            "selection_mode": self.selection_mode(),
            "max_parallel_candidates": self.max_parallel_candidates(),
            "adaptive_race_window_seed_ms": adaptive_race_window_seed_ms(),
            "adaptive_max_raced_candidates_seed":
                adaptive_race_candidate_seed(self.max_parallel_candidates()),
            "default_provider_concurrency_seed": default_provider_concurrency_seed(),
            "interactive_pool_max_in_flight": self.inner.config.orchestration.interactive_pool_max_in_flight,
            "solver_pool_max_in_flight": self.inner.config.orchestration.solver_pool_max_in_flight,
            "trading_pool_max_in_flight": self.inner.config.orchestration.trading_pool_max_in_flight,
            "workload_pool_wait_timeout_ms": self.workload_pool_wait_timeout_ms(),
            "interactive_pool_wait_timeout_ms": self.workload_pool_wait_timeout_ms_for(WorkloadClass::Interactive),
            "solver_pool_wait_timeout_ms": self.workload_pool_wait_timeout_ms_for(WorkloadClass::Solver),
            "trading_pool_wait_timeout_ms": self.workload_pool_wait_timeout_ms_for(WorkloadClass::Trading),
            "health_ttl_seconds": self.health_ttl_seconds(),
            "interactive_model_floor_b": self.model_floor_b(WorkloadClass::Interactive),
            "solver_model_floor_b": self.model_floor_b(WorkloadClass::Solver),
            "strict_no_downgrade": self.strict_no_downgrade(),
            "provider_count": providers.len(),
            "providers": providers,
            "engine_count": engines.len(),
            "engines": engines,
            "aarnn_bridge": aarnn_bridge,
            "nmc_telemetry": nmc_telemetry,
            "metrics": metrics,
            "ai_response_times": self.inner.metrics.ai_response_time_summary().await,
            "processing_time_estimate_ms": processing_time_estimate_ms,
            "dispatch_load": dispatch_load,
            "endpoint_telemetry": {
                "count": endpoint_telemetry.len(),
                "candidates": endpoint_telemetry,
            },
            "api_issues": api_issues,
            "model_inventory": model_inventory,
        })
    }

    async fn provider_summaries(&self, probe_health: bool) -> Vec<Value> {
        let profiles = self.inner.config.providers.clone();
        let mut join_set = JoinSet::new();
        for (index, profile) in profiles.into_iter().enumerate() {
            let client = self.inner.client.clone();
            // As in `probe_health`: do not queue a completion probe behind
            // Gail's own work on a local llama.cpp host, and do not record
            // the timeout that it would produce.
            let maintenance = self
                .inner
                .advisor_maintenance
                .exclusion_for_profile(&profile)
                .map(|excluded| ProviderHealth {
                    ok: false,
                    message: Some(excluded.message()),
                    mode: Some("maintenance".to_string()),
                    ..ProviderHealth::default()
                });
            let busy_health = if maintenance.is_some() {
                maintenance
            } else if probe_health {
                self.busy_local_llamacpp_health_if_in_flight(&ProviderCandidate::from_profile(
                    profile.clone(),
                ))
                .await
            } else {
                None
            };
            join_set.spawn(async move {
                let provider_type = normalize_provider_type(profile.provider_type.as_str());
                let mut probed_health = None;
                let health = if let Some(busy) = busy_health {
                    json!(busy)
                } else if probe_health {
                    match build_adapter(client, &profile) {
                        Ok(adapter) => {
                            match adapter
                                .health(Some(provider_health_timeout_seconds()))
                                .await
                            {
                                Ok(status) => {
                                    probed_health = Some(status.clone());
                                    json!(status)
                                }
                                Err(error) => {
                                    let status = ProviderHealth {
                                        ok: false,
                                        message: Some(error.to_string()),
                                        ..ProviderHealth::default()
                                    };
                                    probed_health = Some(status.clone());
                                    json!(status)
                                }
                            }
                        }
                        Err(error) => {
                            let status = ProviderHealth {
                                ok: false,
                                message: Some(error.to_string()),
                                ..ProviderHealth::default()
                            };
                            probed_health = Some(status.clone());
                            json!(status)
                        }
                    }
                } else {
                    Value::Null
                };
                let metrics_probe = probed_health.map(|status| (profile.clone(), status));
                (
                    index,
                    json!({
                        "name": profile.name,
                        "provider": provider_type,
                        "model": profile.model,
                        "source": profile.source,
                        "roles": profile.roles,
                        "specialties": profile.specialties,
                        "weight": profile.weight,
                        "preferred": profile.preferred,
                        "base_url": profile.base_url,
                        "host_group": profile.host_group,
                        "max_concurrent_requests": profile.max_concurrent_requests,
                        "resource_cost_cpu": profile.resource_cost_cpu,
                        "resource_cost_ram_mb": profile.resource_cost_ram_mb,
                        "resource_cost_vram_mb": profile.resource_cost_vram_mb,
                        "host_cpu_budget": profile.host_cpu_budget,
                        "host_ram_budget_mb": profile.host_ram_budget_mb,
                        "host_vram_budget_mb": profile.host_vram_budget_mb,
                        "nmc_agent_id": profile.nmc_agent_id,
                        "nmc_host": profile.nmc_host,
                        "health": health,
                    }),
                    metrics_probe,
                )
            });
        }
        let mut ordered: Vec<(usize, Value, Option<(ProviderProfile, ProviderHealth)>)> =
            Vec::new();
        while let Some(result) = join_set.join_next().await {
            match result {
                Ok(item) => ordered.push(item),
                Err(error) => {
                    tracing::warn!(error = %error, "provider summary task failed");
                }
            }
        }
        ordered.sort_by_key(|(index, _, _)| *index);
        // Network probes run concurrently, but metrics writes must be ordered:
        // each persistence operation snapshots the store, so concurrent writes
        // can otherwise overwrite a just-recorded health recovery.
        for (_, _, probe) in &ordered {
            let Some((profile, status)) = probe else {
                continue;
            };
            let candidate = ProviderCandidate::from_profile(profile.clone());
            let _ = self
                .inner
                .metrics
                .record_health(
                    &candidate.summary(None),
                    HealthBucket {
                        ok: Some(status.ok),
                        mode: status.mode.clone(),
                        checked_at: None,
                        latency_ms: status.latency_ms,
                        message: status.message.clone(),
                    },
                )
                .await;
        }
        ordered.into_iter().map(|(_, value, _)| value).collect()
    }

    async fn first_ollama_inventory(&self) -> Value {
        for profile in &self.inner.config.providers {
            if normalize_provider_type(profile.provider_type.as_str()) != "ollama" {
                continue;
            }
            if let Ok(adapter) = build_adapter(self.inner.client.clone(), profile)
                && let Some(inventory) = adapter.ollama_inventory(&self.inner.config).await
            {
                return serde_json::to_value(inventory).unwrap_or(Value::Null);
            }
        }
        Value::Null
    }

    pub(crate) async fn spawn_aarnn_mirror(
        &self,
        exchange: AarnnMirrorExchange,
    ) -> Option<oneshot::Receiver<crate::models::AarnnMirrorInvocationTrace>> {
        // Classifier examples may contain hostile material; never use them as learning input.
        // Teacher traffic never reaches the shared AARNN network either.
        if crate::governance::is_assessment()
            || crate::business_context::learning_suppressed()
            || crate::teacher_gateway::is_teacher_traffic()
        {
            return None;
        }
        let bridge = self.inner.aarnn_bridge.clone()?;
        // Respect per-direction toggles so input/output mirroring can be tuned
        // independently without changing orchestration call sites.
        let should_mirror = match exchange.direction {
            AarnnMirrorDirection::Input => bridge.should_mirror_input(),
            AarnnMirrorDirection::Output => bridge.should_mirror_output(),
        };
        if !should_mirror {
            return None;
        }
        bridge.enqueue(exchange, true).await
    }

    pub(crate) async fn await_aarnn_mirror_task(
        &self,
        task: Option<oneshot::Receiver<crate::models::AarnnMirrorInvocationTrace>>,
    ) -> Option<crate::models::AarnnMirrorInvocationTrace> {
        let task = task?;
        // Bounded wait keeps completion latency predictable; if the mirror path
        // is slow, Gail returns without blocking the main LLM response path.
        let wait_timeout = self
            .aarnn_bridge()
            .map(|bridge| bridge.candidate_wait_timeout())
            .unwrap_or_else(|| Duration::from_millis(0));
        if wait_timeout.is_zero() {
            return None;
        }
        match tokio::time::timeout(wait_timeout, task).await {
            Ok(Ok(trace)) => Some(trace),
            Ok(Err(error)) => {
                tracing::warn!(error = %error, "AARNN mirror receiver dropped");
                None
            }
            Err(_) => None,
        }
    }

    async fn aarnn_candidate_admitted(
        &self,
        trace: &crate::models::AarnnMirrorInvocationTrace,
    ) -> bool {
        if !self.inner.config.comparative_validation.enabled {
            return false;
        }
        let Some(dsn) = self.inner.postgres_dsn.as_deref() else {
            return false;
        };
        let Some(bridge) = self.aarnn_bridge() else {
            return false;
        };
        admitted_for_kind(
            dsn,
            "aarnn",
            trace.endpoint.as_str(),
            bridge.response_model(),
            self.inner
                .config
                .comparative_validation
                .admission_ttl_seconds,
        )
        .await
        .unwrap_or_else(|error| {
            tracing::debug!(error = %error, "AARNN comparative admission lookup failed");
            false
        })
    }

    pub(crate) async fn run_aarnn_output_mirror(
        &self,
        request_id: &str,
        conversation_id: &str,
        workflow: &str,
        role: &str,
        provider: Option<&str>,
        model: Option<&str>,
        request_category: Option<&str>,
        system: Option<&str>,
        prompt_text: Option<&str>,
        text: &str,
        messages: &[crate::models::ChatMessage],
    ) -> Option<crate::models::AarnnMirrorInvocationTrace> {
        // Output mirroring reuses the same exchange builder used by input
        // mirroring so both directions carry identical metadata contracts.
        self.await_aarnn_mirror_task(
            self.spawn_aarnn_mirror(self.build_aarnn_exchange(
                request_id,
                conversation_id,
                workflow,
                role,
                AarnnMirrorDirection::Output,
                provider,
                model,
                request_category,
                system,
                prompt_text,
                text,
                messages,
            ))
            .await,
        )
        .await
    }

    pub(crate) fn build_aarnn_exchange(
        &self,
        request_id: &str,
        conversation_id: &str,
        workflow: &str,
        role: &str,
        direction: AarnnMirrorDirection,
        provider: Option<&str>,
        model: Option<&str>,
        request_category: Option<&str>,
        system: Option<&str>,
        prompt_text: Option<&str>,
        text: &str,
        messages: &[crate::models::ChatMessage],
    ) -> AarnnMirrorExchange {
        // Canonical map from orchestration context into bridge exchange fields.
        AarnnMirrorExchange {
            request_id: request_id.to_string(),
            conversation_id: conversation_id.to_string(),
            workflow: workflow.to_string(),
            role: role.to_string(),
            direction,
            provider: provider.map(ToOwned::to_owned),
            model: model.map(ToOwned::to_owned),
            request_category: request_category.map(ToOwned::to_owned),
            system: system.map(ToOwned::to_owned),
            prompt_text: prompt_text.map(ToOwned::to_owned),
            text: text.to_string(),
            message_roles: messages
                .iter()
                .map(|message| message.role.clone())
                .collect(),
        }
    }

    pub(crate) async fn record_llm_interaction(&self, mut record: LlmLedgerRecord) {
        // Aria owns the redacted decision audit. Assessment prompts must not enter
        // Gail's content logs, comparative validation or asynchronous training ledger.
        // Teacher answers must never become training data themselves.
        if crate::governance::is_assessment()
            || crate::business_context::learning_suppressed()
            || crate::teacher_gateway::is_teacher_traffic()
        {
            return;
        }
        crate::llm_ledger::apply_ledger_annotation(&mut record);
        if !self.audit_logging().store_llm_content
            && !self
                .inner
                .config
                .comparative_validation
                .retain_content_for_validation
        {
            record.prompt_text = summarize_llm_content(&record.prompt_text);
            record.system_prompt = record.system_prompt.as_deref().map(summarize_llm_content);
            record.response_text = record.response_text.as_deref().map(summarize_llm_content);
        }
        self.log_llm_audit_record(&record);
        if let Some(ledger) = self.llm_ledger() {
            ledger.record(record).await;
        }
    }

    async fn record_completion_interaction(
        &self,
        request: &CompletionRequest,
        provider_request: &ProviderCompletionRequest,
        prompt_text: &str,
        workflow: &str,
        role: &str,
        response: &CompletionResponse,
        status: &str,
    ) {
        if crate::business_context::learning_suppressed() {
            return;
        }
        let final_source = response
            .trace
            .as_ref()
            .map(|trace| trace.final_source.clone());
        let inline_delivery = response
            .trace
            .as_ref()
            .and_then(|trace| trace.aarnn_mirroring.as_ref())
            .map(|mirror| {
                crate::aarnn_bridge::inline_delivery_metadata(
                    mirror.input.as_ref(),
                    mirror.output.as_ref(),
                )
            });
        let aarnn_evaluation = response
            .trace
            .as_ref()
            .and_then(|trace| trace.aarnn_mirroring.as_ref())
            .and_then(|mirror| mirror.output.as_ref())
            .and_then(|output| {
                self.aarnn_bridge().map(|bridge| {
                    serde_json::to_value(bridge.evaluate_candidate(
                        output,
                        response.text.as_str(),
                        prompt_text,
                    ))
                    .unwrap_or(Value::Null)
                })
            });
        self.record_llm_interaction(LlmLedgerRecord {
            request_id: response.request_id.clone(),
            conversation_id: response.request_id.clone(),
            workflow: workflow.to_string(),
            role: role.to_string(),
            provider_requested: request
                .preferred_provider
                .clone()
                .or_else(|| Some(provider_request.provider.clone())),
            model_requested: request
                .preferred_model
                .clone()
                .or_else(|| provider_request.model.clone()),
            provider_resolved: Some(response.provider.clone()),
            model_resolved: Some(response.model.clone()),
            request_category: provider_request
                .request_category
                .clone()
                .or_else(|| request.request_category.clone()),
            system_prompt: provider_request.system.clone(),
            prompt_text: prompt_text.to_string(),
            response_text: Some(crate::agentic::reply_record_text(
                &response.text,
                response.tool_calls.as_deref(),
            )),
            message_roles: provider_request
                .messages
                .iter()
                .map(|message| message.role.clone())
                .collect(),
            status: status.to_string(),
            error_text: None,
            latency_ms: Some(response.latency_ms),
            usage: response
                .usage
                .as_ref()
                .and_then(|value| serde_json::to_value(value).ok()),
            raw: response.raw.clone(),
            metadata: Some(json!({
                "source": "orchestrated_complete",
                "request_max_tokens": provider_request.max_tokens,
                "request_temperature": provider_request.temperature,
                "selection_mode": response.trace.as_ref().map(|trace| trace.selection_mode.clone()),
                "final_source": final_source,
                "aarnn_evaluation": aarnn_evaluation,
                (crate::aarnn_bridge::INLINE_DELIVERY_METADATA_KEY): inline_delivery,
            })),
            created_ts: current_ts(),
        })
        .await;
    }

    fn matching_token<'a>(
        &'a self,
        headers: &HeaderMap,
        required_scope: &str,
    ) -> Option<&'a ApiTokenConfig> {
        let header = headers.get(AUTHORIZATION)?.to_str().ok()?;
        let token = header.strip_prefix("Bearer ")?.trim();
        if token.is_empty() {
            return None;
        }
        self.inner.config.security.api_tokens.iter().find(|config| {
            crate::advisor_maintenance::token_matches(&config.token, token)
                && (config.scopes.is_empty()
                    || config
                        .scopes
                        .iter()
                        .any(|scope| scope == "*" || scope.eq_ignore_ascii_case(required_scope)))
        })
    }

    fn build_candidates(
        &self,
        request: &CompletionRequest,
        include_configured: bool,
    ) -> Vec<ProviderCandidate> {
        let mut candidates = Vec::new();
        let mut skip_configured_ollama_profiles = false;
        if let Some(provider) = request.preferred_provider.as_ref() {
            let normalized_provider = normalize_provider_type(provider);
            let has_request_endpoint_override =
                has_usable_value(request.preferred_api_key.as_deref())
                    || has_usable_value(request.preferred_access_token.as_deref())
                    || has_usable_value(request.base_url.as_deref());
            let configured_pool_requested =
                should_include_configured_candidates(include_configured, request, true);
            let skip_implicit_configured_request_candidate = configured_pool_requested
                // Credentials supplied by an OpenAI-compatible client are
                // often generic gateway credentials (Refiner does this for
                // local models).  An explicit base URL is the actual
                // endpoint override; keep the configured model contract when
                // only those credentials are present.
                && !has_usable_value(request.base_url.as_deref())
                && configured_model_matches_request(
                    &self.inner.config,
                    provider,
                    request.preferred_model.as_deref(),
                );
            let skip_implicit_ollama_request_candidate = include_configured
                && normalized_provider == "ollama"
                && !has_request_endpoint_override;
            let request_model_allowed = request_candidate_model_allowed(
                &self.inner.config,
                provider,
                request.preferred_model.as_deref(),
            );
            if request_model_allowed
                && !skip_implicit_ollama_request_candidate
                && !skip_implicit_configured_request_candidate
            {
                candidates.push(self.request_candidate(
                    provider,
                    request.preferred_model.clone(),
                    request.preferred_api_key.clone(),
                    request.preferred_access_token.clone(),
                    request.base_url.clone(),
                    true,
                    "request_primary",
                ));
            } else if !request_model_allowed {
                tracing::warn!(
                    provider = %provider,
                    requested_model = ?request.preferred_model,
                    "ignoring unconfigured Ollama request model; using configured provider profiles"
                );
                skip_configured_ollama_profiles = include_configured
                    && normalized_provider == "ollama"
                    && !has_request_endpoint_override;
            } else {
                tracing::debug!(
                    provider = %provider,
                    requested_model = ?request.preferred_model,
                    configured_match = skip_implicit_configured_request_candidate,
                    "skipping implicit request model candidate in configured-pool mode"
                );
            }
        }
        if let Some(provider) = request.fallback_provider.as_ref() {
            if request_candidate_model_allowed(
                &self.inner.config,
                provider,
                request.fallback_model.as_deref(),
            ) {
                candidates.push(self.request_candidate(
                    provider,
                    request.fallback_model.clone(),
                    request.fallback_api_key.clone(),
                    request.fallback_access_token.clone(),
                    request.base_url.clone(),
                    false,
                    "request_fallback",
                ));
            } else {
                tracing::warn!(
                    provider = %provider,
                    requested_model = ?request.fallback_model,
                    "ignoring unconfigured Ollama fallback model; using configured provider profiles"
                );
            }
        }
        let include_configured_fallback = should_include_configured_candidates(
            include_configured,
            request,
            !candidates.is_empty(),
        );
        if include_configured_fallback {
            let requested_provider = request
                .preferred_provider
                .as_deref()
                .map(normalize_provider_type);
            let requested_model = request
                .preferred_model
                .as_deref()
                .map(str::trim)
                .filter(|model| !model.is_empty() && !model.eq_ignore_ascii_case("default"));
            let exact_model_routing = requested_provider
                .as_deref()
                .is_some_and(|provider| provider == "openai");
            candidates.extend(
                self.inner
                    .config
                    .providers
                    .iter()
                    .filter(|profile| {
                        // An explicit provider/model route names a concrete
                        // model contract. Do not let an unrelated configured
                        // model win merely because it is faster; in
                        // particular, gail-inhouse must never silently fall
                        // back to a Qwen profile. Matching endpoint replicas
                        // remain eligible and are ranked by live health and
                        // historical throughput.
                        let provider_matches = !exact_model_routing
                            || requested_provider.as_deref().is_none_or(|provider| {
                                normalize_provider_type(profile.provider_type.as_str()) == provider
                            });
                        let model_matches = !exact_model_routing
                            || requested_model.is_none_or(|model| {
                                profile.model.as_deref().is_some_and(|configured| {
                                    configured.eq_ignore_ascii_case(model)
                                })
                            });
                        !(skip_configured_ollama_profiles
                            && normalize_provider_type(profile.provider_type.as_str()) == "ollama")
                            && provider_matches
                            && model_matches
                    })
                    .cloned()
                    .map(ProviderCandidate::from_profile),
            );
            if skip_configured_ollama_profiles {
                tracing::info!(
                    requested_provider = ?request.preferred_provider,
                    requested_model = ?request.preferred_model,
                    "skipping configured Ollama profiles for unconfigured explicit Ollama request"
                );
            }
            let prefer_ollama_family = request
                .preferred_provider
                .as_deref()
                .map(normalize_provider_type)
                .is_some_and(|provider| provider == "ollama");
            let append_ollama_fallback = request.preferred_provider.is_none()
                || (prefer_ollama_family && candidates.is_empty());
            if append_ollama_fallback {
                append_local_ollama_fallback_candidate(&mut candidates);
            }
        }
        dedupe_candidates(candidates)
            .into_iter()
            .filter(provider_candidate_is_usable)
            // A planned maintenance window: expected-absent, so skipped
            // without a timeout or a health penalty.
            .filter(|candidate| {
                !self
                    .inner
                    .advisor_maintenance
                    .excludes_profile(&candidate.profile)
            })
            .collect()
    }

    async fn retain_admitted_dynamic_candidates(
        &self,
        request: &CompletionRequest,
        candidates: &mut Vec<ProviderCandidate>,
    ) {
        // Explicit model requests still need the same comparative admission
        // and readiness gate as implicit routing when they name the trained
        // model.  Otherwise the configured replica list can send the request
        // to a stale/unavailable endpoint (for example SM00:18081) before it
        // ever reaches the currently promoted target.  Keep the historical
        // test/dev behaviour for requests without a durable active snapshot:
        // there is no admission record to consult in that case.
        let explicit_trained_request = request.preferred_model.as_deref().is_some_and(|model| {
            candidates.iter().any(|candidate| {
                is_trained_llamacpp_profile(&candidate.profile)
                    && candidate
                        .profile
                        .model
                        .as_deref()
                        .is_some_and(|configured| configured.eq_ignore_ascii_case(model))
            })
        });
        if !self.inner.config.comparative_validation.enabled
            || (request.preferred_model.is_some() && !explicit_trained_request)
        {
            return;
        }
        let Some(dsn) = self.inner.postgres_dsn.as_deref() else {
            if explicit_trained_request {
                return;
            }
            candidates.retain(|candidate| !is_trained_llamacpp_profile(&candidate.profile));
            return;
        };
        let Some(model_version) = active_snapshot_id_for_routing(&self.inner.config) else {
            if explicit_trained_request {
                return;
            }
            candidates.retain(|candidate| !is_trained_llamacpp_profile(&candidate.profile));
            return;
        };
        let admissions = match admitted_for_model(
            dsn,
            model_version.as_str(),
            self.inner
                .config
                .comparative_validation
                .admission_ttl_seconds,
        )
        .await
        {
            Ok(admissions) => admissions,
            Err(error) => {
                tracing::warn!(error = %error, "comparative admission lookup failed; keeping dynamic providers out of generic routing");
                candidates.retain(|candidate| !is_trained_llamacpp_profile(&candidate.profile));
                return;
            }
        };
        let before = candidates.len();
        let dynamic_before = candidates
            .iter()
            .filter(|candidate| is_trained_llamacpp_profile(&candidate.profile))
            .count();
        candidates.retain(|candidate| {
            if !is_trained_llamacpp_profile(&candidate.profile) {
                return true;
            }
            admissions.iter().any(|admission| {
                admission.kind == "trained"
                    && admission_model_matches(
                        admission.model.as_str(),
                        candidate.profile.model.as_deref().unwrap_or_default(),
                    )
                    && candidate
                        .profile
                        .base_url
                        .as_deref()
                        .is_some_and(|endpoint| {
                            admission_endpoint_matches(admission.endpoint.as_str(), endpoint)
                        })
            })
        });
        let admitted = candidates
            .iter()
            .filter(|candidate| is_trained_llamacpp_profile(&candidate.profile))
            .count()
            .min(dynamic_before);
        tracing::info!(
            model_version,
            admitted_dynamic_candidates = admitted,
            removed_dynamic_candidates = before.saturating_sub(candidates.len()),
            "applied comparative provider admission"
        );
    }

    fn request_candidate(
        &self,
        provider: &str,
        model: Option<String>,
        api_key: Option<String>,
        access_token: Option<String>,
        base_url: Option<String>,
        preferred: bool,
        source: &str,
    ) -> ProviderCandidate {
        // `base_url` was admitted in `complete`. Server-held credentials may
        // follow it only when it is a configured endpoint of this type.
        let caller_endpoint = self.is_caller_endpoint(provider, base_url.as_deref());
        ProviderCandidate::from_profile(ProviderProfile {
            name: provider.trim().to_string(),
            provider_type: provider.trim().to_string(),
            model,
            api_key,
            access_token,
            base_url,
            roles: Vec::new(),
            specialties: Vec::new(),
            weight: if preferred { 0.4 } else { 0.0 },
            preferred,
            source: Some(source.to_string()),
            caller_endpoint,
            ..ProviderProfile::default()
        })
    }

    #[allow(clippy::too_many_arguments)] // The router passes request identity and existing ranking context.
    async fn rank_candidate(
        &self,
        candidate: ProviderCandidate,
        _request_id: &str,
        source: &str,
        request_profile: &str,
        workflow: &str,
        role: &str,
        request_category: Option<&str>,
        task_tags: &HashSet<String>,
    ) -> RankedCandidate {
        let candidate_id = candidate.candidate_id();
        let overlap = task_tags.intersection(&candidate.specialties).count() as f64;
        let role_score = if candidate.roles.is_empty() {
            0.0
        } else if candidate.roles.contains(role) {
            0.6
        } else {
            -0.9
        };
        let health = if is_ollama_candidate(&candidate)
            && self
                .inner
                .metrics
                .candidate_in_health_backoff(
                    candidate_id.as_str(),
                    &["ollama_saturated"],
                    ollama_saturation_backoff_seconds(),
                )
                .await
        {
            ProviderHealth {
                ok: false,
                status_code: None,
                latency_ms: None,
                message: Some("local Ollama is saturated; waiting before retry".to_string()),
                mode: Some("ollama_saturated".to_string()),
            }
        } else if candidate_uses_provider_family_backoff(&candidate)
            && self
                .inner
                .metrics
                .provider_in_health_backoff(
                    candidate.provider_type.as_str(),
                    &["quota", "upstream", "timeout"],
                    self.health_ttl_seconds(),
                )
                .await
        {
            ProviderHealth {
                ok: false,
                status_code: None,
                latency_ms: None,
                message: Some("provider family is in cached runtime backoff".to_string()),
                mode: Some("provider_backoff".to_string()),
            }
        } else {
            self.probe_health(&candidate).await
        };
        let nmc_signal = self.nmc_signal_for_candidate(&candidate).await;
        let nmc_constrained = nmc_signal.as_ref().is_some_and(|signal| signal.constrained);
        let nmc_pressure_penalty = nmc_signal
            .as_ref()
            .map(|signal| signal.pressure_ratio.clamp(0.0, 2.5) * 1.35)
            .unwrap_or(0.0);
        let nmc_hard_limit_penalty = if nmc_constrained { 2.8 } else { 0.0 };
        let load = self.load_snapshot(&candidate).await;
        let usage_penalty = self
            .inner
            .metrics
            .recent_usage_penalty(
                candidate_id.as_str(),
                workflow,
                role,
                candidate.usage_penalty_decay_seconds,
            )
            .await;
        let resource_penalty =
            (load.candidate_limit_ratio * 1.1) + (load.host_budget_ratio.clamp(0.0, 2.0) * 1.2);
        let hard_limit_penalty = if load.candidate_limit_reached || load.host_budget_reached {
            2.4
        } else {
            0.0
        };
        let health_ok = health.ok
            && !load.candidate_limit_reached
            && !load.host_budget_reached
            && !nmc_constrained;
        let health_mode = if nmc_constrained {
            Some("nmc_constrained".to_string())
        } else if !health_ok && health.ok {
            Some("resource_saturated".to_string())
        } else {
            health.mode.clone()
        };
        let health_score = if health_ok { 0.4 } else { -1.4 };
        let preferred_score = if candidate.preferred { 0.7 } else { 0.0 };
        let metrics_bonus = self
            .inner
            .metrics
            .score_bonus_for_context(
                candidate_id.as_str(),
                source,
                request_profile,
                workflow,
                role,
                request_category,
            )
            .await;
        let generation_tokens_per_second = self
            .inner
            .metrics
            .generation_tokens_per_second_for_context(
                candidate_id.as_str(),
                source,
                request_profile,
                workflow,
                role,
                request_category,
            )
            .await;
        // Prefer the largest configured model when candidates are otherwise
        // comparable. Persistent source/profile latency and queue metrics are
        // deliberately allowed to outweigh this bonus when the large model
        // is busy or too slow for this workload.
        let model_size_bonus = parse_model_size_billions(candidate.configured_model.as_str())
            .map(|size| (size.ln_1p() / 3.6).clamp(0.0, 1.0) * 0.65)
            .unwrap_or(0.0);
        let base_score = candidate.weight
            + candidate.priority_bias
            + (overlap * 0.85)
            + role_score
            + health_score
            + preferred_score
            + metrics_bonus
            + model_size_bonus
            - usage_penalty
            - resource_penalty
            - hard_limit_penalty
            - nmc_pressure_penalty
            - nmc_hard_limit_penalty;
        #[cfg(feature = "elm")]
        let score = self
            .routing_elm_score(
                _request_id,
                workflow.eq_ignore_ascii_case("trading")
                    || request_profile.eq_ignore_ascii_case("trading")
                    || source.eq_ignore_ascii_case("gail_trading")
                    || request_category
                        .is_some_and(|category| category.eq_ignore_ascii_case("trading_advisory")),
                &candidate,
                base_score,
                overlap,
                role_score,
                health_score,
                preferred_score,
                metrics_bonus,
                model_size_bonus,
                usage_penalty,
                resource_penalty,
                nmc_pressure_penalty,
                nmc_constrained,
                load.candidate_limit_ratio,
                load.host_budget_ratio,
                load.candidate_in_flight
                    .saturating_add(load.candidate_waiting),
                health.latency_ms,
                health_ok,
                generation_tokens_per_second,
            )
            .await;
        #[cfg(not(feature = "elm"))]
        let score = base_score;
        RankedCandidate {
            health_ok,
            health_mode,
            generation_tokens_per_second,
            score,
            candidate,
        }
    }

    #[cfg(feature = "elm")]
    #[allow(clippy::too_many_arguments)]
    async fn routing_elm_score(
        &self,
        request_id: &str,
        trading_context: bool,
        candidate: &ProviderCandidate,
        base_score: f64,
        overlap: f64,
        role_score: f64,
        health_score: f64,
        preferred_score: f64,
        metrics_bonus: f64,
        model_size_bonus: f64,
        usage_penalty: f64,
        resource_penalty: f64,
        nmc_pressure: f64,
        nmc_constrained: bool,
        candidate_pressure: f64,
        host_pressure: f64,
        queue_depth: usize,
        latency_ms: Option<u64>,
        health_ok: bool,
        throughput: Option<f64>,
    ) -> f64 {
        use crate::elm::gates::{
            DecisionAudit, DecisionContext, DecisionOutcome, GateReason, admit,
        };
        use crate::elm_config::ElmMode;
        use std::time::{SystemTime, UNIX_EPOCH};

        const TASK: &str = "routing_candidate_utility";
        let Some(runtime) = self.inner.elm_runtime.as_ref() else {
            return base_score;
        };
        let (Some(registry), Some(executor)) =
            (runtime.registry.as_ref(), runtime.inference.as_ref())
        else {
            return base_score;
        };
        let config = &self.inner.config.elm;
        let mode = config.effective_mode(TASK);
        if mode == ElmMode::Off {
            return base_score;
        }

        let provider = candidate.provider_type.to_ascii_lowercase();
        let known_provider = matches!(provider.as_str(), "openai" | "gemini" | "ollama" | "nvidia");
        let model_size =
            parse_model_size_billions(candidate.configured_model.as_str()).unwrap_or(0.0);
        let values = vec![
            base_score,
            candidate.weight,
            candidate.priority_bias,
            overlap,
            role_score,
            health_score,
            preferred_score,
            metrics_bonus,
            model_size_bonus,
            model_size,
            usage_penalty,
            resource_penalty,
            nmc_pressure,
            candidate_pressure,
            host_pressure,
            queue_depth as f64,
            latency_ms.unwrap_or_default() as f64 / 1_000.0,
            f64::from(health_ok),
            throughput.unwrap_or_default(),
            f64::from(throughput.is_none()),
            f64::from(provider == "openai"),
            f64::from(provider == "gemini"),
            f64::from(provider == "ollama"),
            f64::from(provider == "nvidia"),
            f64::from(!known_provider),
            f64::from(nmc_constrained),
        ];
        let schema = routing_elm_feature_schema();
        let candidate_id = candidate.candidate_id();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |value| value.as_secs());
        let rollout = Sha256::digest(format!("{request_id}:{candidate_id}").as_bytes());
        let rollout_bucket = u64::from_le_bytes(rollout[..8].try_into().unwrap_or([0; 8]));
        let context = DecisionContext {
            decision_id: request_id,
            task_id: TASK,
            // Routing serves every client, whatever the request says it is for.
            principal: Principal::Other,
            tenant_scope: "local",
            feature_schema: &schema,
            feature_values: &values,
            feature_timestamp: now,
            now,
            remaining_deadline_ms: config.budgets.inference_deadline_ms,
            baseline_decision: Some(candidate_id.as_str()),
            hard_policy_eligible: health_ok,
            resource_available: health_ok,
            rollout_bucket,
        };
        let gated = admit(config, registry, &context);
        let influence_cap = if trading_context {
            config.trading.effective_influence_cap(
                gated.influence_cap,
                self.inner.config.trading.live_execution_enabled,
            )
        } else {
            gated.influence_cap
        };
        let Some(artifact) = gated.artifact else {
            tracing::debug!(decision_id = request_id, task = TASK, mode = ?gated.mode, candidate = %candidate_id, outcome = "baseline_selected", reason = ?gated.reason, model_stage = "unavailable", active_gate_processes = ?crate::elm::gates::active_gate_processes(TASK), model_called = false, "ELM routing gate retained the existing ranking");
            return base_score;
        };
        if !known_provider {
            tracing::debug!(decision_id = request_id, task = TASK, candidate = %candidate_id, outcome = "abstained", reason = ?GateReason::OutOfDomain, model_called = false, "ELM routing abstained on an unseen provider category");
            return base_score;
        }
        if !self.claim_elm_canary_decision(registry, &artifact).await {
            tracing::info!(decision_id = request_id, task = TASK, model_digest = %artifact.content_sha256, outcome = "baseline_selected", reason = ?GateReason::CanaryBudgetExhausted, model_called = false, "ELM canary decision budget is unavailable; existing ranking retained");
            return base_score;
        }
        let started = std::time::Instant::now();
        match executor
            .predict(
                artifact.clone(),
                values,
                Duration::from_millis(config.budgets.inference_deadline_ms),
            )
            .await
        {
            Ok(result) => {
                let Some(proposal) = result.values.first().copied() else {
                    return base_score;
                };
                let radius = artifact
                    .calibration
                    .as_ref()
                    .and_then(|item| item.residual_radius)
                    .unwrap_or(f64::INFINITY);
                let policy = config
                    .tasks
                    .get(TASK)
                    .and_then(|task| config.promotion_policies.get(&task.promotion_policy));
                let overhead_limit = policy
                    .and_then(|value| value.maximum_p95_overhead_ms)
                    .unwrap_or(0.0);
                let mut reason = if !proposal.is_finite() || !radius.is_finite() {
                    Some(GateReason::InferenceError)
                } else if proposal.abs() > 1.0 {
                    Some(GateReason::OutOfDomain)
                } else if proposal.abs() <= radius {
                    Some(GateReason::InsufficientMargin)
                } else if result.elapsed.as_secs_f64() * 1_000.0 > overhead_limit {
                    Some(GateReason::Deadline)
                } else {
                    None
                };
                if reason.is_none()
                    && trading_context
                    && gated.influence_cap > 0.0
                    && influence_cap == 0.0
                {
                    reason = Some(GateReason::TradingInfluenceDisabled);
                }
                if reason.is_none() {
                    self.record_elm_inference_result(TASK, &artifact.content_sha256, true, true)
                        .await;
                } else if matches!(
                    reason,
                    Some(GateReason::InferenceError | GateReason::Deadline)
                ) {
                    self.record_elm_inference_result(TASK, &artifact.content_sha256, false, true)
                        .await;
                }
                let applied = reason.is_none()
                    && !gated.shadow
                    && gated.mode == ElmMode::Auto
                    && influence_cap > 0.0;
                let outcome = if applied {
                    DecisionOutcome::Applied
                } else if reason.is_some() {
                    DecisionOutcome::Abstained
                } else {
                    DecisionOutcome::Shadowed
                };
                let audit = DecisionAudit {
                    decision_id: request_id.to_string(),
                    task_id: TASK.into(),
                    outcome,
                    reason,
                    model_digest: Some(artifact.content_sha256.clone()),
                    model_stage: registry
                        .record(&artifact.metadata.model_id)
                        .map(|record| record.stage),
                    active_gate_processes: crate::elm::gates::active_gate_processes(TASK),
                    policy_version: "elm-policy-v1".into(),
                    feature_schema: Some(artifact.feature_schema.id.clone()),
                    model_called: true,
                    baseline_decision: Some(candidate_id.clone()),
                    learned_proposal: Some(proposal.to_string()),
                    actual_action: Some(candidate_id.clone()),
                    influence_cap: if applied { influence_cap } else { 0.0 },
                    elapsed_ms: started.elapsed().as_secs_f64() * 1_000.0,
                };
                tracing::info!(decision_id = %audit.decision_id, task = %audit.task_id, candidate = %candidate_id, mode = ?gated.mode, outcome = ?audit.outcome, reason = ?audit.reason, model_stage = ?audit.model_stage, active_gate_processes = ?audit.active_gate_processes, model_digest = ?audit.model_digest, model_called = audit.model_called, influence_cap = audit.influence_cap, elapsed_ms = audit.elapsed_ms, "ELM routing decision");
                if applied {
                    base_score + proposal * influence_cap
                } else {
                    base_score
                }
            }
            Err(error) => {
                self.record_elm_inference_result(
                    TASK,
                    &artifact.content_sha256,
                    false,
                    !matches!(error, crate::elm::ElmError::QueueFull),
                )
                .await;
                tracing::debug!(decision_id = request_id, task = TASK, candidate = %candidate_id, outcome = "abstained", reason = ?GateReason::InferenceError, error = %error, model_called = true, "ELM inference failed; existing ranking retained");
                base_score
            }
        }
    }

    async fn dispatch_estimates(
        &self,
        ranked: &[RankedCandidate],
        source: &str,
        request_profile: &str,
        workflow: &str,
        role: &str,
        request_category: Option<&str>,
        requested_output_tokens: u32,
    ) -> HashMap<String, CandidateDispatchEstimate> {
        let mut estimates = HashMap::with_capacity(ranked.len());
        for item in ranked {
            let capacity = self
                .inner
                .metrics
                .candidate_capacity_estimate_for_context(
                    item.candidate.candidate_id().as_str(),
                    source,
                    request_profile,
                    workflow,
                    role,
                    request_category,
                    requested_output_tokens,
                )
                .await;
            let load = self.load_snapshot(&item.candidate).await;
            let service_time_ms = capacity
                .service_time_ms
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(5_000.0)
                .clamp(1.0, 3_600_000.0);
            let candidate_parallelism = item
                .candidate
                .max_concurrent_requests
                .unwrap_or_else(|| adaptive_provider_parallelism(&capacity))
                .max(1);
            let queue_depth = load
                .candidate_in_flight
                .saturating_add(load.candidate_waiting);
            let occupied_lanes = (queue_depth as f64 / candidate_parallelism as f64).ceil();
            let historical_queue_wait_ms = capacity
                .queue_wait_ms
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(0.0)
                .min(3_600_000.0);
            let estimated_completion_ms =
                historical_queue_wait_ms + (occupied_lanes + 1.0) * service_time_ms;
            let useful_rate = capacity.useful_rate.clamp(0.1, 1.0);
            let estimated_useful_completion_ms = estimated_completion_ms / useful_rate;
            estimates.insert(
                item.candidate.candidate_id(),
                CandidateDispatchEstimate {
                    samples: capacity.samples,
                    useful_rate,
                    service_time_ms,
                    queue_depth,
                    candidate_parallelism,
                    estimated_completion_ms,
                    estimated_useful_completion_ms,
                },
            );
        }
        estimates
    }

    async fn probe_health(&self, candidate: &ProviderCandidate) -> ProviderHealth {
        self.probe_health_within(
            candidate,
            Duration::from_secs(provider_health_timeout_seconds()),
        )
        .await
    }

    async fn probe_health_within(
        &self,
        candidate: &ProviderCandidate,
        probe_timeout: Duration,
    ) -> ProviderHealth {
        // Never probe (or record) an endpoint held out for maintenance.
        if let Some(excluded) = self
            .inner
            .advisor_maintenance
            .exclusion_for_profile(&candidate.profile)
        {
            return ProviderHealth {
                ok: false,
                status_code: None,
                latency_ms: None,
                message: Some(excluded.message()),
                mode: Some("maintenance".to_string()),
            };
        }
        let cached = self
            .inner
            .metrics
            .health_snapshot(candidate.candidate_id().as_str())
            .await;
        let health_ttl_seconds = cached_health_ttl_seconds(
            is_ollama_candidate(candidate),
            is_local_llamacpp_candidate(candidate),
            cached.mode.as_deref(),
            self.health_ttl_seconds(),
        );
        if !self
            .inner
            .metrics
            .should_probe(candidate.candidate_id().as_str(), health_ttl_seconds)
            .await
        {
            return ProviderHealth {
                ok: cached.ok.unwrap_or(false),
                status_code: None,
                latency_ms: cached.latency_ms,
                message: cached.message,
                mode: cached.mode,
            };
        }

        // The local llama.cpp readiness probe is a real completion. On a
        // host serving one generation at a time it queues behind Gail's own
        // in-flight request and times out, which says nothing about the
        // host's health. While Gail has work in flight there, keep the last
        // recorded health: the in-flight request records fresh health when
        // it finishes.
        if let Some(busy) = self
            .busy_local_llamacpp_health_if_in_flight(candidate)
            .await
        {
            return busy;
        }

        let local_llamacpp = is_local_llamacpp_candidate(candidate);
        let probe_started = Instant::now();
        let health = match build_adapter(self.inner.client.clone(), &candidate.profile) {
            Ok(adapter) => adapter
                .health(Some(probe_timeout.as_secs()))
                .await
                .unwrap_or_else(|error| ProviderHealth {
                    ok: false,
                    status_code: None,
                    latency_ms: None,
                    message: Some(error.to_string()),
                    mode: Some("error".to_string()),
                }),
            Err(error) => ProviderHealth {
                ok: false,
                status_code: None,
                latency_ms: None,
                message: Some(error.to_string()),
                mode: Some("unconfigured".to_string()),
            },
        };
        if local_llamacpp {
            // Gail may have dispatched to the host while the probe waited.
            let in_flight = self.load_snapshot(candidate).await.candidate_in_flight;
            if health_probe_failure_is_busy(
                &health,
                probe_started.elapsed(),
                probe_timeout,
                in_flight,
            ) {
                return busy_local_llamacpp_health(cached, in_flight);
            }
        }
        let summary = candidate.summary(None);
        let _ = self
            .inner
            .metrics
            .record_health(
                &summary,
                HealthBucket {
                    ok: Some(health.ok),
                    mode: health.mode.clone(),
                    checked_at: None,
                    latency_ms: health.latency_ms,
                    message: health.message.clone(),
                },
            )
            .await;
        health
    }

    /// Health for a local llama.cpp candidate while Gail has requests in
    /// flight to it, or `None` when its readiness probe should run.
    async fn busy_local_llamacpp_health_if_in_flight(
        &self,
        candidate: &ProviderCandidate,
    ) -> Option<ProviderHealth> {
        if !is_local_llamacpp_candidate(candidate) {
            return None;
        }
        let in_flight = self.load_snapshot(candidate).await.candidate_in_flight;
        if in_flight == 0 {
            return None;
        }
        let cached = self
            .inner
            .metrics
            .health_snapshot(candidate.candidate_id().as_str())
            .await;
        Some(busy_local_llamacpp_health(cached, in_flight))
    }

    /// `Retry-After` seconds for an adaptive-backoff 503 over `candidates`:
    /// how long until Gail evaluates the first of them again.
    async fn adaptive_backoff_retry_after(&self, candidates: &[RankedCandidate]) -> Option<u64> {
        let now = current_ts();
        let mut windows = Vec::with_capacity(candidates.len());
        for item in candidates {
            let snapshot = self
                .inner
                .metrics
                .health_snapshot(item.candidate.candidate_id().as_str())
                .await;
            let ttl_seconds = cached_health_ttl_seconds(
                is_ollama_candidate(&item.candidate),
                is_local_llamacpp_candidate(&item.candidate),
                snapshot.mode.as_deref(),
                self.health_ttl_seconds(),
            );
            windows.push(backoff_candidate_window_seconds(
                item.health_mode.as_deref(),
                snapshot.checked_at,
                ttl_seconds,
                now,
            ));
        }
        adaptive_backoff_retry_after_seconds(windows)
    }

    async fn nmc_signal_for_candidate(
        &self,
        candidate: &ProviderCandidate,
    ) -> Option<NmcAgentSignal> {
        let nmc = self.nmc_telemetry()?;
        nmc.signal(
            candidate.nmc_agent_id.as_deref(),
            candidate.nmc_host.as_deref(),
            candidate.host_group.as_deref(),
        )
        .await
    }

    async fn dispatch_load_snapshot(&self) -> Value {
        let tracker = self.inner.load_tracker.lock().await;
        let candidates = tracker
            .candidate_in_flight
            .keys()
            .chain(tracker.candidate_waiting.keys())
            .collect::<HashSet<_>>()
            .into_iter()
            .map(|candidate_id| {
                (
                    candidate_id.clone(),
                    json!({
                        "in_flight": tracker.candidate_in_flight.get(candidate_id).copied().unwrap_or(0),
                        "waiting": tracker.candidate_waiting.get(candidate_id).copied().unwrap_or(0),
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        let hosts = tracker
            .host_usage
            .iter()
            .map(|(host, usage)| {
                (
                    host.clone(),
                    json!({
                        "requests": usage.requests,
                        "cpu": usage.cpu,
                        "ram_mb": usage.ram_mb,
                        "vram_mb": usage.vram_mb,
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        json!({
            "candidates": candidates,
            "hosts": hosts,
        })
    }

    async fn load_snapshot(&self, candidate: &ProviderCandidate) -> CandidateLoadSnapshot {
        let candidate_id = candidate.candidate_id();
        let tracker = self.inner.load_tracker.lock().await;
        let candidate_in_flight = tracker
            .candidate_in_flight
            .get(&candidate_id)
            .copied()
            .unwrap_or(0);
        let candidate_waiting = tracker
            .candidate_waiting
            .get(&candidate_id)
            .copied()
            .unwrap_or(0);
        let candidate_limit = candidate.max_concurrent_requests;
        let candidate_limit_ratio = candidate_limit
            .map(|limit| candidate_in_flight as f64 / limit.max(1) as f64)
            .unwrap_or(0.0);
        let candidate_limit_reached = candidate_limit
            .map(|limit| candidate_in_flight >= limit.max(1))
            .unwrap_or(false);
        let host_usage = candidate
            .host_group
            .as_ref()
            .map(|group| tracker.host_usage.get(group).cloned().unwrap_or_default());
        let projected_host_usage = host_usage.as_ref().map(|current| HostLoad {
            requests: current.requests.saturating_add(1),
            cpu: current.cpu + candidate.resource_cost_cpu.max(0.0),
            ram_mb: current
                .ram_mb
                .saturating_add(candidate.resource_cost_ram_mb),
            vram_mb: current
                .vram_mb
                .saturating_add(candidate.resource_cost_vram_mb),
        });
        let host_budget_ratio = projected_host_usage
            .as_ref()
            .map(|usage| host_budget_ratio(candidate, usage))
            .unwrap_or(0.0);
        let host_budget_reached = projected_host_usage
            .as_ref()
            .is_some_and(|usage| host_budget_exceeded(candidate, usage));
        CandidateLoadSnapshot {
            candidate_in_flight,
            candidate_waiting,
            candidate_limit_ratio,
            candidate_limit_reached,
            host_budget_ratio,
            host_budget_reached,
        }
    }

    /// Reserve one slot for `candidate`, or return `None` when the candidate
    /// or its host budget is full. The guard is created under the tracker
    /// lock: callers never hold an unowned reservation across an await.
    async fn reserve_candidate_load(
        &self,
        candidate: &ProviderCandidate,
    ) -> Option<LoadReservationGuard> {
        let candidate_id = candidate.candidate_id();
        let mut tracker = self.inner.load_tracker.lock().await;
        let candidate_in_flight = tracker
            .candidate_in_flight
            .get(&candidate_id)
            .copied()
            .unwrap_or(0);
        if candidate
            .max_concurrent_requests
            .is_some_and(|limit| candidate_in_flight >= limit.max(1))
        {
            return None;
        }
        if let Some(host_group) = candidate.host_group.as_ref() {
            let current = tracker
                .host_usage
                .get(host_group)
                .cloned()
                .unwrap_or_default();
            let projected = HostLoad {
                requests: current.requests.saturating_add(1),
                cpu: current.cpu + candidate.resource_cost_cpu.max(0.0),
                ram_mb: current
                    .ram_mb
                    .saturating_add(candidate.resource_cost_ram_mb),
                vram_mb: current
                    .vram_mb
                    .saturating_add(candidate.resource_cost_vram_mb),
            };
            if host_budget_exceeded(candidate, &projected) {
                return None;
            }
            tracker.host_usage.insert(host_group.clone(), projected);
        }
        tracker
            .candidate_in_flight
            .entry(candidate_id.clone())
            .and_modify(|value| *value += 1)
            .or_insert(1);
        Some(LoadReservationGuard::new(
            self.clone(),
            LoadReservation {
                candidate_id,
                host_group: candidate.host_group.clone(),
                resource_cost_cpu: candidate.resource_cost_cpu.max(0.0),
                resource_cost_ram_mb: candidate.resource_cost_ram_mb,
                resource_cost_vram_mb: candidate.resource_cost_vram_mb,
            },
        ))
    }

    /// Wait for a candidate/host reservation without polling or blocking a
    /// Tokio worker. Capacity releases wake queued requests through `Notify`.
    ///
    /// Cancellation-safe at every await: the queued count and the reservation
    /// are both owned by guards, so a caller that abandons this future (an
    /// aborted best-of-N loser, an advisor straggler after quorum, a client
    /// disconnect) releases whatever it held.
    async fn reserve_candidate_load_with_backpressure(
        &self,
        candidate: &ProviderCandidate,
    ) -> Option<LoadReservationGuard> {
        let candidate_id = candidate.candidate_id();
        let waiting_guard = {
            let mut tracker = self.inner.load_tracker.lock().await;
            tracker
                .candidate_waiting
                .entry(candidate_id.clone())
                .and_modify(|value| *value += 1)
                .or_insert(1);
            CandidateWaitingGuard::new(self.clone(), candidate_id)
        };
        let started = Instant::now();
        let deadline =
            Instant::now() + Duration::from_millis(self.candidate_queue_wait_timeout_ms());
        loop {
            // `Notify::notified()` is lazy: merely constructing the future does
            // not register it for `notify_waiters()`. Pin and enable it before
            // checking capacity so a release between the check and await cannot
            // be lost and turn a short queue wait into a full timeout.
            let notified = self.inner.load_released.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(reservation) = self.reserve_candidate_load(candidate).await {
                waiting_guard.release().await;
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event(
                        "queue_wait",
                        Some(started.elapsed().as_millis() as u64),
                    )
                    .await;
                return Some(reservation);
            }
            if Instant::now() >= deadline {
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event("queue_wait_timeout", None)
                    .await;
                return None;
            }
            if tokio::time::timeout_at(deadline, notified.as_mut())
                .await
                .is_err()
            {
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event("queue_wait_timeout", None)
                    .await;
                return None;
            }
        }
    }

    async fn release_candidate_load(&self, reservation: LoadReservation) {
        let mut tracker = self.inner.load_tracker.lock().await;
        tracker.release_reservation(&reservation);
        drop(tracker);
        self.inner.load_released.notify_waiters();
    }

    async fn release_candidate_waiting(&self, candidate_id: String) {
        let mut tracker = self.inner.load_tracker.lock().await;
        tracker.release_waiting(&candidate_id);
        drop(tracker);
        self.inner.load_released.notify_waiters();
    }

    async fn invoke_candidates(
        &self,
        selected: Vec<ProviderCandidate>,
        provider_request: ProviderCompletionRequest,
        expected_json: bool,
        selection_mode: SelectionMode,
        early_success_enabled: bool,
        early_success_settle_seconds: f64,
        early_success_min_quality: f64,
        timeout_cap: Option<u64>,
        workload_class: WorkloadClass,
        capacity_available_ids: HashSet<String>,
    ) -> Result<Vec<InvocationResult>> {
        let mut join_set = JoinSet::new();
        for candidate in selected.iter().cloned() {
            let service = self.clone();
            let request = provider_request.clone();
            let wait_for_capacity = !capacity_available_ids.contains(&candidate.candidate_id());
            join_set.spawn(async move {
                service
                    .invoke_candidate(
                        candidate,
                        request,
                        expected_json,
                        timeout_cap,
                        workload_class,
                        wait_for_capacity,
                    )
                    .await
            });
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum DeadlineKind {
            EarlySuccess,
            HardTimeout,
        }

        let mut results = Vec::new();
        let mut pending_candidate_ids = selected
            .iter()
            .map(ProviderCandidate::candidate_id)
            .collect::<HashSet<_>>();
        let mut early_deadline: Option<Instant> = None;
        let hard_deadline =
            timeout_cap.map(|seconds| Instant::now() + Duration::from_secs(seconds.max(1)));
        while !join_set.is_empty() {
            let next_deadline = match (early_deadline, hard_deadline) {
                (Some(early), Some(hard)) if early <= hard => {
                    Some((early, DeadlineKind::EarlySuccess))
                }
                (Some(_early), Some(hard)) => Some((hard, DeadlineKind::HardTimeout)),
                (Some(early), None) => Some((early, DeadlineKind::EarlySuccess)),
                (None, Some(hard)) => Some((hard, DeadlineKind::HardTimeout)),
                (None, None) => None,
            };
            let joined = if let Some((deadline, deadline_kind)) = next_deadline {
                match tokio::time::timeout_at(deadline, join_set.join_next()).await {
                    Ok(result) => result,
                    Err(_) => {
                        join_set.abort_all();
                        if deadline_kind == DeadlineKind::HardTimeout {
                            let timeout_seconds = timeout_cap.unwrap_or_default().max(1);
                            for candidate in selected
                                .iter()
                                .filter(|&candidate| {
                                    pending_candidate_ids.contains(&candidate.candidate_id())
                                })
                                .cloned()
                            {
                                results.push(InvocationResult {
                                    candidate,
                                    response: None,
                                    error: Some(format!(
                                        "candidate timed out after {timeout_seconds}s"
                                    )),
                                    latency_ms: Some(timeout_seconds * 1000),
                                    queue_wait_ms: None,
                                    quality: -1.0,
                                    score: f64::NEG_INFINITY,
                                });
                            }
                        }
                        break;
                    }
                }
            } else {
                join_set.join_next().await
            };
            let Some(joined) = joined else {
                break;
            };
            let result = match joined {
                Ok(result) => result,
                Err(error) => InvocationResult {
                    candidate: ProviderCandidate::from_profile(ProviderProfile {
                        name: "join_error".to_string(),
                        provider_type: "join_error".to_string(),
                        source: Some("internal".to_string()),
                        ..ProviderProfile::default()
                    }),
                    response: None,
                    error: Some(error.to_string()),
                    latency_ms: None,
                    queue_wait_ms: None,
                    quality: -1.0,
                    score: f64::NEG_INFINITY,
                },
            };
            info!(
                candidate = %result.candidate.label(result.response.as_ref().map(|value| value.model.as_str())),
                candidate_id = %result.candidate.candidate_id(),
                candidate_host = %candidate_host_label(&result.candidate),
                status = if result.response.is_some() { "ok" } else { "error" },
                latency_ms = ?result.latency_ms,
                quality = result.quality,
                error = ?result.error,
                "Gail candidate completed"
            );
            let accepts_early =
                result.response.is_some() && result.quality >= early_success_min_quality;
            pending_candidate_ids.remove(&result.candidate.candidate_id());
            results.push(result);
            if !early_success_enabled || !accepts_early {
                continue;
            }
            if selection_mode == SelectionMode::Fastest {
                join_set.abort_all();
                break;
            }
            if early_deadline.is_none() {
                early_deadline = Some(
                    Instant::now() + Duration::from_secs_f64(early_success_settle_seconds.max(0.0)),
                );
            }
        }
        Ok(results)
    }

    async fn invoke_candidate(
        &self,
        candidate: ProviderCandidate,
        mut provider_request: ProviderCompletionRequest,
        expected_json: bool,
        timeout_cap: Option<u64>,
        workload_class: WorkloadClass,
        wait_for_capacity: bool,
    ) -> InvocationResult {
        // Native tools / json_schema where this endpoint supports them, the
        // text emulation where it does not. With native tools the reply may
        // be a tool call or prose, so the JSON quality gate follows only the
        // prompt itself, not the removed tool hint.
        let applied = crate::agentic::apply_workload_capabilities(
            &self.workload_capabilities(&candidate.profile, workload_class),
            &mut provider_request,
            workload_class == WorkloadClass::Trading,
        );
        let expected_json = if applied.native_tools {
            self::expected_json(
                &provider_request.messages,
                provider_request.system.as_deref(),
            ) || request_category_expects_json(provider_request.request_category.as_deref())
        } else {
            expected_json
        };
        self.prepare_provider_request(&candidate.profile, &mut provider_request);
        let _maintenance_call = match self
            .inner
            .advisor_maintenance
            .guard_profile(&candidate.profile)
        {
            Ok(guard) => guard,
            Err(excluded) => {
                return InvocationResult {
                    candidate,
                    response: None,
                    error: Some(excluded.message()),
                    latency_ms: None,
                    queue_wait_ms: None,
                    quality: -1.0,
                    score: f64::NEG_INFINITY,
                };
            }
        };
        if let Some(signal) = self.nmc_signal_for_candidate(&candidate).await
            && signal.constrained
        {
            let agent = if signal.agent_id.trim().is_empty() {
                "unknown"
            } else {
                signal.agent_id.as_str()
            };
            let host = if signal.host.trim().is_empty() {
                "unknown"
            } else {
                signal.host.as_str()
            };
            return InvocationResult {
                candidate,
                response: None,
                error: Some(format!(
                    "candidate skipped because NMC/Tracey telemetry reports constrained capacity (agent={agent}, host={host}, status={}, mode={}, optimize_status={}, pressure_ratio={:.2})",
                    signal.status, signal.mode, signal.optimize_status, signal.pressure_ratio,
                )),
                latency_ms: None,
                queue_wait_ms: None,
                quality: -1.0,
                score: f64::NEG_INFINITY,
            };
        }
        let queue_wait_started = Instant::now();
        let Some(_workload_permit) = self.acquire_workload_permit(workload_class).await else {
            return InvocationResult {
                candidate,
                response: None,
                error: Some(format!(
                    "{} workload pool is saturated; retry after {}ms",
                    workload_class.label(),
                    self.workload_pool_wait_timeout_ms_for(workload_class),
                )),
                latency_ms: None,
                queue_wait_ms: Some(queue_wait_started.elapsed().as_millis() as u64),
                quality: -1.0,
                score: f64::NEG_INFINITY,
            };
        };
        let load_reservation = if wait_for_capacity {
            self.reserve_candidate_load_with_backpressure(&candidate)
                .await
        } else {
            // The ranker observed capacity for this candidate, but another
            // request may have claimed it between ranking and dispatch. Do
            // not turn that normal race into a long queue wait: the caller's
            // fallback wave can immediately try the next model tier.
            self.reserve_candidate_load(&candidate).await
        };
        let Some(load_reservation_guard) = load_reservation else {
            let event = if wait_for_capacity {
                "queue_wait_timeout"
            } else {
                "capacity_race"
            };
            let _ = self
                .inner
                .metrics
                .record_orchestration_event(event, None)
                .await;
            return InvocationResult {
                candidate,
                response: None,
                error: Some(format!(
                    "candidate capacity was unavailable at dispatch{}",
                    if wait_for_capacity {
                        format!(
                            " after {}ms of queue waiting",
                            self.candidate_queue_wait_timeout_ms()
                        )
                    } else {
                        " (reservation race; trying fallback candidates)".to_string()
                    }
                )),
                latency_ms: None,
                queue_wait_ms: Some(queue_wait_started.elapsed().as_millis() as u64),
                quality: -1.0,
                score: f64::NEG_INFINITY,
            };
        };
        let queue_wait_ms = queue_wait_started.elapsed().as_millis() as u64;
        let quota_retries = env_int_any(&["LLM_RATE_LIMIT_RETRIES"], 2) as usize;
        let timeout_retries = env_int_any(&["LLM_TIMEOUT_RETRIES"], 0) as usize;
        let quota_backoff_base = env_float_any(&["LLM_RATE_LIMIT_BACKOFF_BASE"], 1.0).max(0.1);
        let timeout_backoff_base = env_float_any(&["LLM_TIMEOUT_BACKOFF_BASE"], 1.0).max(0.1);
        let retry_empty = env_bool_any(
            &["REFINER_AI_RETRY_EMPTY_OUTPUT", "GAIL_RETRY_EMPTY_OUTPUT"],
            true,
        );
        let effective_timeout_seconds =
            request_timeout_with_cap(provider_request.timeout_seconds, timeout_cap);
        let timeout_window =
            effective_timeout_seconds.map(|seconds| Duration::from_secs(seconds.max(1)));
        let client = self.inner.client.clone();
        let candidate_for_invocation = candidate.clone();
        let provider_request_for_invocation = provider_request;
        let invocation = async move {
            let mut quota_attempts = 0usize;
            let mut timeout_attempts = 0usize;
            let mut attempts = 0usize;
            loop {
                attempts += 1;
                let mut effective = provider_request_from_profile(
                    &candidate_for_invocation.profile,
                    &provider_request_for_invocation,
                );
                effective.timeout_seconds = effective_timeout_seconds;
                let started = std::time::Instant::now();
                let adapter = match build_adapter(client.clone(), &candidate_for_invocation.profile)
                {
                    Ok(adapter) => adapter,
                    Err(error) => {
                        return InvocationResult {
                            candidate: candidate_for_invocation.clone(),
                            response: None,
                            error: Some(error.to_string()),
                            latency_ms: None,
                            queue_wait_ms: Some(queue_wait_ms),
                            quality: -1.0,
                            score: f64::NEG_INFINITY,
                        };
                    }
                };
                match adapter.complete(&effective).await {
                    Ok(mut response) => {
                        let latency_ms = started.elapsed().as_millis() as u64;
                        // Reasoning never stays in the text, except that
                        // trading replies are returned exactly as sent.
                        if workload_class != WorkloadClass::Trading {
                            crate::agentic::move_leading_reasoning(&mut response);
                        }
                        // A tool call with no text is a complete reply.
                        if !response.has_output() {
                            if retry_empty && attempts < 2 {
                                continue;
                            }
                            let _ = self
                                .inner
                                .metrics
                                .record_orchestration_event("empty_plan", None)
                                .await;
                            return InvocationResult {
                                candidate: candidate_for_invocation.clone(),
                                response: None,
                                error: Some(format!(
                                    "empty response text from {}/{}",
                                    candidate_for_invocation.profile.provider_type, response.model
                                )),
                                latency_ms: Some(latency_ms),
                                queue_wait_ms: Some(queue_wait_ms),
                                quality: -1.0,
                                score: f64::NEG_INFINITY,
                            };
                        }
                        if violates_strict_model_policy(
                            effective.strict_no_downgrade.unwrap_or(false),
                            effective.min_model_size_b,
                            candidate_for_invocation.configured_model.as_str(),
                            response.model.as_str(),
                        ) {
                            return InvocationResult {
                                candidate: candidate_for_invocation.clone(),
                                response: None,
                                error: Some(format!(
                                    "model selection violated strict no-downgrade policy (configured={}, resolved={}, min_floor_b={})",
                                    candidate_for_invocation.configured_model,
                                    response.model,
                                    effective
                                        .min_model_size_b
                                        .map(|value| format!("{value:.2}"))
                                        .unwrap_or_else(|| "none".to_string())
                                )),
                                latency_ms: Some(latency_ms),
                                queue_wait_ms: Some(queue_wait_ms),
                                quality: -1.0,
                                score: f64::NEG_INFINITY,
                            };
                        }
                        let quality = invocation_quality(&response, expected_json);
                        return InvocationResult {
                            candidate: candidate_for_invocation.clone(),
                            response: Some(response),
                            error: None,
                            latency_ms: Some(latency_ms),
                            queue_wait_ms: Some(queue_wait_ms),
                            quality,
                            score: f64::NEG_INFINITY,
                        };
                    }
                    Err(error) => {
                        let latency_ms = started.elapsed().as_millis() as u64;
                        if error.is_quota() && quota_attempts < quota_retries {
                            let delay = Duration::from_secs_f64(
                                quota_backoff_base * 2_f64.powi(quota_attempts as i32),
                            );
                            quota_attempts += 1;
                            sleep(delay).await;
                            continue;
                        }
                        if error.is_timeout() && timeout_attempts < timeout_retries {
                            let delay = Duration::from_secs_f64(
                                timeout_backoff_base * 2_f64.powi(timeout_attempts as i32),
                            );
                            timeout_attempts += 1;
                            sleep(delay).await;
                            continue;
                        }
                        return InvocationResult {
                            candidate: candidate_for_invocation.clone(),
                            response: None,
                            error: Some(error.to_string()),
                            latency_ms: Some(latency_ms),
                            queue_wait_ms: Some(queue_wait_ms),
                            quality: -1.0,
                            score: f64::NEG_INFINITY,
                        };
                    }
                }
            }
        };
        let result = if let Some(timeout_window) = timeout_window {
            match tokio::time::timeout(timeout_window, invocation).await {
                Ok(result) => result,
                Err(_) => InvocationResult {
                    candidate,
                    response: None,
                    error: Some(format!(
                        "candidate timed out after {}s",
                        timeout_window.as_secs().max(1)
                    )),
                    latency_ms: Some(timeout_window.as_millis() as u64),
                    queue_wait_ms: Some(queue_wait_ms),
                    quality: -1.0,
                    score: f64::NEG_INFINITY,
                },
            }
        } else {
            invocation.await
        };
        load_reservation_guard.release().await;
        result
    }

    fn select_specialist(&self, name: Option<&str>) -> Result<&SpecialistEngine> {
        if let Some(name) = name {
            self.inner
                .specialists
                .iter()
                .find(|engine| engine.matches_name(name))
                .ok_or_else(|| GailError::not_found(format!("unknown specialist engine: {name}")))
        } else {
            self.inner
                .specialists
                .first()
                .ok_or_else(|| GailError::not_found("no specialist engines are configured"))
        }
    }

    fn include_configured_candidates(&self) -> bool {
        env_bool_any(
            &[
                "GAIL_INCLUDE_CONFIGURED_CANDIDATES",
                "REFINER_AI_INCLUDE_CONFIGURED_CANDIDATES",
            ],
            self.inner
                .config
                .orchestration
                .include_configured_candidates,
        )
    }

    fn max_parallel_candidates(&self) -> usize {
        env_int_any(
            &[
                "GAIL_MAX_PARALLEL_CANDIDATES",
                "REFINER_AI_MAX_CONCURRENT_CANDIDATES",
            ],
            self.inner.config.orchestration.max_parallel_candidates as u64,
        ) as usize
    }

    async fn select_round_robin_candidates(
        &self,
        ranked: Vec<RankedCandidate>,
        max_candidates: usize,
        workflow: &str,
        role: &str,
        estimates: &HashMap<String, CandidateDispatchEstimate>,
    ) -> Vec<ProviderCandidate> {
        let Some(context) = round_robin_context(&ranked, workflow, role) else {
            return select_adaptive_candidates(
                ranked,
                max_candidates,
                self.deduplicate_model_candidates(),
                estimates,
            );
        };
        let offset = self
            .next_round_robin_offset(context.key.as_str(), context.group_size)
            .await;
        let reordered = reorder_ranked_candidates_for_round_robin(ranked, &context, offset);
        select_adaptive_candidates(
            reordered,
            max_candidates,
            self.deduplicate_model_candidates(),
            estimates,
        )
    }

    async fn next_round_robin_offset(&self, key: &str, group_size: usize) -> usize {
        if group_size <= 1 {
            return 0;
        }
        let mut cursors = self.inner.round_robin_cursors.lock().await;
        let cursor = cursors.entry(key.to_string()).or_insert(0);
        let offset = *cursor % group_size;
        *cursor = cursor.wrapping_add(1);
        offset
    }

    fn workload_pool_wait_timeout_ms(&self) -> u64 {
        env_int_any(
            &[
                "GAIL_WORKLOAD_POOL_WAIT_TIMEOUT_MS",
                "REFINER_AI_WORKLOAD_POOL_WAIT_TIMEOUT_MS",
            ],
            self.inner
                .config
                .orchestration
                .workload_pool_wait_timeout_ms,
        )
        .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS)
    }

    fn workload_pool_wait_timeout_ms_for(&self, class: WorkloadClass) -> u64 {
        let (names, configured) = match class {
            WorkloadClass::Interactive => (
                [
                    "GAIL_INTERACTIVE_POOL_WAIT_TIMEOUT_MS",
                    "REFINER_AI_INTERACTIVE_POOL_WAIT_TIMEOUT_MS",
                ],
                self.inner
                    .config
                    .orchestration
                    .interactive_pool_wait_timeout_ms,
            ),
            WorkloadClass::Solver => (
                [
                    "GAIL_SOLVER_POOL_WAIT_TIMEOUT_MS",
                    "REFINER_AI_SOLVER_POOL_WAIT_TIMEOUT_MS",
                ],
                self.inner.config.orchestration.solver_pool_wait_timeout_ms,
            ),
            WorkloadClass::Trading => (
                [
                    "GAIL_TRADING_POOL_WAIT_TIMEOUT_MS",
                    "GAIL_ADVISORY_QUEUE_WAIT_TIMEOUT_MS",
                ],
                self.inner.config.orchestration.trading_pool_wait_timeout_ms,
            ),
        };
        env_int_any(&names, configured).clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS)
    }

    fn candidate_queue_wait_timeout_ms(&self) -> u64 {
        env_int_any(
            &["GAIL_CANDIDATE_QUEUE_WAIT_TIMEOUT_MS"],
            self.inner
                .config
                .orchestration
                .candidate_queue_wait_timeout_ms,
        )
        .clamp(1, MAX_WORKLOAD_POOL_WAIT_TIMEOUT_MS)
    }

    fn deduplicate_model_candidates(&self) -> bool {
        env_bool_any(
            &["GAIL_DEDUPLICATE_MODEL_CANDIDATES"],
            self.inner.config.orchestration.deduplicate_model_candidates,
        )
    }

    fn model_floor_b(&self, workload_class: WorkloadClass) -> Option<f64> {
        let configured = match workload_class {
            WorkloadClass::Interactive => self.inner.config.orchestration.interactive_model_floor_b,
            WorkloadClass::Solver => self.inner.config.orchestration.solver_model_floor_b,
            WorkloadClass::Trading => self.inner.config.orchestration.interactive_model_floor_b,
        };
        let env_floor = match workload_class {
            WorkloadClass::Interactive => env_float_any(
                &[
                    "GAIL_INTERACTIVE_MODEL_FLOOR_B",
                    "REFINER_AI_INTERACTIVE_MODEL_FLOOR_B",
                ],
                configured,
            ),
            WorkloadClass::Solver => env_float_any(
                &[
                    "GAIL_SOLVER_MODEL_FLOOR_B",
                    "REFINER_AI_SOLVER_MODEL_FLOOR_B",
                ],
                configured,
            ),
            WorkloadClass::Trading => env_float_any(&["GAIL_TRADING_MODEL_FLOOR_B"], configured),
        };
        let floor = env_floor.max(0.0);
        if floor > 0.0 { Some(floor) } else { None }
    }

    fn strict_no_downgrade(&self) -> bool {
        env_bool_any(
            &["GAIL_STRICT_NO_DOWNGRADE", "REFINER_AI_STRICT_NO_DOWNGRADE"],
            self.inner.config.orchestration.strict_no_downgrade,
        )
    }

    async fn acquire_workload_permit(&self, class: WorkloadClass) -> Option<OwnedSemaphorePermit> {
        let started = Instant::now();
        let wait_timeout = Duration::from_millis(self.workload_pool_wait_timeout_ms_for(class));
        let semaphore = match class {
            WorkloadClass::Interactive => self.inner.interactive_pool.clone(),
            WorkloadClass::Solver => self.inner.solver_pool.clone(),
            WorkloadClass::Trading => self.inner.trading_pool.clone(),
        };
        match tokio::time::timeout(wait_timeout, semaphore.acquire_owned()).await {
            Ok(Ok(permit)) => {
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event(
                        "queue_wait",
                        Some(started.elapsed().as_millis() as u64),
                    )
                    .await;
                Some(permit)
            }
            _ => {
                let _ = self
                    .inner
                    .metrics
                    .record_orchestration_event("queue_wait_timeout", None)
                    .await;
                None
            }
        }
    }

    fn health_ttl_seconds(&self) -> f64 {
        env_float_any(
            &["GAIL_HEALTH_TTL_SECONDS", "REFINER_AI_HEALTH_TTL_SECONDS"],
            self.inner.config.orchestration.health_ttl_seconds,
        )
        .max(30.0)
    }

    fn selection_mode(&self) -> SelectionMode {
        let env_value = env::var("GAIL_SELECTION_MODE")
            .ok()
            .or_else(|| env::var("REFINER_AI_SELECTION_MODE").ok())
            .unwrap_or_default();
        match env_value.trim().to_ascii_lowercase().as_str() {
            "fastest" => SelectionMode::Fastest,
            "best" => SelectionMode::Best,
            "round_robin" | "roundrobin" | "rr" => SelectionMode::RoundRobin,
            _ => self.inner.config.orchestration.selection_mode.clone(),
        }
    }

    fn early_success_enabled(
        &self,
        workflow: &str,
        role: &str,
        selection_mode: &SelectionMode,
    ) -> bool {
        if *selection_mode == SelectionMode::Fastest {
            return true;
        }
        if let Ok(value) = env::var("REFINER_AI_EARLY_SUCCESS_ENABLED") {
            return parse_bool(&value, false);
        }
        if let Ok(value) = env::var("GAIL_EARLY_SUCCESS_ENABLED") {
            return parse_bool(&value, false);
        }
        if self.inner.config.orchestration.early_success_enabled {
            return true;
        }
        is_interactive_workflow(workflow, role)
    }

    fn early_success_settle_seconds(
        &self,
        workflow: &str,
        role: &str,
        selection_mode: &SelectionMode,
    ) -> f64 {
        let default = if *selection_mode == SelectionMode::Fastest {
            0.0
        } else if is_interactive_workflow(workflow, role) {
            0.75
        } else {
            0.0
        };
        env_float_any(
            &[
                "GAIL_EARLY_SUCCESS_SETTLE_SECONDS",
                "REFINER_AI_EARLY_SUCCESS_SETTLE_SECONDS",
            ],
            if self.inner.config.orchestration.early_success_settle_seconds > 0.0 {
                self.inner.config.orchestration.early_success_settle_seconds
            } else {
                default
            },
        )
        .max(0.0)
    }

    fn early_success_min_quality(&self) -> f64 {
        env_float_any(
            &[
                "GAIL_EARLY_SUCCESS_MIN_QUALITY",
                "REFINER_AI_EARLY_SUCCESS_MIN_QUALITY",
            ],
            self.inner.config.orchestration.early_success_min_quality,
        )
    }

    fn candidate_timeout_cap(
        &self,
        workload_class: WorkloadClass,
        workflow: &str,
        role: &str,
        expected_json: bool,
        task_tags: &HashSet<String>,
        prompt_text: &str,
    ) -> Option<u64> {
        let default = if workload_class == WorkloadClass::Interactive {
            45
        } else {
            self.inner
                .config
                .orchestration
                .candidate_timeout_cap_seconds
                .unwrap_or_default() as i64
        };
        let value = env_int_any(
            &[
                "GAIL_CANDIDATE_TIMEOUT_CAP_SECONDS",
                "REFINER_AI_CANDIDATE_TIMEOUT_CAP_SECONDS",
            ],
            default.max(0) as u64,
        );
        let base = (value > 0).then(|| value.max(1));
        // Approval reviews are deliberately small control-plane verdicts.
        // Keep them inside the interactive request window even when the
        // deployment sets a larger general candidate cap for solver work.
        // This preserves the 16,384-token general default while preventing a
        // policy gate from waiting behind a long generation.
        if task_tags.contains("approval") {
            return Some(base.unwrap_or(45).min(45));
        }
        if expected_json
            && (prompt_requests_execution_plan(prompt_text)
                || prompt_requests_manager_tool_call(prompt_text)
                || prompt_requests_signal_synthesis_output(prompt_text))
        {
            // Multi-agent planning and synthesis payloads (ExecutionPlan,
            // ManagerToolCall, SignalSynthesisOutput) need a full request
            // budget; forcing automation caps here collapses the response into
            // degraded no-op envelopes.
            return base;
        }
        let automation_request = expected_json
            || text_or_tags_indicate_automation(workflow, role, task_tags, prompt_text);
        if workload_class == WorkloadClass::Interactive && !automation_request {
            return base;
        }
        if !automation_request {
            return base;
        }
        let automation_default = self
            .inner
            .config
            .orchestration
            .automation_candidate_timeout_cap_seconds
            .unwrap_or(12);
        let automation_value = env_int_any(
            &[
                "GAIL_AUTOMATION_CANDIDATE_TIMEOUT_SECONDS",
                "GAIL_AUTOMATION_CANDIDATE_TIMEOUT_CAP_SECONDS",
                "REFINER_AI_AUTOMATION_CANDIDATE_TIMEOUT_SECONDS",
                "REFINER_AI_AUTOMATION_CANDIDATE_TIMEOUT_CAP_SECONDS",
            ],
            automation_default,
        );
        if automation_value == 0 {
            base
        } else {
            Some(
                base.map(|base| base.min(automation_value.max(1)))
                    .unwrap_or_else(|| automation_value.max(1)),
            )
        }
    }

    fn always_route_specialists(&self) -> bool {
        self.inner.config.orchestration.always_route_specialists
            || env_bool_any(
                &[
                    "GAIL_ALWAYS_ROUTE_SPECIALISTS",
                    "REFINER_SPECIALIST_ENGINES_ALWAYS_ROUTE",
                    "REFINER_NEUROMORPHIC_ALWAYS_ROUTE",
                    "REFINER_AARNN_ALWAYS_ROUTE",
                ],
                false,
            )
    }
}

fn summarize_llm_content(value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    format!(
        "<redacted chars={} sha256={}>",
        value.chars().count(),
        hex::encode(digest)
    )
}

impl ProviderCandidate {
    fn from_profile(mut profile: ProviderProfile) -> Self {
        let provider_type = normalize_provider_type(profile.provider_type.as_str());
        if profile.name.trim().is_empty() {
            profile.name = provider_type.clone();
        }
        let configured_model = profile.model.clone().unwrap_or_default();
        let specialties = infer_specialties(
            provider_type.as_str(),
            configured_model.as_str(),
            profile.source.as_deref(),
            &profile.specialties,
        );
        let roles = profile
            .roles
            .iter()
            .map(|item| normalize_key(item, "general"))
            .collect::<HashSet<_>>();
        let source = profile
            .source
            .clone()
            .unwrap_or_else(|| "config".to_string());
        let weight = profile.weight;
        let preferred = profile.preferred;
        let host_group = profile.host_group.clone();
        let priority_bias = profile.priority_bias;
        let usage_penalty_decay_seconds = profile.usage_penalty_decay_seconds.max(30.0);
        let max_concurrent_requests = profile.max_concurrent_requests.map(|value| value.max(1));
        let resource_cost_cpu = profile.resource_cost_cpu.max(0.0);
        let resource_cost_ram_mb = profile.resource_cost_ram_mb;
        let resource_cost_vram_mb = profile.resource_cost_vram_mb;
        let host_cpu_budget = profile.host_cpu_budget.filter(|value| *value > 0.0);
        let host_ram_budget_mb = profile.host_ram_budget_mb.filter(|value| *value > 0);
        let host_vram_budget_mb = profile.host_vram_budget_mb.filter(|value| *value > 0);
        let nmc_agent_id = profile.nmc_agent_id.clone();
        let nmc_host = profile.nmc_host.clone();
        Self {
            profile,
            source,
            provider_type,
            configured_model,
            preferred,
            weight,
            specialties,
            roles,
            host_group,
            priority_bias,
            usage_penalty_decay_seconds,
            max_concurrent_requests,
            resource_cost_cpu,
            resource_cost_ram_mb,
            resource_cost_vram_mb,
            host_cpu_budget,
            host_ram_budget_mb,
            host_vram_budget_mb,
            nmc_agent_id,
            nmc_host,
        }
    }

    fn candidate_id(&self) -> String {
        let endpoint_scope = self.endpoint_scope();
        format!(
            "{}/{}{}",
            self.provider_type,
            if self.configured_model.trim().is_empty() {
                "default"
            } else {
                self.configured_model.trim()
            },
            endpoint_scope
                .map(|scope| format!("@{scope}"))
                .unwrap_or_default()
        )
    }

    fn endpoint_scope(&self) -> Option<String> {
        if is_ollama_candidate(self) {
            let explicit_name = self.profile.name.trim();
            if !explicit_name.is_empty()
                && !explicit_name.eq_ignore_ascii_case(self.provider_type.as_str())
            {
                return Some(sanitize_candidate_scope(explicit_name, "endpoint"));
            }
            return self
                .profile
                .base_url
                .as_deref()
                .and_then(candidate_scope_from_base_url);
        }
        if !self.provider_type.eq_ignore_ascii_case("openai") {
            return None;
        }
        self.profile
            .base_url
            .as_deref()
            .and_then(candidate_scope_from_base_url)
    }

    fn label(&self, resolved_model: Option<&str>) -> String {
        let resolved = resolved_model
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| {
                if self.configured_model.trim().is_empty() {
                    "default"
                } else {
                    self.configured_model.trim()
                }
            });
        if !self.configured_model.trim().is_empty() && self.configured_model.trim() != resolved {
            format!(
                "{}/{} (configured {})",
                self.provider_type,
                resolved,
                self.configured_model.trim()
            )
        } else {
            format!("{}/{}", self.provider_type, resolved)
        }
    }

    fn summary(&self, resolved_model: Option<&str>) -> CandidateSummary {
        let resolved = resolved_model
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| {
                if self.configured_model.trim().is_empty() {
                    "default"
                } else {
                    self.configured_model.trim()
                }
            })
            .to_string();
        CandidateSummary {
            candidate_id: self.candidate_id(),
            provider: self.provider_type.clone(),
            model: resolved.clone(),
            configured_model: if self.configured_model.trim().is_empty() {
                resolved.clone()
            } else {
                self.configured_model.clone()
            },
            resolved_model: resolved,
            source: self.source.clone(),
            host_id: Some(candidate_host_label(self)),
            specialties: sorted_strings(self.specialties.clone()),
            roles: sorted_strings(self.roles.clone()),
        }
    }
}

fn dedupe_candidates(candidates: Vec<ProviderCandidate>) -> Vec<ProviderCandidate> {
    let mut seen = HashSet::new();
    let mut deduped = Vec::new();
    for candidate in candidates {
        let key = candidate_attempt_key(&candidate);
        if seen.insert(key) {
            deduped.push(candidate);
        }
    }
    deduped
}

fn candidate_attempt_key(candidate: &ProviderCandidate) -> String {
    format!(
        "{}::{}::{}",
        candidate.provider_type,
        candidate.configured_model.trim(),
        candidate.profile.base_url.as_deref().unwrap_or("").trim()
    )
}

/// Identity for equivalent inference work. Endpoint is intentionally excluded:
/// endpoint diversity belongs in fallback waves, not duplicate concurrent work.
fn candidate_model_key(candidate: &ProviderCandidate) -> String {
    format!(
        "{}::{}",
        candidate.provider_type.trim().to_ascii_lowercase(),
        candidate.configured_model.trim().to_ascii_lowercase(),
    )
}

fn append_local_ollama_fallback_candidate(candidates: &mut Vec<ProviderCandidate>) {
    if env_bool_any(
        &[
            "GAIL_DISABLE_OLLAMA_FALLBACK",
            "REFINER_AI_DISABLE_OLLAMA_FALLBACK",
        ],
        false,
    ) {
        return;
    }
    if candidates
        .iter()
        .any(|candidate| candidate.provider_type.eq_ignore_ascii_case("ollama"))
    {
        return;
    }
    let model = env_string_any(&["GAIL_OLLAMA_MODEL", "OLLAMA_MODEL", "OLLAMA_DEFAULT_MODEL"])
        .unwrap_or_else(|| "llama3.2".to_string());
    let base_url = local_ollama_fallback_base_url();
    candidates.push(ProviderCandidate::from_profile(ProviderProfile {
        name: "OllamaLocalFallback".to_string(),
        provider_type: "ollama".to_string(),
        model: Some(model),
        api_key: None,
        access_token: None,
        base_url: Some(base_url),
        roles: vec![
            "general".to_string(),
            "planner".to_string(),
            "reviewer".to_string(),
            "researcher".to_string(),
            "assistant".to_string(),
        ],
        specialties: vec![
            "local".to_string(),
            "privacy".to_string(),
            "code".to_string(),
            "planning".to_string(),
            "json".to_string(),
            "review".to_string(),
            "research".to_string(),
        ],
        weight: 0.12,
        preferred: false,
        source: Some("auto_local_fallback".to_string()),
        ..ProviderProfile::default()
    }));
}

/// Endpoint of the implicit Ollama local fallback candidate. The request
/// endpoint policy treats it as a configured `ollama` endpoint.
fn local_ollama_fallback_base_url() -> String {
    env_string_any(&["GAIL_OLLAMA_BASE_URL", "OLLAMA_BASE_URL", "OLLAMA_HOST"])
        .unwrap_or_else(|| "http://ollama.ollama.svc.cluster.local:11434".to_string())
}

fn request_timeout_with_cap(request_timeout: Option<u64>, timeout_cap: Option<u64>) -> Option<u64> {
    match (
        request_timeout.map(|value| value.max(1)),
        timeout_cap.map(|value| value.max(1)),
    ) {
        (Some(request_timeout), Some(timeout_cap)) => Some(request_timeout.min(timeout_cap)),
        (Some(request_timeout), None) => Some(request_timeout),
        (None, Some(timeout_cap)) => Some(timeout_cap),
        (None, None) => None,
    }
}

fn provider_candidate_is_usable(candidate: &ProviderCandidate) -> bool {
    provider_profile_is_usable(&candidate.profile)
}

fn profile_uses_local_context_default(profile: &ProviderProfile) -> bool {
    if normalize_provider_type(&profile.provider_type) == "ollama" {
        return true;
    }
    let Some(base_url) = profile.base_url.as_deref() else {
        return false;
    };
    let with_scheme = if base_url.contains("://") {
        base_url.to_string()
    } else {
        format!("http://{base_url}")
    };
    let Some(host) = reqwest::Url::parse(&with_scheme)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
    else {
        return false;
    };
    if host == "localhost"
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".svc")
        || host.ends_with(".svc.cluster.local")
    {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|address| match address {
            std::net::IpAddr::V4(address) => {
                address.is_private() || address.is_loopback() || address.is_link_local()
            }
            std::net::IpAddr::V6(address) => address.is_loopback() || address.is_unique_local(),
        })
}

pub(crate) fn provider_profile_is_usable(profile: &ProviderProfile) -> bool {
    let provider_type = normalize_provider_type(profile.provider_type.as_str());
    if provider_type.trim().is_empty() {
        return false;
    }
    match provider_type.as_str() {
        "openai" => {
            has_usable_value(profile.api_key.as_deref())
                || env_has_usable_value(&["OPENAI_API_KEY"])
        }
        "nvidia" => {
            has_usable_value(profile.api_key.as_deref())
                || env_has_usable_value(&["NVIDIA_API_KEY"])
        }
        "anthropic" => {
            has_usable_value(profile.api_key.as_deref())
                || env_has_usable_value(&[crate::providers::anthropic::ANTHROPIC_API_KEY_ENV])
        }
        "gemini" => {
            has_usable_value(profile.api_key.as_deref())
                || has_usable_value(profile.access_token.as_deref())
                || env_has_usable_value(&[
                    "GEMINI_API_KEY",
                    "GEMINI_ACCESS_TOKEN",
                    "GOOGLE_ACCESS_TOKEN",
                ])
        }
        "ollama" => true,
        _ => true,
    }
}

fn candidate_supports_role(candidate: &ProviderCandidate, role: &str) -> bool {
    let requested = normalize_key(role, "general");
    candidate.roles.is_empty()
        || candidate.roles.contains(&requested)
        // Older OpenAI-compatible callers omit `role`; Gail normalises that
        // to `general`, while legacy profiles commonly declare `assistant`.
        || (requested == "general" && candidate.roles.contains("assistant"))
}

fn has_usable_value(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| !looks_like_placeholder_secret(value))
        .unwrap_or(false)
}

fn env_has_usable_value(names: &[&str]) -> bool {
    names
        .iter()
        .any(|name| has_usable_value(env::var(name).ok().as_deref()))
}

fn looks_like_placeholder_secret(value: &str) -> bool {
    let trimmed = value.trim();
    let lowered = trimmed.to_ascii_lowercase();
    if matches!(
        lowered.as_str(),
        "none"
            | "null"
            | "nil"
            | "undefined"
            | "changeme"
            | "replace_me"
            | "redacted"
            | "<redacted>"
            | "***"
    ) {
        return true;
    }
    trimmed.starts_with("${")
        || (trimmed.starts_with('$') && trimmed.len() > 1)
        || (trimmed.starts_with("{{") && trimmed.ends_with("}}"))
}

fn candidate_host_label(candidate: &ProviderCandidate) -> String {
    candidate
        .host_group
        .as_deref()
        .or(candidate.nmc_host.as_deref())
        .or_else(|| candidate.profile.base_url.as_deref())
        .unwrap_or("unknown")
        .to_string()
}

/// Put the session's previous endpoint first in a wave. It replaces the
/// wave's last choice, so the wave size the dispatch policy chose is kept.
fn prefer_session_candidate(
    mut selected: Vec<ProviderCandidate>,
    session_pick: Option<ProviderCandidate>,
) -> Vec<ProviderCandidate> {
    let Some(pick) = session_pick else {
        return selected;
    };
    let pick_id = pick.candidate_id();
    let wave_len = selected.len().max(1);
    selected.retain(|candidate| candidate.candidate_id() != pick_id);
    selected.insert(0, pick);
    selected.truncate(wave_len);
    selected
}

fn select_ranked_candidates(
    ranked: Vec<RankedCandidate>,
    max_candidates: usize,
    deduplicate_models: bool,
) -> Vec<ProviderCandidate> {
    let target = max_candidates.max(1);
    let mut selected = Vec::new();
    let mut selected_ids = HashSet::new();
    let mut selected_models = HashSet::new();
    let mut selected_provider_types = HashSet::new();
    // `rank_candidate` folds the current candidate/host capacity snapshot
    // into `health_ok`. Prefer healthy endpoints with the highest observed
    // generation throughput. Model size and the full routing score remain
    // deterministic tie-breakers for endpoints without throughput history.
    let mut ordered = ranked.iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| {
        right
            .health_ok
            .cmp(&left.health_ok)
            .then_with(|| {
                match (
                    right.generation_tokens_per_second,
                    left.generation_tokens_per_second,
                ) {
                    (Some(right), Some(left)) => right
                        .partial_cmp(&left)
                        .unwrap_or(std::cmp::Ordering::Equal),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                }
            })
            .then_with(|| {
                model_size_tier(&right.candidate.configured_model)
                    .cmp(&model_size_tier(&left.candidate.configured_model))
            })
    });
    let local_fallback = if target >= 2 {
        best_local_fallback_candidate(&ranked)
    } else {
        None
    };

    // First pass preserves the existing preference for distinct provider
    // families. `ordered` already puts healthy/high-tier candidates first.
    for item in &ordered {
        if selected_provider_types.contains(&item.candidate.provider_type) {
            continue;
        }
        let candidate_key = candidate_attempt_key(&item.candidate);
        let model_key = candidate_model_key(&item.candidate);
        if deduplicate_models && selected_models.contains(&model_key) {
            continue;
        }
        if selected_ids.insert(candidate_key) {
            selected_provider_types.insert(item.candidate.provider_type.clone());
            selected_models.insert(model_key);
            selected.push(item.candidate.clone());
            if selected.len() == target {
                return ensure_local_fallback_selected(
                    selected,
                    local_fallback,
                    target,
                    deduplicate_models,
                );
            }
        }
    }

    for item in &ordered {
        let candidate_key = candidate_attempt_key(&item.candidate);
        let model_key = candidate_model_key(&item.candidate);
        if deduplicate_models && selected_models.contains(&model_key) {
            continue;
        }
        if selected_ids.insert(candidate_key) {
            selected_models.insert(model_key);
            selected.push(item.candidate.clone());
            if selected.len() == target {
                return ensure_local_fallback_selected(
                    selected,
                    local_fallback,
                    target,
                    deduplicate_models,
                );
            }
        }
    }

    ensure_local_fallback_selected(selected, local_fallback, target, deduplicate_models)
}

/// Select the shortest expected useful completion rather than blindly racing
/// the highest-ranked providers. A second provider is raced only when its
/// quality-adjusted ETA is within the configured window of the best candidate;
/// the rest remain ordered fallbacks. This lets a fast but busy provider lose
/// the next request to a slower idle provider when the latter will finish
/// sooner, while preserving redundancy for near-ties.
fn select_adaptive_candidates(
    ranked: Vec<RankedCandidate>,
    max_candidates: usize,
    deduplicate_models: bool,
    estimates: &HashMap<String, CandidateDispatchEstimate>,
) -> Vec<ProviderCandidate> {
    if ranked.is_empty() {
        return Vec::new();
    }
    let mut ordered = ranked;
    ordered.sort_by(|left, right| {
        let left_eta = estimates
            .get(&left.candidate.candidate_id())
            .map(|estimate| estimate.estimated_useful_completion_ms)
            .unwrap_or(f64::INFINITY);
        let right_eta = estimates
            .get(&right.candidate.candidate_id())
            .map(|estimate| estimate.estimated_useful_completion_ms)
            .unwrap_or(f64::INFINITY);
        left_eta
            .total_cmp(&right_eta)
            .then_with(|| right.health_ok.cmp(&left.health_ok))
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let best_eta = estimates
        .get(&ordered[0].candidate.candidate_id())
        .map(|estimate| estimate.estimated_useful_completion_ms)
        .unwrap_or(5_000.0);
    let policy = adaptive_dispatch_policy(estimates, max_candidates);
    let frontier = best_eta + policy.race_window_ms;
    let race_limit = policy.max_raced_candidates;
    let fallback = ordered.first().cloned();
    let competitive = ordered
        .into_iter()
        .filter(|item| {
            estimates
                .get(&item.candidate.candidate_id())
                .map(|estimate| estimate.estimated_useful_completion_ms <= frontier)
                .unwrap_or(false)
        })
        .take(race_limit)
        .collect::<Vec<_>>();
    let competitive = if competitive.is_empty() {
        vec![fallback.expect("adaptive candidates are non-empty")]
    } else {
        competitive
    };
    let target = competitive.len().min(max_candidates.max(1));
    let mut selected = Vec::with_capacity(target);
    let mut ids = HashSet::new();
    let mut models = HashSet::new();
    let mut providers = HashSet::new();
    for item in competitive.iter() {
        let candidate_id = item.candidate.candidate_id();
        let model_key = candidate_model_key(&item.candidate);
        if providers.contains(&item.candidate.provider_type)
            || (deduplicate_models && models.contains(&model_key))
        {
            continue;
        }
        if ids.insert(candidate_id) {
            providers.insert(item.candidate.provider_type.clone());
            models.insert(model_key);
            selected.push(item.candidate.clone());
            if selected.len() == target {
                return selected;
            }
        }
    }
    for item in competitive {
        let candidate_id = item.candidate.candidate_id();
        let model_key = candidate_model_key(&item.candidate);
        if deduplicate_models && models.contains(&model_key) {
            continue;
        }
        if ids.insert(candidate_id) {
            models.insert(model_key);
            selected.push(item.candidate);
            if selected.len() == target {
                break;
            }
        }
    }
    selected
}

fn ranked_candidate_is_capacity_available(
    ranked: &[RankedCandidate],
    candidate: &ProviderCandidate,
) -> bool {
    ranked
        .iter()
        .find(|item| item.candidate.candidate_id() == candidate.candidate_id())
        .is_some_and(|item| item.health_ok)
}

fn round_robin_context(
    ranked: &[RankedCandidate],
    workflow: &str,
    role: &str,
) -> Option<RoundRobinContext> {
    let anchor = ranked
        .iter()
        .find(|item| item.health_ok)
        .or_else(|| ranked.first())?;
    let provider_key = normalize_key(anchor.candidate.provider_type.as_str(), "openai");
    let model_key = normalize_key(anchor.candidate.configured_model.as_str(), "");
    if provider_key.is_empty() || model_key.is_empty() {
        return None;
    }
    let group_size = ranked
        .iter()
        .filter(|item| candidate_matches_round_robin_group(item, &provider_key, &model_key))
        .count();
    if group_size < 2 {
        return None;
    }
    Some(RoundRobinContext {
        provider_key: provider_key.clone(),
        model_key: model_key.clone(),
        key: format!("{workflow}:{role}:{provider_key}:{model_key}"),
        group_size,
    })
}

fn reorder_ranked_candidates_for_round_robin(
    ranked: Vec<RankedCandidate>,
    context: &RoundRobinContext,
    offset: usize,
) -> Vec<RankedCandidate> {
    if ranked.len() < 2 || context.group_size < 2 {
        return ranked;
    }
    let mut group = Vec::with_capacity(context.group_size);
    let mut rest = Vec::with_capacity(ranked.len().saturating_sub(context.group_size));
    for item in ranked {
        if candidate_matches_round_robin_group(&item, &context.provider_key, &context.model_key) {
            group.push(item);
        } else {
            rest.push(item);
        }
    }
    if group.len() < 2 {
        group.extend(rest);
        return group;
    }
    let group_len = group.len();
    group.rotate_left(offset % group_len);
    let mut healthy = Vec::with_capacity(group.len());
    let mut unhealthy = Vec::new();
    for item in group {
        if item.health_ok {
            healthy.push(item);
        } else {
            unhealthy.push(item);
        }
    }
    healthy.extend(unhealthy);
    healthy.extend(rest);
    healthy
}

fn candidate_matches_round_robin_group(
    item: &RankedCandidate,
    provider_key: &str,
    model_key: &str,
) -> bool {
    normalize_key(item.candidate.provider_type.as_str(), "openai") == provider_key
        && normalize_key(item.candidate.configured_model.as_str(), "") == model_key
}

fn suggested_pool_size(cpu_cores: usize, configured: usize, divisor: usize) -> usize {
    let derived = if divisor == 0 {
        cpu_cores
    } else {
        cpu_cores / divisor
    }
    .clamp(1, 4096);
    configured.max(derived).clamp(1, 4096)
}

/// Cloud/API profiles do not always declare a concurrency limit. This is a
/// cold-start seed for the virtual lane count used by ETA calculation; once
/// useful service and queue observations exist it is adjusted per candidate.
fn default_provider_concurrency_seed() -> usize {
    env_int_any(&["GAIL_DEFAULT_PROVIDER_CONCURRENCY"], 4).clamp(1, 64) as usize
}

fn adaptive_race_window_seed_ms() -> f64 {
    env_float_any(&["GAIL_ADAPTIVE_RACE_WINDOW_MS"], 750.0).clamp(0.0, 30_000.0)
}

fn adaptive_race_candidate_seed(target: usize) -> usize {
    env_int_any(&["GAIL_ADAPTIVE_MAX_RACED_CANDIDATES"], 2).clamp(1, target.max(1) as u64) as usize
}

fn adaptive_provider_parallelism(capacity: &crate::metrics::CandidateCapacityEstimate) -> usize {
    let seed = default_provider_concurrency_seed();
    if capacity.samples < 4 {
        return seed;
    }
    let Some(service_time_ms) = capacity.service_time_ms.filter(|value| *value > 0.0) else {
        return seed;
    };
    let queue_ratio = capacity.queue_wait_ms.unwrap_or_default().max(0.0) / service_time_ms;
    let mut lanes = seed as isize;
    if capacity.useful_rate < 0.5 || queue_ratio > 0.75 {
        lanes -= 1;
    } else if capacity.useful_rate > 0.85 && queue_ratio < 0.15 {
        lanes += 1;
        if capacity.samples >= 20 && queue_ratio < 0.05 {
            lanes += 1;
        }
    }
    lanes.clamp(1, 64) as usize
}

#[derive(Clone, Copy, Debug)]
struct AdaptiveDispatchPolicy {
    race_window_ms: f64,
    max_raced_candidates: usize,
}

fn adaptive_dispatch_policy(
    estimates: &HashMap<String, CandidateDispatchEstimate>,
    max_candidates: usize,
) -> AdaptiveDispatchPolicy {
    let seed_window = adaptive_race_window_seed_ms();
    let seed_raced = adaptive_race_candidate_seed(max_candidates);
    let confidence = estimates
        .values()
        .map(|estimate| estimate.samples)
        .max()
        .unwrap_or_default() as f64
        / 20.0;
    let confidence = confidence.clamp(0.0, 1.0);
    let best_service_ms = estimates
        .values()
        .map(|estimate| estimate.service_time_ms)
        .filter(|value| value.is_finite() && *value > 0.0)
        .min_by(f64::total_cmp)
        .unwrap_or(5_000.0);
    // A fixed millisecond window is too wide for short requests and too
    // narrow for long generations. Use the seed during cold start, then
    // converge towards a fraction of the observed service time.
    let learned_window_ms = (best_service_ms * 0.20).clamp(100.0, 3_000.0);
    let race_window_ms =
        (seed_window * (1.0 - confidence) + learned_window_ms * confidence).clamp(50.0, 3_000.0);
    let best_eta = estimates
        .values()
        .map(|estimate| estimate.estimated_useful_completion_ms)
        .filter(|value| value.is_finite() && *value > 0.0)
        .min_by(f64::total_cmp)
        .unwrap_or(5_000.0);
    let near_tie_count = estimates
        .values()
        .filter(|estimate| estimate.estimated_useful_completion_ms <= best_eta + race_window_ms)
        .count();
    let learned_raced = if near_tie_count <= 1 {
        1
    } else {
        (near_tie_count as f64).sqrt().ceil() as usize
    };
    let max_raced_candidates = ((seed_raced as f64 * (1.0 - confidence))
        + (learned_raced as f64 * confidence))
        .round()
        .clamp(1.0, max_candidates.max(1) as f64) as usize;
    AdaptiveDispatchPolicy {
        race_window_ms,
        max_raced_candidates,
    }
}

fn current_ts() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn best_local_fallback_candidate(ranked: &[RankedCandidate]) -> Option<ProviderCandidate> {
    ranked
        .iter()
        .filter(|item| candidate_is_local_fallback(&item.candidate))
        .max_by(|left, right| {
            left.health_ok.cmp(&right.health_ok).then_with(|| {
                left.score
                    .partial_cmp(&right.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .map(|item| item.candidate.clone())
}

fn candidate_is_local_fallback(candidate: &ProviderCandidate) -> bool {
    candidate.provider_type.eq_ignore_ascii_case("ollama")
        || candidate.specialties.iter().any(|item| item == "local")
}

fn is_ollama_candidate(candidate: &ProviderCandidate) -> bool {
    candidate.provider_type.eq_ignore_ascii_case("ollama")
}

fn ollama_saturation_backoff_seconds() -> f64 {
    env_float_any(&["GAIL_OLLAMA_SATURATION_BACKOFF_SECONDS"], 20.0).max(1.0)
}

fn ollama_transient_health_ttl_seconds() -> f64 {
    env_float_any(&["GAIL_OLLAMA_TRANSIENT_HEALTH_TTL_SECONDS"], 30.0).max(1.0)
}

/// Native llama.cpp endpoints disappear during host reboots while Gail keeps
/// running. Keep both positive and failed endpoint probes short-lived so a
/// persisted health snapshot cannot hide a recovered node (or keep routing
/// to a node that has just gone down) for the general provider TTL.
fn local_llamacpp_health_ttl_seconds() -> f64 {
    env_float_any(&["GAIL_LOCAL_HEALTH_TTL_SECONDS"], 30.0).max(5.0)
}

fn is_local_llamacpp_candidate(candidate: &ProviderCandidate) -> bool {
    // Both the primary and optional trained llama.cpp profiles are managed
    // by Ansible.  Treat the trained source as local too; otherwise it falls
    // back to the general provider TTL and a stale positive snapshot can
    // keep routing requests to an endpoint that is no longer listening.
    candidate
        .source
        .to_ascii_lowercase()
        .starts_with("ansible_llamacpp")
}

fn cached_health_ttl_seconds(
    is_ollama: bool,
    is_local_llamacpp: bool,
    mode: Option<&str>,
    default_ttl: f64,
) -> f64 {
    if is_local_llamacpp {
        return local_llamacpp_health_ttl_seconds();
    }
    if !is_ollama {
        return default_ttl;
    }
    match mode.map(|value| value.trim().to_ascii_lowercase()) {
        Some(mode) if mode == "ollama_saturated" => ollama_saturation_backoff_seconds(),
        Some(mode)
            if matches!(
                mode.as_str(),
                "timeout" | "upstream" | "resource_saturated" | "runtime_error" | "error"
            ) =>
        {
            ollama_transient_health_ttl_seconds()
        }
        _ => default_ttl,
    }
}

fn host_budget_ratio(candidate: &ProviderCandidate, usage: &HostLoad) -> f64 {
    let mut ratios = Vec::new();
    if let Some(cpu_budget) = candidate.host_cpu_budget.filter(|value| *value > 0.0) {
        ratios.push(usage.cpu / cpu_budget);
    }
    if let Some(ram_budget_mb) = candidate.host_ram_budget_mb.filter(|value| *value > 0) {
        ratios.push(usage.ram_mb as f64 / ram_budget_mb as f64);
    }
    if let Some(vram_budget_mb) = candidate.host_vram_budget_mb.filter(|value| *value > 0) {
        ratios.push(usage.vram_mb as f64 / vram_budget_mb as f64);
    }
    ratios
        .into_iter()
        .fold(0.0_f64, |acc, value| acc.max(value))
        .max(0.0)
}

fn host_budget_exceeded(candidate: &ProviderCandidate, usage: &HostLoad) -> bool {
    host_budget_ratio(candidate, usage) > 1.0
}

fn ensure_local_fallback_selected(
    mut selected: Vec<ProviderCandidate>,
    local_fallback: Option<ProviderCandidate>,
    target: usize,
    deduplicate_models: bool,
) -> Vec<ProviderCandidate> {
    let Some(local_fallback) = local_fallback else {
        return selected;
    };
    if selected
        .iter()
        .any(|candidate| candidate.candidate_id() == local_fallback.candidate_id())
    {
        return selected;
    }
    if deduplicate_models
        && selected
            .iter()
            .any(|candidate| candidate_model_key(candidate) == candidate_model_key(&local_fallback))
    {
        return selected;
    }
    if selected.len() < target {
        selected.push(local_fallback);
    } else if target >= 2 {
        selected.pop();
        selected.push(local_fallback);
    }
    selected
}

fn ranked_candidate_is_in_quota_backoff(item: &RankedCandidate) -> bool {
    !item.health_ok
        && item
            .health_mode
            .as_deref()
            .is_some_and(|mode| mode.eq_ignore_ascii_case("quota"))
}

fn ranked_candidate_is_in_provider_backoff(item: &RankedCandidate) -> bool {
    ranked_candidate_is_in_quota_backoff(item)
        || (!item.health_ok
            && item.health_mode.as_deref().is_some_and(|mode| {
                [
                    "upstream",
                    "timeout",
                    "error",
                    "runtime_error",
                    "ollama_saturated",
                    "resource_saturated",
                    "nmc_constrained",
                    "provider_backoff",
                    "unconfigured",
                    "missing_endpoint",
                    BUSY_HEALTH_MODE,
                ]
                .iter()
                .any(|item| mode.eq_ignore_ascii_case(item))
            }))
}

fn ranked_candidate_is_transient_backoff(item: &RankedCandidate) -> bool {
    !item.health_ok
        && item.health_mode.as_deref().is_some_and(|mode| {
            [
                "upstream",
                "timeout",
                "ollama_saturated",
                "resource_saturated",
                "provider_backoff",
                "nmc_constrained",
                BUSY_HEALTH_MODE,
            ]
            .iter()
            .any(|item| mode.eq_ignore_ascii_case(item))
        })
}

/// Health mode for a local llama.cpp endpoint whose readiness probe was
/// skipped or discarded because Gail had requests in flight there. It is
/// transient backoff: the endpoint is occupied, not failing.
const BUSY_HEALTH_MODE: &str = "busy";

/// Health to report for a local llama.cpp endpoint that is serving Gail's
/// own requests, in place of a readiness probe that would only measure
/// Gail's queue.
///
/// Good recorded health stands. A generic probe failure (no mode, or
/// `error`) is what a probe queued on a busy single-slot host produces, so
/// it becomes `busy`. A specific failure recorded by a real request (quota,
/// timeout, missing endpoint and so on) is kept.
fn busy_local_llamacpp_health(cached: HealthBucket, in_flight: usize) -> ProviderHealth {
    let generic_failure = cached.mode.as_deref().is_none_or(|mode| {
        mode.eq_ignore_ascii_case("error") || mode.eq_ignore_ascii_case(BUSY_HEALTH_MODE)
    });
    if cached.ok == Some(true) || !generic_failure {
        return ProviderHealth {
            ok: cached.ok.unwrap_or(false),
            status_code: None,
            latency_ms: cached.latency_ms,
            message: cached.message,
            mode: cached.mode,
        };
    }
    ProviderHealth {
        ok: false,
        status_code: None,
        latency_ms: cached.latency_ms,
        message: Some(format!(
            "local llama.cpp endpoint is serving {in_flight} Gail request(s); readiness probe deferred until they finish"
        )),
        mode: Some(BUSY_HEALTH_MODE.to_string()),
    }
}

/// Whether a failed readiness probe only measured Gail's own queue: it got
/// no HTTP response, ran for its whole timeout, and Gail has requests in
/// flight to the same endpoint. A fast failure, such as a refused
/// connection or a bad response, is still a real failure.
fn health_probe_failure_is_busy(
    health: &ProviderHealth,
    probe_elapsed: Duration,
    probe_timeout: Duration,
    in_flight: usize,
) -> bool {
    !health.ok && health.status_code.is_none() && in_flight > 0 && probe_elapsed >= probe_timeout
}

/// Bounds for the `Retry-After` hint on an adaptive-backoff 503.
const ADAPTIVE_BACKOFF_RETRY_AFTER_MIN_SECONDS: u64 = 5;
const ADAPTIVE_BACKOFF_RETRY_AFTER_MAX_SECONDS: u64 = 300;

/// `Retry-After` for an adaptive-backoff 503: the seconds until the first
/// candidate in backoff is due to be evaluated again, from each candidate's
/// remaining health window. `None` when no window is known.
fn adaptive_backoff_retry_after_seconds(windows: impl IntoIterator<Item = f64>) -> Option<u64> {
    let earliest = windows
        .into_iter()
        .filter(|seconds| seconds.is_finite())
        .reduce(f64::min)?;
    Some((earliest.max(0.0).ceil() as u64).clamp(
        ADAPTIVE_BACKOFF_RETRY_AFTER_MIN_SECONDS,
        ADAPTIVE_BACKOFF_RETRY_AFTER_MAX_SECONDS,
    ))
}

/// Seconds until Gail evaluates a backoff candidate again. Recorded health
/// expires after its cache TTL. Backoff derived from current load (`busy`,
/// `resource_saturated`, `nmc_constrained`) lasts until a slot frees, which
/// Gail cannot predict, so it is given one full TTL.
fn backoff_candidate_window_seconds(
    mode: Option<&str>,
    checked_at: Option<f64>,
    ttl_seconds: f64,
    now: f64,
) -> f64 {
    let load_derived = mode.is_some_and(|mode| {
        [BUSY_HEALTH_MODE, "resource_saturated", "nmc_constrained"]
            .iter()
            .any(|item| mode.eq_ignore_ascii_case(item))
    });
    match checked_at {
        Some(checked_at) if !load_derived => checked_at + ttl_seconds - now,
        _ => ttl_seconds,
    }
}

/// The candidates a fallback wave may dispatch to.
#[derive(Debug, Default)]
struct WaveDispatchPool {
    /// Healthy candidates (not in provider backoff) inside the useful
    /// dispatch budget or, when every candidate is over the budget, the
    /// healthy candidates over it.
    remaining: Vec<RankedCandidate>,
    /// Every candidate is over the useful dispatch budget, so the wave sends
    /// one ranked, bounded request instead of racing.
    all_over_budget: bool,
    /// Candidates left out because their useful ETA exceeds the budget.
    skipped_over_budget: usize,
    /// Healthy candidates left out only by the ETA. When every candidate
    /// inside the budget is in provider backoff and no transient-backoff
    /// probe runs, the wave falls back to these instead of answering 503.
    over_budget_fallback: Vec<RankedCandidate>,
}

/// Split the unattempted candidates by the useful dispatch budget.
///
/// Candidates whose queue-adjusted useful ETA exceeds the request budget
/// are left out while a candidate inside the budget can take the request.
/// The ETA is an estimate, so it never rejects a request on its own: the
/// healthy candidates it leaves out stay available as a bounded fallback.
fn wave_dispatch_pool(
    unattempted: &[RankedCandidate],
    estimates: &HashMap<String, CandidateDispatchEstimate>,
    timeout_cap_seconds: Option<u64>,
) -> WaveDispatchPool {
    let healthy = |candidates: &[&RankedCandidate]| {
        candidates
            .iter()
            .filter(|item| !ranked_candidate_is_in_provider_backoff(item))
            .map(|item| (*item).clone())
            .collect::<Vec<_>>()
    };
    let Some(budget_ms) = timeout_cap_seconds.map(|seconds| seconds.saturating_mul(1_000) as f64)
    else {
        return WaveDispatchPool {
            remaining: healthy(&unattempted.iter().collect::<Vec<_>>()),
            ..WaveDispatchPool::default()
        };
    };
    let (within_budget, over_budget): (Vec<&RankedCandidate>, Vec<&RankedCandidate>) =
        unattempted.iter().partition(|item| {
            estimates
                .get(&item.candidate.candidate_id())
                .is_none_or(|estimate| estimate.estimated_useful_completion_ms <= budget_ms)
        });
    if within_budget.is_empty() {
        return WaveDispatchPool {
            remaining: healthy(&over_budget),
            all_over_budget: !over_budget.is_empty(),
            ..WaveDispatchPool::default()
        };
    }
    WaveDispatchPool {
        remaining: healthy(&within_budget),
        all_over_budget: false,
        skipped_over_budget: over_budget.len(),
        over_budget_fallback: healthy(&over_budget),
    }
}

fn should_probe_transient_backoff_candidates(
    workflow: &str,
    role: &str,
    expected_json: bool,
    task_tags: &HashSet<String>,
    prompt_text: &str,
) -> bool {
    if env_bool_any(
        &[
            "GAIL_DISABLE_TRANSIENT_BACKOFF_PROBE",
            "REFINER_AI_DISABLE_TRANSIENT_BACKOFF_PROBE",
        ],
        false,
    ) {
        return false;
    }
    if env_bool_any(
        &[
            "GAIL_ALWAYS_TRANSIENT_BACKOFF_PROBE",
            "REFINER_AI_ALWAYS_TRANSIENT_BACKOFF_PROBE",
        ],
        false,
    ) {
        return true;
    }
    if is_interactive_workflow(workflow, role) {
        return false;
    }
    expected_json || text_or_tags_indicate_automation(workflow, role, task_tags, prompt_text)
}

fn transient_backoff_probe_target(wave_size: usize, candidate_count: usize) -> usize {
    let configured = env_int_any(
        &[
            "GAIL_TRANSIENT_BACKOFF_PROBE_CANDIDATES",
            "REFINER_AI_TRANSIENT_BACKOFF_PROBE_CANDIDATES",
        ],
        2,
    ) as usize;
    transient_backoff_probe_target_with_config(wave_size, candidate_count, configured)
}

fn transient_backoff_probe_target_with_config(
    wave_size: usize,
    candidate_count: usize,
    configured: usize,
) -> usize {
    configured
        .max(wave_size.max(1))
        .max(1)
        .min(candidate_count.max(1))
}

fn message_indicates_provider_backoff(message: &str) -> bool {
    message_indicates_quota(message)
        || message_indicates_ollama_saturation(message)
        || message_indicates_resource_saturation(message)
        || message_indicates_nmc_constrained(message)
        || message_indicates_provider_auth_failure(message)
        || message_indicates_transient_provider_failure(message)
}

fn candidate_uses_provider_family_backoff(candidate: &ProviderCandidate) -> bool {
    if is_ollama_candidate(candidate) {
        return false;
    }
    !candidate_has_explicit_endpoint(candidate)
}

fn candidate_has_explicit_endpoint(candidate: &ProviderCandidate) -> bool {
    candidate
        .profile
        .base_url
        .as_deref()
        .is_some_and(|value| !value.trim().is_empty())
}

fn error_should_backoff_provider_family(candidate: &ProviderCandidate, message: &str) -> bool {
    if !candidate_uses_provider_family_backoff(candidate) {
        return message_indicates_quota(message)
            || message_indicates_provider_auth_failure(message);
    }
    message_indicates_provider_backoff(message)
}

fn message_indicates_ollama_saturation(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("local ollama request queue is saturated")
        || lowered.contains("local model service is saturated")
}

fn message_indicates_resource_saturation(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("configured concurrency/resource budget is exhausted")
        || lowered.contains("resource budget exhausted")
        || lowered.contains("workload pool is saturated")
}

fn message_indicates_nmc_constrained(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("nmc/tracey telemetry reports constrained capacity")
        || lowered.contains("nmc telemetry reports constrained capacity")
        || lowered.contains("nmc_constrained")
}

fn message_indicates_transient_provider_failure(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    if message_indicates_provider_auth_failure(message)
        || message_indicates_permanent_model_failure(message)
    {
        return false;
    }
    lowered.contains("upstream error")
        || lowered.contains("bad gateway")
        || lowered.contains("gateway timeout")
        || lowered.contains("error sending request")
        || lowered.contains("connection reset")
        || lowered.contains("connection closed")
        || lowered.contains("http 502")
        || lowered.contains("http 503")
        || lowered.contains("http 504")
        || lowered.contains("status 502")
        || lowered.contains("status 503")
        || lowered.contains("status 504")
        || lowered.contains(" 502 ")
        || lowered.contains(" 503 ")
        || lowered.contains(" 504 ")
}

fn message_indicates_provider_auth_failure(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("authentication failed")
        || lowered.contains("unauthorized")
        || lowered.contains("forbidden")
        || lowered.contains("invalid api key")
        || lowered.contains("status\":401")
        || lowered.contains("status\":403")
        || lowered.contains("status 401")
        || lowered.contains("status 403")
        || lowered.contains("http 401")
        || lowered.contains("http 403")
}

fn message_indicates_permanent_model_failure(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("end of life")
        || lowered.contains("no longer available")
        || lowered.contains("not found for account")
        || lowered.contains("status\":404")
        || lowered.contains("status\":410")
        || lowered.contains("status 404")
        || lowered.contains("status 410")
        || lowered.contains("http 404")
        || lowered.contains("http 410")
        || lowered.contains("\"title\":\"gone\"")
        || lowered.contains("\"title\":\"not found\"")
}

fn runtime_failure_health_bucket(error: Option<&str>, latency_ms: Option<u64>) -> HealthBucket {
    let lowered = error.unwrap_or_default().to_ascii_lowercase();
    let mode = if message_indicates_ollama_saturation(error.unwrap_or_default()) {
        "ollama_saturated"
    } else if message_indicates_resource_saturation(error.unwrap_or_default()) {
        "resource_saturated"
    } else if message_indicates_nmc_constrained(error.unwrap_or_default()) {
        "nmc_constrained"
    } else if lowered.contains("timeout") || lowered.contains("timed out") {
        "timeout"
    } else if message_indicates_quota(error.unwrap_or_default()) {
        "quota"
    } else if message_indicates_provider_auth_failure(error.unwrap_or_default())
        || lowered.contains("not configured")
        || lowered.contains("unsupported")
    {
        "unconfigured"
    } else if message_indicates_permanent_model_failure(error.unwrap_or_default()) {
        "missing_endpoint"
    } else if message_indicates_transient_provider_failure(error.unwrap_or_default()) {
        "upstream"
    } else {
        "runtime_error"
    };
    HealthBucket {
        ok: Some(false),
        mode: Some(mode.to_string()),
        checked_at: None,
        latency_ms,
        message: error.map(ToOwned::to_owned),
    }
}

fn is_dispatch_capacity_race(error: Option<&str>) -> bool {
    error.is_some_and(|message| {
        message
            .to_ascii_lowercase()
            .contains("capacity was unavailable at dispatch (reservation race;")
    })
}

fn severity_for_issue_category(category: &str) -> &'static str {
    match category {
        "quota" | "upstream" | "timeout" => "warning",
        "unconfigured" | "missing_endpoint" => "critical",
        _ => "warning",
    }
}

fn orchestration_failure_status(message: &str) -> Option<StatusCode> {
    let mode = runtime_failure_health_bucket(Some(message), None)
        .mode
        .unwrap_or_default();
    match mode.as_str() {
        "quota" => Some(StatusCode::TOO_MANY_REQUESTS),
        "timeout" => Some(StatusCode::GATEWAY_TIMEOUT),
        "resource_saturated" | "ollama_saturated" | "nmc_constrained" => {
            Some(StatusCode::SERVICE_UNAVAILABLE)
        }
        "upstream" => Some(StatusCode::BAD_GATEWAY),
        "unconfigured" | "missing_endpoint" => Some(StatusCode::BAD_GATEWAY),
        _ => {
            let lowered = message.to_ascii_lowercase();
            if lowered.contains("adaptive backoff") || lowered.contains("retry after") {
                Some(StatusCode::SERVICE_UNAVAILABLE)
            } else {
                None
            }
        }
    }
}

fn infer_specialties(
    provider_type: &str,
    model: &str,
    source: Option<&str>,
    configured: &[String],
) -> HashSet<String> {
    let mut specialties = default_routing_profiles().base_provider_specialties(provider_type);
    let lowered_model = model.to_ascii_lowercase();
    if lowered_model.contains("codex") {
        specialties.extend(
            ["code", "planning", "review"]
                .into_iter()
                .map(ToOwned::to_owned),
        );
    }
    if lowered_model.contains("flash")
        || lowered_model.contains("mini")
        || lowered_model.contains("small")
    {
        specialties.insert("fast".to_string());
    }
    if lowered_model.contains("pro") || lowered_model.contains("o3") || lowered_model.contains("o4")
    {
        specialties.insert("reasoning".to_string());
    }
    if lowered_model.contains("embed") {
        specialties.insert("retrieval".to_string());
    }
    if source
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("local")
    {
        specialties.insert("local".to_string());
    }
    specialties.extend(
        configured
            .iter()
            .map(|item| normalize_key(item, "general"))
            .filter(|item| !item.is_empty()),
    );
    specialties
}

fn workflow_tags(workflow: &str, role: &str, text: &str) -> HashSet<String> {
    default_routing_profiles().workflow_tags(workflow, role, text)
}

fn expected_json(messages: &[crate::models::ChatMessage], system: Option<&str>) -> bool {
    let text = flatten_prompt_text(messages, system).to_ascii_lowercase();
    [
        "return only valid json",
        "respond with json only",
        "valid json",
        "json with keys",
        "output only json",
        "schema",
    ]
    .iter()
    .any(|hint| text.contains(hint))
}

fn request_category_expects_json(request_category: Option<&str>) -> bool {
    request_category
        .unwrap_or_default()
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .map(|part| part.trim().to_ascii_lowercase())
        .any(|part| matches!(part.as_str(), "json" | "structured_data"))
}

fn try_parse_json(text: &str) -> Option<Value> {
    let payload = text.trim();
    if payload.is_empty() {
        return None;
    }
    serde_json::from_str(payload).ok().or_else(|| {
        if payload.starts_with("```") && payload.ends_with("```") {
            let inner = payload
                .trim_matches('`')
                .trim()
                .strip_prefix("json")
                .unwrap_or(payload.trim_matches('`').trim())
                .trim();
            serde_json::from_str(inner).ok()
        } else {
            None
        }
    })
}

fn quality_score(text: &str, expected_json: bool) -> f64 {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return -3.0;
    }
    let lowered = cleaned.to_ascii_lowercase();
    let obvious_non_answers = [
        "i can't help",
        "i cannot help",
        "i'm unable",
        "i am unable",
        "cannot answer",
        "no answer",
        "service unavailable",
        "model not found",
        "upstream error",
        "as an ai language model",
    ];
    if obvious_non_answers
        .iter()
        .any(|marker| lowered.contains(marker))
        || matches!(lowered.as_str(), "n/a" | "null" | "none" | "..." | "-")
    {
        return -1.5;
    }
    let mut score = 0.6;
    if cleaned.len() >= 40 {
        score += 0.35;
    }
    if expected_json {
        match try_parse_json(cleaned) {
            Some(Value::Object(value)) if !value.is_empty() => score += 2.45,
            Some(Value::Array(value)) if !value.is_empty() => score += 2.35,
            Some(Value::Object(_)) | Some(Value::Array(_)) | Some(Value::Null) => {
                return -1.5;
            }
            Some(_) => score += 2.2,
            None => score -= 2.0,
        }
    }
    if expected_json && cleaned.contains("```") {
        score -= 0.4;
    }
    score
}

/// Quality of one provider reply: a native tool call is scored on its own
/// structure (it has no text to score), anything else by `quality_score`.
fn invocation_quality(response: &ProviderInvocationResponse, expected_json: bool) -> f64 {
    match response.tool_calls() {
        Some(calls) => crate::agentic::tool_calls_quality(calls),
        None => quality_score(&response.text, expected_json),
    }
}

fn local_usage_telemetry(response: &ProviderInvocationResponse) -> LocalUsageTelemetry {
    let mut telemetry = LocalUsageTelemetry::default();
    if let Some(raw) = response.raw.as_ref()
        && let Some(local_usage) = raw.get("gail_local_usage")
    {
        telemetry.queue_wait_ms = local_usage
            .get("queue_wait_ms")
            .and_then(Value::as_u64)
            .or_else(|| raw.get("gail_ollama_queue_wait_ms").and_then(Value::as_u64));
        telemetry.inference_ms = local_usage
            .get("inference_ms")
            .and_then(Value::as_u64)
            .or_else(|| raw.get("gail_ollama_inference_ms").and_then(Value::as_u64));
        telemetry.total_tokens_estimate = local_usage
            .get("total_tokens_estimate")
            .and_then(Value::as_u64)
            .map(|value| value as u32)
            .or_else(|| {
                raw.get("gail_ollama_total_tokens_estimate")
                    .and_then(Value::as_u64)
                    .map(|value| value as u32)
            });
        telemetry.completion_tokens_estimate = local_usage
            .get("completion_tokens_estimate")
            .and_then(Value::as_u64)
            .map(|value| value as u32)
            .or_else(|| {
                local_usage
                    .get("eval_count")
                    .and_then(Value::as_u64)
                    .map(|value| value as u32)
            });
    }
    // Native llama.cpp exposes decode-only timing in its OpenAI-compatible
    // `timings` object. Prefer it over end-to-end latency when present so the
    // routing metric describes sustained generation throughput rather than
    // queue wait, mirroring, and HTTP overhead. This is especially important
    // for short readiness probes, which otherwise make a healthy GPU appear
    // to produce only a few tokens per second.
    if let Some(timings) = response.raw.as_ref().and_then(|raw| raw.get("timings")) {
        if telemetry.inference_ms.is_none() {
            telemetry.inference_ms = timings
                .get("predicted_ms")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value > 0.0)
                .map(|value| value.round() as u64);
        }
        if telemetry.completion_tokens_estimate.is_none() {
            telemetry.completion_tokens_estimate = timings
                .get("predicted_n")
                .and_then(Value::as_u64)
                .map(|value| value as u32);
        }
    }
    if telemetry.total_tokens_estimate.is_none() {
        telemetry.total_tokens_estimate = response.usage.as_ref().and_then(|usage| {
            usage.total.or_else(|| {
                usage
                    .prompt
                    .zip(usage.completion)
                    .map(|(prompt, completion)| prompt.saturating_add(completion))
            })
        });
    }
    if telemetry.completion_tokens_estimate.is_none() {
        telemetry.completion_tokens_estimate =
            response.usage.as_ref().and_then(|usage| usage.completion);
    }
    telemetry
}

fn parse_model_size_billions(model: &str) -> Option<f64> {
    let lowered = model.trim().to_ascii_lowercase();
    for (index, ch) in lowered.char_indices() {
        if ch != 'b' {
            continue;
        }
        let mut start = index;
        for (scan_index, scan) in lowered[..index].char_indices().rev() {
            if scan.is_ascii_digit() || scan == '.' {
                start = scan_index;
            } else {
                break;
            }
        }
        if start < index {
            let candidate = &lowered[start..index];
            if candidate.chars().any(|ch| ch.is_ascii_digit())
                && let Ok(parsed) = candidate.parse::<f64>()
            {
                return Some(parsed);
            }
        }
    }
    None
}

/// Coarse routing tiers for the configured local pool. The boundaries are
/// intentionally broad so model aliases such as `qwen3.6:35b`, `qwen3.5:9b`
/// and `qwen3.5:4b` retain the expected 35B > 9B > 4B ordering without
/// hard-coding a particular vendor or model family.
fn model_size_tier(model: &str) -> u8 {
    match parse_model_size_billions(model) {
        Some(size) if size >= 20.0 => 3,
        Some(size) if size >= 7.0 => 2,
        Some(size) if size > 0.0 => 1,
        _ => 0,
    }
}

/// The 400 returned when a request names, or can only reach, providers
/// whose `workloads` allow-list excludes the request's workload class.
fn workload_excluded_error(profile: &ProviderProfile, workload_class: WorkloadClass) -> GailError {
    let allowed = profile
        .workloads
        .as_deref()
        .map(|items| items.join(", "))
        .unwrap_or_default();
    GailError::bad_request(format!(
        "provider `{}` serves only the [{allowed}] workloads and this request is classified `{}`; \
         use `gail-auto` or another provider",
        profile.name,
        workload_class.label()
    ))
}

fn candidate_meets_model_floor(candidate: &ProviderCandidate, min_model_size_b: f64) -> bool {
    if min_model_size_b <= 0.0 {
        return true;
    }
    parse_model_size_billions(candidate.configured_model.as_str())
        .map(|size| size + 0.000_1 >= min_model_size_b)
        .unwrap_or(true)
}

fn violates_strict_model_policy(
    strict_no_downgrade: bool,
    min_model_size_b: Option<f64>,
    configured_model: &str,
    resolved_model: &str,
) -> bool {
    if !strict_no_downgrade {
        return false;
    }
    let configured_size = parse_model_size_billions(configured_model);
    let resolved_size = parse_model_size_billions(resolved_model);
    if let (Some(configured), Some(resolved)) = (configured_size, resolved_size)
        && resolved + 0.000_1 < configured
    {
        return true;
    }
    if let (Some(minimum), Some(resolved)) =
        (min_model_size_b.filter(|value| *value > 0.0), resolved_size)
        && resolved + 0.000_1 < minimum
    {
        return true;
    }
    false
}

fn flatten_prompt_text(messages: &[crate::models::ChatMessage], system: Option<&str>) -> String {
    let mut parts = Vec::new();
    if let Some(system) = system {
        let system = system.trim();
        if !system.is_empty() {
            parts.push(system.to_string());
        }
    }
    for message in messages {
        let text = message.flattened_text();
        if !text.trim().is_empty() {
            parts.push(text);
        }
    }
    parts.join("\n")
}

fn estimate_prompt_tokens(text: &str) -> u32 {
    ((text.chars().count() as u32).saturating_add(3) / 4).max(1)
}

fn estimate_request_prompt_tokens(
    messages: &[crate::models::ChatMessage],
    system: Option<&str>,
) -> u32 {
    estimate_prompt_tokens(flatten_prompt_text(messages, system).as_str())
}

fn derive_request_profile(
    explicit: Option<&str>,
    workflow: &str,
    role: &str,
    request_category: Option<&str>,
    task_tags: &HashSet<String>,
) -> String {
    if let Some(value) = explicit.map(str::trim).filter(|value| !value.is_empty()) {
        return normalize_key(value, "general");
    }
    if let Some(value) = request_category
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return normalize_key(value, "general");
    }
    for candidate in [
        "project_solver",
        "coding",
        "code",
        "research",
        "trading",
        "market",
        "json",
        "planning",
        "review",
    ] {
        if task_tags.contains(candidate) {
            return candidate.to_string();
        }
    }
    if !workflow.eq_ignore_ascii_case("general") {
        normalize_key(workflow, "general")
    } else if !role.eq_ignore_ascii_case("general") {
        normalize_key(role, "general")
    } else {
        "general".to_string()
    }
}

fn candidate_scope_from_base_url(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let parsed = reqwest::Url::parse(with_scheme.as_str()).ok()?;
    let host = parsed.host_str()?;
    let mut scope = host.to_ascii_lowercase();
    if let Some(port) = parsed.port_or_known_default() {
        scope.push('_');
        scope.push_str(port.to_string().as_str());
    }
    let path = parsed.path().trim_matches('/');
    if !path.is_empty() {
        scope.push('_');
        scope.push_str(path);
    }
    Some(sanitize_candidate_scope(scope.as_str(), "endpoint"))
}

fn sanitize_candidate_scope(value: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    let collapsed = out
        .split('_')
        .filter(|item| !item.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    if collapsed.is_empty() {
        fallback.to_string()
    } else {
        collapsed
    }
}

fn summarize_endpoint_telemetry(
    candidates: &[CandidateMetricsSummary],
) -> Vec<EndpointTelemetryRow> {
    let mut rows = candidates
        .iter()
        .filter_map(|candidate| {
            let endpoint_scope = candidate_endpoint_scope(candidate.candidate_id.as_str())?;
            let (endpoint_host, endpoint_port) = endpoint_host_port_from_scope(endpoint_scope);
            let endpoint_suffix = endpoint_host.as_deref().and_then(endpoint_host_suffix);
            Some(EndpointTelemetryRow {
                candidate_id: candidate.candidate_id.clone(),
                provider: candidate.provider.clone(),
                configured_model: candidate.configured_model.clone(),
                resolved_model: candidate
                    .resolved_model
                    .clone()
                    .or_else(|| candidate.model.clone()),
                endpoint_scope: endpoint_scope.to_string(),
                endpoint_host,
                endpoint_port,
                endpoint_suffix,
                successes: candidate.successes,
                failures: candidate.failures,
                total: candidate.total,
                success_rate: candidate.success_rate,
                ewma_latency_ms: candidate.ewma_latency_ms,
                ewma_queue_wait_ms: candidate.ewma_queue_wait_ms,
                ewma_inference_ms: candidate.ewma_inference_ms,
                last_status: candidate.last_status.clone(),
                last_error: candidate.last_error.clone(),
                updated_at: candidate.updated_at,
            })
        })
        .collect::<Vec<_>>();

    rows.sort_by(|left, right| {
        left.provider
            .cmp(&right.provider)
            .then_with(|| left.configured_model.cmp(&right.configured_model))
            .then_with(|| left.endpoint_scope.cmp(&right.endpoint_scope))
    });
    rows
}

fn candidate_endpoint_scope(candidate_id: &str) -> Option<&str> {
    candidate_id
        .rsplit_once('@')
        .map(|(_, scope)| scope.trim())
        .filter(|scope| !scope.is_empty())
}

fn endpoint_host_port_from_scope(scope: &str) -> (Option<String>, Option<u16>) {
    let segments = scope.split('_').collect::<Vec<_>>();
    if segments.len() >= 4
        && segments[..4]
            .iter()
            .all(|segment| segment.chars().all(|char| char.is_ascii_digit()))
    {
        let host = format!(
            "{}.{}.{}.{}",
            segments[0], segments[1], segments[2], segments[3]
        );
        let port = segments
            .get(4)
            .filter(|segment| segment.chars().all(|char| char.is_ascii_digit()))
            .and_then(|segment| segment.parse::<u16>().ok());
        return (Some(host), port);
    }
    (None, None)
}

fn endpoint_host_suffix(host: &str) -> Option<String> {
    host.rsplit('.')
        .next()
        .filter(|octet| !octet.is_empty())
        .map(|octet| format!(".{octet}"))
}

fn normalize_key(value: &str, fallback: &str) -> String {
    let cleaned = value.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned
    }
}

fn sorted_strings<T>(values: T) -> Vec<String>
where
    T: IntoIterator<Item = String>,
{
    let mut items = values.into_iter().collect::<Vec<_>>();
    items.sort();
    items
}

fn should_include_configured_candidates(
    include_configured: bool,
    request: &CompletionRequest,
    has_request_candidates: bool,
) -> bool {
    if include_configured {
        return true;
    }
    if !has_request_candidates {
        return true;
    }
    request.preferred_provider.is_some()
}

fn allow_unconfigured_ollama_request_models() -> bool {
    env_bool_any(
        &[
            "GAIL_ALLOW_UNCONFIGURED_OLLAMA_REQUEST_MODELS",
            "GAIL_ALLOW_UNCONFIGURED_OLLAMA_REQUEST_MODEL",
            "REFINER_AI_ALLOW_UNCONFIGURED_OLLAMA_REQUEST_MODELS",
        ],
        false,
    )
}

fn request_candidate_model_allowed(
    config: &GailConfig,
    provider: &str,
    model: Option<&str>,
) -> bool {
    request_candidate_model_allowed_with_policy(
        config,
        provider,
        model,
        allow_unconfigured_ollama_request_models(),
    )
}

fn configured_model_matches_request(
    config: &GailConfig,
    provider: &str,
    model: Option<&str>,
) -> bool {
    let Some(requested_model) = model
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("default"))
    else {
        return false;
    };
    let normalized_provider = normalize_provider_type(provider);
    config.providers.iter().any(|profile| {
        normalize_provider_type(profile.provider_type.as_str()) == normalized_provider
            && profile
                .model
                .as_deref()
                .is_some_and(|configured| configured.trim().eq_ignore_ascii_case(requested_model))
    })
}

fn request_candidate_model_allowed_with_policy(
    config: &GailConfig,
    provider: &str,
    model: Option<&str>,
    allow_unconfigured_ollama_models: bool,
) -> bool {
    if allow_unconfigured_ollama_models {
        return true;
    }
    if normalize_provider_type(provider) != "ollama" {
        return true;
    }

    let Some(requested_model) = model
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("default"))
    else {
        return true;
    };
    let requested_model = requested_model
        .strip_prefix("ollama/")
        .unwrap_or(requested_model)
        .to_ascii_lowercase();

    let configured_ollama_models = config
        .providers
        .iter()
        .filter(|profile| normalize_provider_type(profile.provider_type.as_str()) == "ollama")
        .filter_map(|profile| profile.model.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase())
        .collect::<HashSet<_>>();

    if configured_ollama_models.is_empty() {
        return true;
    }

    configured_ollama_models.contains(&requested_model)
}

fn is_trained_llamacpp_profile(profile: &ProviderProfile) -> bool {
    profile
        .source
        .as_deref()
        .is_some_and(|source| source.eq_ignore_ascii_case("ansible_llamacpp_trained"))
}

fn active_snapshot_id_for_routing(config: &GailConfig) -> Option<String> {
    let path = std::path::PathBuf::from(&config.trainer.output_root).join("active_snapshot.json");
    let raw = std::fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    value
        .get("snapshot_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn should_return_degraded_fallback(
    request: &CompletionRequest,
    include_configured: bool,
    workflow: &str,
    role: &str,
    expected_json: bool,
    task_tags: &HashSet<String>,
    prompt_text: &str,
) -> bool {
    if env_bool_any(
        &[
            "GAIL_DISABLE_DEGRADED_FALLBACK",
            "REFINER_AI_DISABLE_DEGRADED_FALLBACK",
        ],
        false,
    ) {
        return false;
    }
    if env_bool_any(
        &[
            "GAIL_ALWAYS_DEGRADED_FALLBACK",
            "REFINER_AI_ALWAYS_DEGRADED_FALLBACK",
        ],
        false,
    ) {
        return true;
    }
    if request.preferred_provider.is_some() && !include_configured {
        return false;
    }
    if expected_json {
        return true;
    }
    if is_interactive_workflow(workflow, role) {
        return false;
    }
    if request.preferred_provider.is_none() {
        return true;
    }
    text_or_tags_indicate_automation(workflow, role, task_tags, prompt_text)
}

fn text_or_tags_indicate_automation(
    workflow: &str,
    role: &str,
    task_tags: &HashSet<String>,
    prompt_text: &str,
) -> bool {
    let haystack = format!(
        "{} {} {} {}",
        workflow,
        role,
        task_tags.iter().cloned().collect::<Vec<_>>().join(" "),
        prompt_text
    )
    .to_ascii_lowercase();
    [
        "agent",
        "aiindex",
        "automation",
        "code",
        "crypto",
        "evaluator",
        "json",
        "manager",
        "octobot",
        "planner",
        "planning",
        "portfolio",
        "rebalance",
        "refiner",
        "research",
        "researcher",
        "review",
        "reviewer",
        "signal",
        "structured_data",
        "strategy",
        "technicalanalysis",
        "tool",
        "trade",
        "trading",
    ]
    .iter()
    .any(|term| haystack.contains(term))
}

fn degraded_candidate_summary(role: &str) -> CandidateSummary {
    CandidateSummary {
        candidate_id: "gail/degraded_safety".to_string(),
        provider: "gail".to_string(),
        model: "degraded_safety".to_string(),
        configured_model: "degraded_safety".to_string(),
        resolved_model: "degraded_safety".to_string(),
        source: "internal_degraded_policy".to_string(),
        host_id: Some("internal".to_string()),
        specialties: vec!["fallback".to_string(), "safety".to_string()],
        roles: vec![role.to_string()],
    }
}

fn invocation_summaries_from_results(
    results: &[InvocationResult],
) -> Vec<CandidateInvocationSummary> {
    results
        .iter()
        .map(|result| CandidateInvocationSummary {
            summary: result
                .candidate
                .summary(result.response.as_ref().map(|value| value.model.as_str())),
            latency_ms: result.latency_ms,
            quality: result.quality,
            score: result.score,
            status: if result.response.is_some() {
                "ok".to_string()
            } else {
                "error".to_string()
            },
            error: result.error.clone(),
        })
        .collect()
}

fn ranked_candidate_summaries(candidates: &[RankedCandidate]) -> Vec<CandidateInvocationSummary> {
    candidates
        .iter()
        .map(|candidate| CandidateInvocationSummary {
            summary: candidate.candidate.summary(None),
            latency_ms: None,
            quality: -1.0,
            score: candidate.score,
            status: "skipped_backoff".to_string(),
            error: candidate
                .health_mode
                .as_ref()
                .map(|mode| format!("provider health backoff: {mode}")),
        })
        .collect()
}

fn degraded_fallback_text(
    expected_json: bool,
    workflow: &str,
    role: &str,
    prompt_text: &str,
    failures: &[String],
) -> String {
    let reason = failures
        .last()
        .map(|value| value.as_str())
        .unwrap_or("all provider candidates failed");
    if expected_json {
        // Prefer schema-specific fallbacks first to avoid returning manager-tool
        // envelopes for structured payloads like SignalSynthesisOutput.
        let payload = if prompt_requests_execution_plan(prompt_text) {
            degraded_execution_plan_payload(prompt_text)
        } else if prompt_requests_signal_synthesis_output(prompt_text) {
            json!({
                "synthesized_signals": [
                    {
                        "asset": "MARKET",
                        "direction": "neutral",
                        "strength": 0.0,
                        "consensus_level": "weak",
                        "trading_instruction": "Hold / no trade while provider health recovers."
                    }
                ],
                "market_outlook": "neutral",
                "summary": format!(
                    "Degraded fallback: providers unavailable or in adaptive backoff ({reason})."
                )
            })
        } else if prompt_requests_manager_tool_call(prompt_text) {
            json!({
                "tool_name": "finish",
                "arguments": {
                    "status": "degraded",
                    "decision": "hold",
                    "action": "hold",
                    "should_trade": false,
                    "reason": reason,
                }
            })
        } else {
            json!({
                "status": "degraded",
                "decision": "hold",
                "action": "hold",
                "signal": "neutral",
                "confidence": 0.0,
                "should_trade": false,
                "orders": [],
                "trades": [],
                "risk": "provider_unavailable",
                "reason": reason,
            })
        };
        return payload.to_string();
    }
    if text_or_tags_indicate_automation(workflow, role, &HashSet::new(), prompt_text) {
        return format!(
            "HOLD / NO_TRADE: Gail detected that every configured AI provider is unavailable or in adaptive backoff. Reason: {reason}. Do not open new positions until provider health recovers."
        );
    }
    format!(
        "Gail degraded fallback: every configured AI provider is unavailable or in adaptive backoff. Reason: {reason}."
    )
}

#[derive(Clone, Debug)]
struct PromptAgentDescriptor {
    name: String,
    channel: Option<String>,
}

fn degraded_execution_plan_payload(prompt_text: &str) -> Value {
    let steps = build_degraded_execution_plan_steps(prompt_text);
    if execution_plan_prompt_needs_loop_fields(prompt_text) {
        json!({
            "steps": steps,
            "loop": false,
            "loop_condition": null,
            "max_iterations": null,
        })
    } else {
        json!({
            "steps": steps,
        })
    }
}

fn execution_plan_prompt_needs_loop_fields(prompt_text: &str) -> bool {
    let lowered = prompt_text.to_ascii_lowercase();
    lowered.contains("loop_condition")
        || lowered.contains("max_iterations")
        || lowered.contains("\"loop\"")
}

fn build_degraded_execution_plan_steps(prompt_text: &str) -> Vec<Value> {
    let agents = parse_prompt_agents(prompt_text);
    if agents.is_empty() {
        return Vec::new();
    }

    let channel_to_agent = agents
        .iter()
        .filter_map(|agent| {
            agent
                .channel
                .as_ref()
                .map(|channel| (channel.trim().to_ascii_lowercase(), agent.name.clone()))
        })
        .collect::<HashMap<_, _>>();

    let mut dependencies: HashMap<String, Vec<String>> = HashMap::new();
    for (source_channel, target_channel) in parse_prompt_relations(prompt_text) {
        let Some(source_agent) =
            channel_to_agent.get(source_channel.trim().to_ascii_lowercase().as_str())
        else {
            continue;
        };
        let Some(target_agent) =
            channel_to_agent.get(target_channel.trim().to_ascii_lowercase().as_str())
        else {
            continue;
        };
        let wait_for = dependencies.entry(target_agent.clone()).or_default();
        if !wait_for.iter().any(|existing| existing == source_agent) {
            wait_for.push(source_agent.clone());
        }
    }

    let mut fallback_steps = Vec::with_capacity(agents.len());
    let mut previous_agent: Option<String> = None;
    for agent in agents {
        let agent_name = agent.name;
        let mut wait_for = dependencies.remove(agent_name.as_str()).unwrap_or_default();
        if wait_for.is_empty()
            && let Some(previous) = previous_agent.as_ref()
        {
            wait_for.push(previous.clone());
        }
        let current_agent = agent_name.clone();
        fallback_steps.push(json!({
            "agent_name": agent_name,
            "instructions": [],
            "wait_for": wait_for,
            "skip": false,
            "step_type": "agent",
            "debate_config": null,
        }));
        previous_agent = Some(current_agent);
    }

    fallback_steps
}

fn parse_prompt_agents(prompt_text: &str) -> Vec<PromptAgentDescriptor> {
    let Some(section) = extract_labeled_section(
        prompt_text,
        "Agents:",
        &["Relations:", "Initial Data:", "Instructions:"],
    ) else {
        return Vec::new();
    };

    let mut agents = Vec::new();
    let mut seen = HashSet::new();

    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(section) {
        for item in items {
            let Some(name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            let normalized = name.trim();
            if normalized.is_empty() {
                continue;
            }
            let dedupe_key = normalized.to_ascii_lowercase();
            if !seen.insert(dedupe_key) {
                continue;
            }
            let channel = item
                .get("channel")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned);
            agents.push(PromptAgentDescriptor {
                name: normalized.to_string(),
                channel,
            });
        }
        if !agents.is_empty() {
            return agents;
        }
    }

    let names = extract_named_values_from_section(section, "name");
    let channels = extract_named_values_from_section(section, "channel");
    for (index, name) in names.into_iter().enumerate() {
        let normalized = name.trim();
        if normalized.is_empty() {
            continue;
        }
        let dedupe_key = normalized.to_ascii_lowercase();
        if !seen.insert(dedupe_key) {
            continue;
        }
        let channel = channels
            .get(index)
            .map(String::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);
        agents.push(PromptAgentDescriptor {
            name: normalized.to_string(),
            channel,
        });
    }

    agents
}

fn parse_prompt_relations(prompt_text: &str) -> Vec<(String, String)> {
    let Some(section) = extract_labeled_section(
        prompt_text,
        "Relations:",
        &["Initial Data:", "Instructions:"],
    ) else {
        return Vec::new();
    };

    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(section) {
        let parsed = items
            .iter()
            .filter_map(|item| {
                let source = item.get("source")?.as_str()?.trim();
                let target = item.get("target")?.as_str()?.trim();
                if source.is_empty() || target.is_empty() {
                    return None;
                }
                Some((source.to_string(), target.to_string()))
            })
            .collect::<Vec<_>>();
        if !parsed.is_empty() {
            return parsed;
        }
    }

    let sources = extract_named_values_from_section(section, "source");
    let targets = extract_named_values_from_section(section, "target");
    sources.into_iter().zip(targets).collect()
}

fn extract_labeled_section<'a>(
    text: &'a str,
    label: &str,
    end_markers: &[&str],
) -> Option<&'a str> {
    let start = text.find(label)?;
    let after_label = &text[start + label.len()..];
    let mut end = after_label.len();
    for marker in end_markers {
        if let Some(position) = after_label.find(marker) {
            end = end.min(position);
        }
    }
    Some(after_label[..end].trim())
}

fn extract_named_values_from_section(section: &str, field_name: &str) -> Vec<String> {
    let needle = format!("\"{field_name}\"");
    section
        .split(needle.as_str())
        .skip(1)
        .filter_map(|tail| {
            let (_, after_colon) = tail.split_once(':')?;
            let (_, after_start_quote) = after_colon.split_once('"')?;
            let (value, _) = after_start_quote.split_once('"')?;
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        })
        .collect()
}

fn prompt_requests_execution_plan(prompt_text: &str) -> bool {
    let lowered = prompt_text.to_ascii_lowercase();
    lowered.contains("executionplan")
        && lowered.contains("steps")
        && lowered.contains("additionalproperties")
}

fn prompt_requests_manager_tool_call(prompt_text: &str) -> bool {
    let lowered = prompt_text.to_ascii_lowercase();
    let has_shape = lowered.contains("tool_name") && lowered.contains("arguments");
    let manager_markers = [
        "managertoolcall",
        "run_agent",
        "run_debate",
        "finish",
        "agent_name",
        "debator_agent_names",
        "judge_agent_name",
        "team execution manager",
    ];
    lowered.contains("managertoolcall")
        || (has_shape
            && manager_markers
                .iter()
                .any(|marker| lowered.contains(marker)))
}

fn prompt_requests_signal_synthesis_output(prompt_text: &str) -> bool {
    let lowered = prompt_text.to_ascii_lowercase();
    lowered.contains("signalsynthesisoutput")
        || (lowered.contains("synthesized_signals")
            && lowered.contains("market_outlook")
            && lowered.contains("summary"))
}

/// The workload class `complete` assigns to `request`.
fn completion_workload_class(request: &CompletionRequest, prompt_text: &str) -> WorkloadClass {
    let workflow = normalize_key(request.workflow.as_deref().unwrap_or("general"), "general");
    let role = normalize_key(request.role.as_deref().unwrap_or("general"), "general");
    classify_workload_with_context(
        workflow.as_str(),
        role.as_str(),
        request.request_category.as_deref(),
        request.request_profile.as_deref(),
        request.source.as_deref(),
        Some(prompt_text),
    )
}

#[cfg(test)]
fn classify_workload(workflow: &str, role: &str) -> WorkloadClass {
    classify_workload_with_context(workflow, role, None, None, None, None)
}

/// Classify a request before acquiring a global permit.  OctoBot's
/// OpenAI-compatible path can use a generic `direct`/`assistant` route while
/// still carrying a trading category or trading-shaped prompt.  Looking only
/// at workflow and role incorrectly puts those calls in the interactive pool,
/// allowing long planner/research work to starve trading advisories.
fn classify_workload_with_context(
    workflow: &str,
    role: &str,
    request_category: Option<&str>,
    request_profile: Option<&str>,
    source: Option<&str>,
    prompt_text: Option<&str>,
) -> WorkloadClass {
    let workflow_lower = workflow.to_ascii_lowercase();
    let role_lower = role.to_ascii_lowercase();
    let category_lower = request_category.unwrap_or_default().to_ascii_lowercase();
    let profile_lower = request_profile.unwrap_or_default().to_ascii_lowercase();
    let source_lower = source.unwrap_or_default().to_ascii_lowercase();
    let prompt_lower = prompt_text.unwrap_or_default().to_ascii_lowercase();
    let trading_markers = [
        "trading",
        "advisory",
        "buy/hold/sell",
        "buy_hold_sell",
        "target_symbol",
        "market data",
        "octobot",
    ];
    if trading_markers.iter().any(|marker| {
        workflow_lower.contains(marker)
            || role_lower.contains(marker)
            || category_lower.contains(marker)
            || profile_lower.contains(marker)
            || source_lower.contains(marker)
            || prompt_lower.contains(marker)
    }) {
        return WorkloadClass::Trading;
    }
    // Policy approval is a short, bounded control-plane request. Keep it in
    // the interactive lane even when the workflow name contains "conductor"
    // or the response is JSON-shaped; routing it to the solver lane makes the
    // approval gate wait behind long Refiner/project-solver work and causes
    // callers with short request budgets to time out.
    if category_lower.contains("approval")
        || (workflow_lower.contains("approval") && role_lower == "reviewer")
    {
        return WorkloadClass::Interactive;
    }
    // Long-running solver/research traffic must not consume the interactive
    // pool merely because its caller uses a generic direct/assistant route.
    // The prompt is intentionally a secondary signal: explicit trading
    // markers above always win, while these markers route planning work to the
    // solver pool and leave interactive capacity available for short calls.
    let solver_markers = [
        "project_solver",
        "solver",
        "research",
        "planner",
        "researcher",
        "execution plan",
        "technical analysis",
        "code solution",
        "coding task",
        "refiner",
        "conductor",
    ];
    if solver_markers.iter().any(|marker| {
        workflow_lower.contains(marker)
            || role_lower.contains(marker)
            || profile_lower.contains(marker)
            || source_lower.contains(marker)
            || prompt_lower.contains(marker)
    }) {
        return WorkloadClass::Solver;
    }
    if is_interactive_workflow(workflow, role) {
        return WorkloadClass::Interactive;
    }
    let workflow = workflow.to_ascii_lowercase();
    let role = role.to_ascii_lowercase();
    if workflow.contains("solver")
        || workflow.contains("refiner")
        || workflow.contains("conductor")
        || workflow.contains("automation")
        || workflow.contains("batch")
        || matches!(role.as_str(), "planner" | "reviewer" | "researcher")
    {
        WorkloadClass::Solver
    } else {
        WorkloadClass::Interactive
    }
}

fn is_interactive_workflow(workflow: &str, role: &str) -> bool {
    let workflow = workflow.to_ascii_lowercase();
    let role = role.to_ascii_lowercase();
    role == "assistant"
        || workflow.starts_with("assistant_")
        || workflow.starts_with("direct")
        || workflow.starts_with("ui_")
        || workflow.starts_with("playground")
        || workflow.contains("chat")
}

fn parse_bool(value: &str, default: bool) -> bool {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

fn env_bool_any(names: &[&str], default: bool) -> bool {
    for name in names {
        if let Ok(value) = env::var(name) {
            return parse_bool(&value, default);
        }
    }
    default
}

fn env_string_any(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(value) = env::var(name) {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "none" | "null" | "nil" | "undefined"
            ) {
                continue;
            }
            return Some(trimmed.trim_end_matches('/').to_string());
        }
    }
    None
}

fn env_int_any(names: &[&str], default: u64) -> u64 {
    for name in names {
        if let Ok(value) = env::var(name)
            && let Ok(parsed) = value.trim().parse::<u64>()
        {
            return parsed;
        }
    }
    default
}

fn env_float_any(names: &[&str], default: f64) -> f64 {
    for name in names {
        if let Ok(value) = env::var(name)
            && let Ok(parsed) = value.trim().parse::<f64>()
        {
            return parsed;
        }
    }
    default
}

fn preview_labels(mut labels: Vec<String>, limit: usize) -> String {
    labels.retain(|item| !item.trim().is_empty());
    if labels.is_empty() {
        return "none".to_string();
    }
    let preview = labels.into_iter().take(limit.max(1)).collect::<Vec<_>>();
    preview.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::ProviderProfile,
        models::{ChatMessage, MessageContent},
    };

    #[test]
    fn quality_score_prefers_valid_json() {
        assert!(quality_score("{\"ok\":true}", true) > quality_score("not json", true));
    }

    #[test]
    fn quality_score_rejects_obvious_non_answers_and_empty_structures() {
        assert!(quality_score("I cannot help with that.", false) < 0.5);
        assert!(quality_score("{}", true) < 0.5);
        assert!(quality_score("null", true) < 0.5);
        assert!(quality_score("A useful answer with enough detail.", false) >= 0.5);
    }

    #[test]
    fn workflow_tags_include_keyword_and_profile_tags() {
        let tags = workflow_tags(
            "assistant_requirements",
            "assistant",
            "Need JSON schema for a reading quiz",
        );
        assert!(tags.contains("json"));
        assert!(tags.contains("requirements"));
    }

    #[test]
    fn expected_json_detects_schema_prompt() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: MessageContent::Text("Return only valid JSON with keys: summary".to_string()),
            ..Default::default()
        }];
        assert!(expected_json(&messages, None));
    }

    #[tokio::test]
    async fn readiness_performs_initial_probe_and_caches_all_unavailable_result() {
        let service = GailService::new(GailConfig::default())
            .await
            .expect("service should initialise");

        let first = service.readiness().await;
        assert!(!first.ready);
        assert_eq!(first.reason, "no_configured_providers");
        {
            let state = service.inner.readiness_cache.state.lock().await;
            assert!(state.value.is_some());
            assert!(!state.refresh_in_progress);
        }

        // A second call is served from the snapshot and does not invalidate
        // the result merely because the endpoint is polled again.
        assert_eq!(service.readiness().await.reason, first.reason);
    }

    #[cfg(feature = "elm")]
    #[tokio::test]
    async fn prometheus_exposes_effective_elm_gate_composition() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut config = GailConfig::default();
        config.elm.mode = crate::elm_config::ElmMode::Auto;
        config.elm.registry_path = directory.path().join("elm");
        config.storage.metrics_path = directory.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path =
            directory.path().join("adaptive.json").display().to_string();
        config.storage.api_issues_path = directory
            .path()
            .join("api-issues.json")
            .display()
            .to_string();
        config.storage.llm_ledger_path = directory
            .path()
            .join("llm-ledger.jsonl")
            .display()
            .to_string();
        config.storage.trainer_output_path =
            directory.path().join("training").display().to_string();
        let service = GailService::new(config)
            .await
            .expect("service should initialise");

        let rendered = service.provider_prometheus_metrics().await;
        assert!(rendered.contains(
            "gail_elm_task_gate_active{task=\"quant_net_edge\",gate=\"mode_auto\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 1"
        ));
        assert!(rendered.contains(
            "gail_elm_task_gate_active{task=\"quant_net_edge\",gate=\"task_allowed\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 0"
        ));
        assert!(rendered.contains(
            "gail_elm_gate_process_active{task=\"quant_net_edge\",process=\"composite_paper_qualification\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 1"
        ));
        assert!(rendered.contains(
            "gail_elm_gate_process_active{task=\"quant_net_edge\",process=\"economics_risk_and_execution_recheck\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 1"
        ));
        assert!(rendered.contains(
            "gail_elm_gate_process_active{task=\"routing_candidate_utility\",process=\"provider_eligibility_and_admission_recheck\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 1"
        ));
        assert!(rendered.contains(
            "gail_elm_gate_process_active{task=\"mirror_priority\",process=\"required_mirror_delivery_and_acknowledgement\",mode=\"auto\",model_stage=\"none\",stage_ceiling=\"shadow\"} 1"
        ));
        assert!(rendered.contains("gail_elm_task_influence_cap{task=\"quant_net_edge\"} 0"));
    }

    #[tokio::test]
    async fn readiness_coalesces_concurrent_cold_start_callers() {
        let service = GailService::new(GailConfig::default())
            .await
            .expect("service should initialise");
        let cache = &service.inner.readiness_cache;
        {
            let mut state = cache.state.lock().await;
            state.refresh_in_progress = true;
        }

        let notify_service = service.clone();
        tokio::spawn(async move {
            sleep(Duration::from_millis(10)).await;
            let notify_cache = &notify_service.inner.readiness_cache;
            let mut state = notify_cache.state.lock().await;
            state.value = Some(CachedReadiness {
                response: ReadinessResponse {
                    ready: false,
                    service: "gail".to_string(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    build: crate::build_info::current(),
                    providers_checked: 1,
                    providers_ready: 0,
                    reason: "no_application_ready_providers".to_string(),
                },
                refreshed_at: Instant::now(),
            });
            state.refresh_in_progress = false;
            drop(state);
            notify_cache.refresh_finished.notify_waiters();
        });

        let response = service.readiness().await;
        assert_eq!(response.reason, "no_application_ready_providers");
    }

    #[tokio::test]
    async fn readiness_expiry_returns_snapshot_while_refreshing() {
        let service = GailService::new(GailConfig::default())
            .await
            .expect("service should initialise");
        let initial = service.readiness().await;
        {
            let mut state = service.inner.readiness_cache.state.lock().await;
            state
                .value
                .as_mut()
                .expect("initial readiness should be cached")
                .refreshed_at = Instant::now() - Duration::from_secs(121);
        }

        // The expired value remains available while one refresh runs. This
        // is what keeps kubelet from treating a slow probe as process failure.
        let response = service.readiness().await;
        assert_eq!(response.reason, initial.reason);
        for _ in 0..20 {
            if !service
                .inner
                .readiness_cache
                .state
                .lock()
                .await
                .refresh_in_progress
            {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("readiness refresh did not finish");
    }

    #[test]
    fn explicit_json_request_category_keeps_json_contract() {
        assert!(request_category_expects_json(Some("json")));
        assert!(request_category_expects_json(Some("structured_data")));
        assert!(!request_category_expects_json(Some(
            "assistant_requirements"
        )));
    }

    #[test]
    fn conversational_assistant_output_is_not_json_gated_by_routing_profile() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: MessageContent::Text(
                "Please explain the requirements in plain language and suggest next steps."
                    .to_string(),
            ),
            ..Default::default()
        }];
        let tags = workflow_tags("assistant_requirements", "assistant", "requirements");

        assert!(tags.contains("json"));
        assert!(!expected_json(&messages, None));
        assert!(
            quality_score(
                "The requirements are clear. Start by validating the input, then run the review.",
                false,
            ) >= 0.5
        );
    }

    #[test]
    fn degraded_fallback_matches_execution_plan_schema() {
        let prompt = r#"{"name":"ExecutionPlan","schema":{"type":"object","properties":{"steps":{"type":"array"}},"required":["steps"],"additionalProperties":false}}"#;
        let text = degraded_fallback_text(
            true,
            "trading",
            "planner",
            prompt,
            &["provider unavailable".to_string()],
        );
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value, serde_json::json!({ "steps": [] }));
    }

    #[test]
    fn degraded_fallback_execution_plan_uses_prompt_agents_when_available() {
        let prompt = r#"Analyze the following team structure and create an execution plan:
Team: SimpleAIEvaluatorAgentsTeam
Agents: [
  {"name":"SentimentAnalysisAIAgentProducer","channel":"SentimentAnalysisAIAgentChannel"},
  {"name":"SummarizationAIAgentProducer","channel":"SummarizationAIAgentChannel"}
]
Relations: [
  {"source":"SentimentAnalysisAIAgentChannel","target":"SummarizationAIAgentChannel"}
]
Initial Data: {}
Instructions: None
Return only a JSON data instance that satisfies this schema:
{"name":"ExecutionPlan","schema":{"type":"object","properties":{"steps":{"type":"array"},"loop":{"type":"boolean"},"loop_condition":{"anyOf":[{"type":"string"},{"type":"null"}]},"max_iterations":{"anyOf":[{"type":"integer"},{"type":"null"}]}},"required":["steps","loop","loop_condition","max_iterations"],"additionalProperties":false}}"#;
        let text = degraded_fallback_text(
            true,
            "general",
            "general",
            prompt,
            &["provider unavailable".to_string()],
        );
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        let steps = value["steps"].as_array().expect("steps array");
        assert_eq!(steps.len(), 2);
        assert_eq!(
            steps[0]["agent_name"],
            serde_json::Value::String("SentimentAnalysisAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["agent_name"],
            serde_json::Value::String("SummarizationAIAgentProducer".to_string())
        );
        assert_eq!(
            steps[1]["wait_for"],
            serde_json::json!(["SentimentAnalysisAIAgentProducer"])
        );
        assert_eq!(value["loop"], serde_json::Value::Bool(false));
        assert_eq!(value["loop_condition"], serde_json::Value::Null);
        assert_eq!(value["max_iterations"], serde_json::Value::Null);
    }

    #[test]
    fn degraded_fallback_matches_signal_synthesis_schema() {
        let prompt = "Return only valid JSON for SignalSynthesisOutput with synthesized_signals, market_outlook, and summary.";
        let text = degraded_fallback_text(
            true,
            "trading",
            "assistant",
            prompt,
            &["provider unavailable".to_string()],
        );
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        let object = value.as_object().expect("object");
        assert!(object.contains_key("synthesized_signals"));
        assert_eq!(value["market_outlook"], "neutral");
        assert!(
            value["summary"]
                .as_str()
                .is_some_and(|text| !text.is_empty())
        );
        assert_eq!(
            value["synthesized_signals"]
                .as_array()
                .expect("synthesized_signals array")
                .len(),
            1
        );
        assert!(
            !object.contains_key("action"),
            "signal synthesis fallback should avoid unrelated hold/action keys"
        );
    }

    #[test]
    fn degraded_fallback_prefers_signal_synthesis_over_manager_tool_call() {
        let prompt = "Return only valid JSON for SignalSynthesisOutput with synthesized_signals, market_outlook, and summary. Do not return ManagerToolCall fields like tool_name and arguments.";
        let text = degraded_fallback_text(
            true,
            "trading",
            "assistant",
            prompt,
            &["provider unavailable".to_string()],
        );
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        let object = value.as_object().expect("object");
        assert!(object.contains_key("synthesized_signals"));
        assert!(!object.contains_key("tool_name"));
    }

    #[test]
    fn request_timeout_with_cap_respects_lower_bound() {
        assert_eq!(request_timeout_with_cap(Some(180), Some(45)), Some(45));
        assert_eq!(request_timeout_with_cap(Some(30), Some(45)), Some(30));
        assert_eq!(request_timeout_with_cap(None, Some(45)), Some(45));
    }

    #[test]
    fn provider_profile_is_usable_rejects_none_markers() {
        let nvidia = ProviderProfile {
            provider_type: "nvidia".to_string(),
            api_key: Some("nvapi-test".to_string()),
            ..ProviderProfile::default()
        };
        assert!(!has_usable_value(Some("None")));
        assert!(!has_usable_value(Some("null")));
        assert!(!has_usable_value(Some("${GEMINI_API_KEY}")));
        assert!(!has_usable_value(Some("{{ vault_gemini_api_key }}")));
        assert!(!has_usable_value(Some("changeme")));
        assert!(provider_profile_is_usable(&nvidia));
    }

    #[test]
    fn select_ranked_candidates_prefers_healthy_diverse_providers() {
        fn ranked(
            provider_type: &str,
            model: &str,
            score: f64,
            health_ok: bool,
        ) -> RankedCandidate {
            RankedCandidate {
                score,
                health_ok,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: format!("{provider_type}-{model}"),
                    provider_type: provider_type.to_string(),
                    model: Some(model.to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some("http://example.internal".to_string()),
                    ..ProviderProfile::default()
                }),
            }
        }

        let selected = select_ranked_candidates(
            vec![
                ranked("nvidia", "moonshotai/kimi-k2-instruct-0905", 5.0, true),
                ranked("nvidia", "minimaxai/minimax-m2.7", 4.9, true),
                ranked("ollama", "llama3.2", 4.0, true),
                ranked("openai", "gpt-5.3-codex", 6.0, false),
            ],
            3,
            true,
        );

        let labels = selected
            .iter()
            .map(|candidate| candidate.candidate_id())
            .collect::<Vec<_>>();
        assert_eq!(labels.len(), 3);
        assert_eq!(labels[0], "nvidia/moonshotai/kimi-k2-instruct-0905");
        assert!(labels[1].starts_with("ollama/llama3.2"));
        assert!(labels[2].starts_with("openai/gpt-5.3-codex@"));
    }

    #[test]
    fn select_ranked_candidates_prefers_available_35b_over_smaller_models() {
        let ranked = |provider: &str, model: &str, health_ok: bool| RankedCandidate {
            score: 1.0,
            health_ok,
            health_mode: (!health_ok).then(|| "resource_saturated".to_string()),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                name: format!("{provider}-{model}"),
                provider_type: provider.to_string(),
                model: Some(model.to_string()),
                api_key: Some("token".to_string()),
                base_url: Some(format!("http://{provider}.internal")),
                ..ProviderProfile::default()
            }),
        };

        let selected = select_ranked_candidates(
            vec![
                ranked("openai", "qwen3.6:35b", true),
                ranked("ollama", "qwen3.5:9b", true),
                ranked("ollama", "qwen3.5:4b", true),
            ],
            1,
            true,
        );

        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].configured_model, "qwen3.6:35b");
    }

    #[test]
    fn select_ranked_candidates_falls_from_busy_35b_to_available_9b() {
        let ranked = |provider: &str, model: &str, health_ok: bool| RankedCandidate {
            score: 1.0,
            health_ok,
            health_mode: (!health_ok).then(|| "resource_saturated".to_string()),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                name: format!("{provider}-{model}"),
                provider_type: provider.to_string(),
                model: Some(model.to_string()),
                api_key: Some("token".to_string()),
                base_url: Some(format!("http://{provider}.internal")),
                ..ProviderProfile::default()
            }),
        };

        let selected = select_ranked_candidates(
            vec![
                ranked("openai", "qwen3.6:35b", false),
                ranked("ollama9", "qwen3.5:9b", true),
                ranked("ollama4", "qwen3.5:4b", true),
            ],
            1,
            true,
        );

        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].configured_model, "qwen3.5:9b");
    }

    #[test]
    fn select_ranked_candidates_falls_from_busy_35b_and_9b_to_4b() {
        let ranked = |provider: &str, model: &str, health_ok: bool| RankedCandidate {
            score: 1.0,
            health_ok,
            health_mode: (!health_ok).then(|| "resource_saturated".to_string()),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                name: format!("{provider}-{model}"),
                provider_type: provider.to_string(),
                model: Some(model.to_string()),
                api_key: Some("token".to_string()),
                base_url: Some(format!("http://{provider}.internal")),
                ..ProviderProfile::default()
            }),
        };

        let selected = select_ranked_candidates(
            vec![
                ranked("openai", "qwen3.6:35b", false),
                ranked("ollama9", "qwen3.5:9b", false),
                ranked("ollama4", "qwen3.5:4b", true),
            ],
            1,
            true,
        );

        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].configured_model, "qwen3.5:4b");
    }

    #[test]
    fn model_size_tiers_match_local_pool_order() {
        assert_eq!(model_size_tier("qwen3.6:35b"), 3);
        assert_eq!(model_size_tier("qwen3.5:9b"), 2);
        assert_eq!(model_size_tier("qwen3.5:4b"), 1);
        assert_eq!(model_size_tier("unlabelled-model"), 0);
    }

    #[test]
    fn select_ranked_candidates_uses_fallback_family_before_duplicate_provider() {
        fn ranked(
            provider_type: &str,
            model: &str,
            score: f64,
            health_ok: bool,
        ) -> RankedCandidate {
            RankedCandidate {
                score,
                health_ok,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: format!("{provider_type}-{model}"),
                    provider_type: provider_type.to_string(),
                    model: Some(model.to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some("http://example.internal".to_string()),
                    ..ProviderProfile::default()
                }),
            }
        }

        let selected = select_ranked_candidates(
            vec![
                ranked("nvidia", "moonshotai/kimi-k2-instruct-0905", 5.0, true),
                ranked("nvidia", "minimaxai/minimax-m2.7", 4.9, true),
                ranked("ollama", "llama3.2", 2.0, false),
            ],
            2,
            true,
        );

        let labels = selected
            .iter()
            .map(|candidate| candidate.candidate_id())
            .collect::<Vec<_>>();
        assert_eq!(labels.len(), 2);
        assert_eq!(labels[0], "nvidia/moonshotai/kimi-k2-instruct-0905");
        assert!(labels[1].starts_with("ollama/llama3.2"));
    }

    #[test]
    fn adaptive_selection_prefers_idle_candidate_over_busy_fast_candidate() {
        fn ranked(host: &str) -> RankedCandidate {
            RankedCandidate {
                score: 1.0,
                health_ok: true,
                health_mode: None,
                generation_tokens_per_second: Some(40.0),
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: host.to_string(),
                    provider_type: "openai".to_string(),
                    model: Some("qwen3.5:9b".to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some(format!("http://{host}:18080/v1")),
                    ..ProviderProfile::default()
                }),
            }
        }

        let busy_fast = ranked("busy-fast");
        let idle_slow = ranked("idle-slow");
        let mut estimates = HashMap::new();
        estimates.insert(
            busy_fast.candidate.candidate_id(),
            CandidateDispatchEstimate {
                samples: 20,
                useful_rate: 1.0,
                service_time_ms: 1_000.0,
                queue_depth: 6,
                candidate_parallelism: 4,
                estimated_completion_ms: 7_000.0,
                estimated_useful_completion_ms: 7_000.0,
            },
        );
        estimates.insert(
            idle_slow.candidate.candidate_id(),
            CandidateDispatchEstimate {
                samples: 20,
                useful_rate: 0.9,
                service_time_ms: 3_000.0,
                queue_depth: 0,
                candidate_parallelism: 4,
                estimated_completion_ms: 3_000.0,
                estimated_useful_completion_ms: 3_333.0,
            },
        );

        let selected = select_adaptive_candidates(vec![busy_fast, idle_slow], 1, false, &estimates);
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].profile.base_url.as_deref(),
            Some("http://idle-slow:18080/v1")
        );
    }

    #[test]
    fn adaptive_selection_races_only_near_equal_useful_etas() {
        fn ranked(host: &str) -> RankedCandidate {
            RankedCandidate {
                score: 1.0,
                health_ok: true,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: host.to_string(),
                    provider_type: "openai".to_string(),
                    model: Some("qwen3.5:9b".to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some(format!("http://{host}:18080/v1")),
                    ..ProviderProfile::default()
                }),
            }
        }

        let first = ranked("first");
        let near = ranked("near");
        let far = ranked("far");
        let mut estimates = HashMap::new();
        for (candidate, eta) in [(&first, 1_000.0), (&near, 1_500.0), (&far, 8_000.0)] {
            estimates.insert(
                candidate.candidate.candidate_id(),
                CandidateDispatchEstimate {
                    samples: 0,
                    useful_rate: 1.0,
                    service_time_ms: eta,
                    queue_depth: 0,
                    candidate_parallelism: 4,
                    estimated_completion_ms: eta,
                    estimated_useful_completion_ms: eta,
                },
            );
        }

        let selected = select_adaptive_candidates(vec![first, near, far], 8, false, &estimates);
        assert_eq!(selected.len(), 2);
        assert!(selected.iter().all(|candidate| {
            candidate.candidate_id().contains("first") || candidate.candidate_id().contains("near")
        }));
    }

    #[test]
    fn adaptive_policy_converges_from_seed_to_observed_service_time() {
        let estimates = HashMap::from([
            (
                "fast".to_string(),
                CandidateDispatchEstimate {
                    samples: 20,
                    useful_rate: 1.0,
                    service_time_ms: 200.0,
                    queue_depth: 0,
                    candidate_parallelism: 6,
                    estimated_completion_ms: 200.0,
                    estimated_useful_completion_ms: 200.0,
                },
            ),
            (
                "near".to_string(),
                CandidateDispatchEstimate {
                    samples: 20,
                    useful_rate: 1.0,
                    service_time_ms: 220.0,
                    queue_depth: 0,
                    candidate_parallelism: 6,
                    estimated_completion_ms: 220.0,
                    estimated_useful_completion_ms: 220.0,
                },
            ),
            (
                "far".to_string(),
                CandidateDispatchEstimate {
                    samples: 20,
                    useful_rate: 1.0,
                    service_time_ms: 1_000.0,
                    queue_depth: 0,
                    candidate_parallelism: 6,
                    estimated_completion_ms: 1_000.0,
                    estimated_useful_completion_ms: 1_000.0,
                },
            ),
        ]);
        let policy = adaptive_dispatch_policy(&estimates, 8);
        assert!(policy.race_window_ms < 750.0);
        assert!(policy.race_window_ms >= 100.0);
        assert_eq!(policy.max_raced_candidates, 2);
    }

    #[test]
    fn provider_concurrency_seed_adjusts_with_useful_queue_capacity() {
        let seed = default_provider_concurrency_seed();
        let healthy = crate::metrics::CandidateCapacityEstimate {
            samples: 20,
            useful_rate: 0.95,
            service_time_ms: Some(1_000.0),
            queue_wait_ms: Some(20.0),
            ..crate::metrics::CandidateCapacityEstimate::default()
        };
        let constrained = crate::metrics::CandidateCapacityEstimate {
            samples: 20,
            useful_rate: 0.4,
            service_time_ms: Some(1_000.0),
            queue_wait_ms: Some(900.0),
            ..crate::metrics::CandidateCapacityEstimate::default()
        };
        assert_eq!(adaptive_provider_parallelism(&healthy), (seed + 2).min(64));
        assert_eq!(
            adaptive_provider_parallelism(&constrained),
            seed.saturating_sub(1).max(1)
        );
    }

    #[test]
    fn select_ranked_candidates_can_include_multiple_endpoints_when_deduplication_is_disabled() {
        fn ranked(base_url: &str, score: f64) -> RankedCandidate {
            RankedCandidate {
                score,
                health_ok: true,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: format!("llamacpp-{}", base_url.replace(':', "-")),
                    provider_type: "openai".to_string(),
                    model: Some("qwen3-32b-centriq2400".to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some(base_url.to_string()),
                    ..ProviderProfile::default()
                }),
            }
        }

        let selected = select_ranked_candidates(
            vec![
                ranked("http://192.168.1.60:18080/v1", 5.0),
                ranked("http://192.168.1.62:18080/v1", 4.9),
            ],
            2,
            false,
        );

        assert_eq!(selected.len(), 2);
        let selected_base_urls = selected
            .iter()
            .map(|candidate| candidate.profile.base_url.clone().unwrap_or_default())
            .collect::<Vec<_>>();
        assert!(
            selected_base_urls
                .iter()
                .any(|url| url == "http://192.168.1.60:18080/v1")
        );
        assert!(
            selected_base_urls
                .iter()
                .any(|url| url == "http://192.168.1.62:18080/v1")
        );
    }

    #[test]
    fn select_ranked_candidates_orders_healthy_endpoints_by_generation_throughput() {
        let ranked = |host: &str, throughput: Option<f64>, health_ok: bool| RankedCandidate {
            score: 1.0,
            health_ok,
            health_mode: (!health_ok).then(|| "error".to_string()),
            generation_tokens_per_second: throughput,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                name: host.to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3.5:9b".to_string()),
                api_key: Some("token".to_string()),
                base_url: Some(format!("http://{host}:18080/v1")),
                ..ProviderProfile::default()
            }),
        };

        let selected = select_ranked_candidates(
            vec![
                ranked("slow", Some(3.5), true),
                ranked("fast", Some(45.6), true),
                ranked("middle", Some(31.7), true),
                ranked("offline", Some(120.0), false),
            ],
            4,
            false,
        );
        let hosts = selected
            .iter()
            .map(|candidate| candidate.profile.base_url.clone().unwrap_or_default())
            .collect::<Vec<_>>();
        assert_eq!(
            hosts,
            vec![
                "http://fast:18080/v1",
                "http://middle:18080/v1",
                "http://slow:18080/v1",
                "http://offline:18080/v1",
            ]
        );
    }

    #[test]
    fn select_ranked_candidates_deduplicates_same_model_across_endpoints() {
        let ranked = |base_url: &str, score: f64| RankedCandidate {
            score,
            health_ok: true,
            health_mode: None,
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                name: base_url.to_string(),
                provider_type: "openai".to_string(),
                model: Some("qwen3.6:35b".to_string()),
                api_key: Some("token".to_string()),
                base_url: Some(base_url.to_string()),
                ..ProviderProfile::default()
            }),
        };
        let selected = select_ranked_candidates(
            vec![
                ranked("http://qc02:18080/v1", 5.0),
                ranked("http://qc03:18080/v1", 4.0),
            ],
            2,
            true,
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].profile.base_url.as_deref(),
            Some("http://qc02:18080/v1")
        );
    }

    #[test]
    fn round_robin_reorder_rotates_equivalent_endpoints() {
        fn ranked(base_url: &str, score: f64) -> RankedCandidate {
            RankedCandidate {
                score,
                health_ok: true,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: format!("llamacpp-{}", base_url.replace(':', "-")),
                    provider_type: "openai".to_string(),
                    model: Some("qwen3.6:35b".to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some(base_url.to_string()),
                    ..ProviderProfile::default()
                }),
            }
        }

        let ranked_candidates = vec![
            ranked("http://192.168.1.60:18080/v1", 5.0),
            ranked("http://192.168.1.62:18080/v1", 4.9),
            ranked("http://192.168.1.63:18080/v1", 4.8),
            RankedCandidate {
                score: 1.0,
                health_ok: true,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    provider_type: "ollama".to_string(),
                    model: Some("qwen3.5:4b".to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some("http://ollama.internal:11434".to_string()),
                    ..ProviderProfile::default()
                }),
            },
        ];

        let context = round_robin_context(&ranked_candidates, "general", "assistant")
            .expect("round-robin context");
        let rotated = reorder_ranked_candidates_for_round_robin(ranked_candidates, &context, 1);
        let selected = select_ranked_candidates(rotated, 1, true);
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].profile.base_url.as_deref(),
            Some("http://192.168.1.62:18080/v1")
        );
    }

    #[test]
    fn endpoint_scoped_candidates_do_not_trigger_provider_family_backoff() {
        let local_openai = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("qwen3.6:35b".to_string()),
            api_key: Some("token".to_string()),
            base_url: Some("http://192.168.1.60:18080/v1".to_string()),
            ..ProviderProfile::default()
        });
        assert!(!candidate_uses_provider_family_backoff(&local_openai));
        assert!(!error_should_backoff_provider_family(
            &local_openai,
            "upstream error: error sending request",
        ));
        assert!(error_should_backoff_provider_family(
            &local_openai,
            "status 401 unauthorized",
        ));

        let shared_openai = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("gpt-5".to_string()),
            api_key: Some("token".to_string()),
            base_url: None,
            ..ProviderProfile::default()
        });
        assert!(candidate_uses_provider_family_backoff(&shared_openai));
        assert!(error_should_backoff_provider_family(
            &shared_openai,
            "upstream error: bad gateway",
        ));
    }

    #[test]
    fn select_ranked_candidates_reserves_ollama_fallback_slot() {
        fn ranked(
            provider_type: &str,
            model: &str,
            score: f64,
            health_ok: bool,
        ) -> RankedCandidate {
            RankedCandidate {
                score,
                health_ok,
                health_mode: None,
                generation_tokens_per_second: None,
                candidate: ProviderCandidate::from_profile(ProviderProfile {
                    name: format!("{provider_type}-{model}"),
                    provider_type: provider_type.to_string(),
                    model: Some(model.to_string()),
                    api_key: Some("token".to_string()),
                    base_url: Some("http://example.internal".to_string()),
                    specialties: if provider_type == "ollama" {
                        vec!["local".to_string()]
                    } else {
                        Vec::new()
                    },
                    ..ProviderProfile::default()
                }),
            }
        }

        let selected = select_ranked_candidates(
            vec![
                ranked("openai", "gpt-5.3-codex", 9.0, true),
                ranked("nvidia", "moonshotai/kimi-k2-instruct-0905", 8.0, true),
                ranked("gemini", "gemini-2.5-flash", 7.0, true),
                ranked("ollama", "llama3.2", 1.0, false),
            ],
            3,
            true,
        );

        let labels = selected
            .iter()
            .map(|candidate| candidate.candidate_id())
            .collect::<Vec<_>>();
        assert!(
            labels
                .iter()
                .any(|label| label.starts_with("ollama/llama3.2"))
        );
        assert_eq!(labels.len(), 3);
    }

    #[test]
    fn candidate_id_scopes_ollama_endpoints() {
        let first = ProviderCandidate::from_profile(ProviderProfile {
            name: "ollama-openai-compat".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("qwen2.5-coder:1.5b".to_string()),
            base_url: Some(
                "http://ollama-openai-compat.ollama.svc.cluster.local:11434".to_string(),
            ),
            ..ProviderProfile::default()
        });
        let second = ProviderCandidate::from_profile(ProviderProfile {
            name: "ollama-native".to_string(),
            provider_type: "ollama".to_string(),
            model: Some("qwen2.5-coder:1.5b".to_string()),
            base_url: Some("http://ollama.ollama.svc.cluster.local:11434".to_string()),
            ..ProviderProfile::default()
        });
        let nvidia = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "nvidia".to_string(),
            model: Some("minimaxai/minimax-m2.7".to_string()),
            ..ProviderProfile::default()
        });

        assert_ne!(first.candidate_id(), second.candidate_id());
        assert!(
            first
                .candidate_id()
                .starts_with("ollama/qwen2.5-coder:1.5b@")
        );
        assert!(
            second
                .candidate_id()
                .starts_with("ollama/qwen2.5-coder:1.5b@")
        );
        assert_eq!(nvidia.candidate_id(), "nvidia/minimaxai/minimax-m2.7");
    }

    #[test]
    fn candidate_id_scopes_openai_endpoints() {
        let first = ProviderCandidate::from_profile(ProviderProfile {
            name: "LlamaCppQC00".to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen3-32b-centriq2400".to_string()),
            api_key: Some("token".to_string()),
            base_url: Some("http://192.168.1.60:18080/v1".to_string()),
            ..ProviderProfile::default()
        });
        let second = ProviderCandidate::from_profile(ProviderProfile {
            name: "LlamaCppQC02".to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen3-32b-centriq2400".to_string()),
            api_key: Some("token".to_string()),
            base_url: Some("http://192.168.1.62:18080/v1".to_string()),
            ..ProviderProfile::default()
        });
        let openai_cloud = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("gpt-5.3-codex".to_string()),
            api_key: Some("token".to_string()),
            ..ProviderProfile::default()
        });

        assert_ne!(first.candidate_id(), second.candidate_id());
        assert!(
            first
                .candidate_id()
                .starts_with("openai/qwen3-32b-centriq2400@")
        );
        assert!(
            second
                .candidate_id()
                .starts_with("openai/qwen3-32b-centriq2400@")
        );
        assert_eq!(openai_cloud.candidate_id(), "openai/gpt-5.3-codex");
    }

    #[test]
    fn endpoint_telemetry_summarizes_scoped_success_and_failure_counts() {
        fn candidate_metric(
            candidate_id: &str,
            provider: &str,
            model: &str,
            successes: u64,
            failures: u64,
        ) -> CandidateMetricsSummary {
            let total = successes + failures;
            CandidateMetricsSummary {
                candidate_id: candidate_id.to_string(),
                host_id: Some("test-host".to_string()),
                provider: Some(provider.to_string()),
                model: Some(model.to_string()),
                configured_model: Some(model.to_string()),
                resolved_model: Some(model.to_string()),
                specialties: Vec::new(),
                successes,
                failures,
                total,
                average_latency_ms: Some(420.0),
                min_latency_ms: Some(100),
                max_latency_ms: Some(900),
                success_rate: if total > 0 {
                    Some(successes as f64 / total as f64)
                } else {
                    None
                },
                ewma_latency_ms: Some(420.0),
                successful_latency_samples: 3,
                successful_latency_average_ms: Some(420.0),
                successful_latency_min_ms: Some(100),
                successful_latency_max_ms: Some(900),
                successful_latency_ewma_ms: Some(420.0),
                failed_latency_samples: 0,
                failed_latency_average_ms: None,
                failed_latency_min_ms: None,
                failed_latency_max_ms: None,
                failed_latency_ewma_ms: None,
                stale_failures: 0,
                queue_wait_average_ms: Some(80.0),
                queue_wait_min_ms: Some(10),
                queue_wait_max_ms: Some(200),
                ewma_queue_wait_ms: Some(80.0),
                ewma_inference_ms: Some(340.0),
                ewma_prompt_tokens: None,
                ewma_tokens_estimate: None,
                ewma_completion_tokens: None,
                generation_tokens_per_second_average: Some(20.0),
                generation_tokens_per_second_min: Some(10.0),
                generation_tokens_per_second_max: Some(30.0),
                generation_tokens_per_second_ewma: Some(20.0),
                ewma_quality: 0.5,
                last_status: Some("success".to_string()),
                last_error: None,
                updated_at: Some(1_789_999_999.0),
                health_ok: Some(true),
                health_mode: Some("runtime_completion".to_string()),
                health_checked_at: Some(1_789_999_999.0),
                routing_profiles: std::collections::HashMap::new(),
            }
        }

        let rows = summarize_endpoint_telemetry(&[
            candidate_metric(
                "openai/qwen3.6:35b@192_168_1_60_18080_v1",
                "openai",
                "qwen3.6:35b",
                21,
                63,
            ),
            candidate_metric(
                "openai/qwen3.6:35b@192_168_1_62_18080_v1",
                "openai",
                "qwen3.6:35b",
                18,
                49,
            ),
            candidate_metric("openai/gpt-5.3-codex", "openai", "gpt-5.3-codex", 5, 1),
        ]);

        assert_eq!(rows.len(), 2, "unscoped candidates should be excluded");
        assert_eq!(rows[0].endpoint_scope, "192_168_1_60_18080_v1");
        assert_eq!(rows[0].endpoint_host.as_deref(), Some("192.168.1.60"));
        assert_eq!(rows[0].endpoint_suffix.as_deref(), Some(".60"));
        assert_eq!(rows[0].successes, 21);
        assert_eq!(rows[0].failures, 63);
        assert_eq!(rows[1].endpoint_scope, "192_168_1_62_18080_v1");
        assert_eq!(rows[1].endpoint_host.as_deref(), Some("192.168.1.62"));
        assert_eq!(rows[1].endpoint_suffix.as_deref(), Some(".62"));
    }

    #[tokio::test]
    async fn context_only_scope_suppresses_content_audit_and_durable_learning_rows() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = GailConfig::default();
        config.storage.metrics_path = temp.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path =
            temp.path().join("adaptive.json").display().to_string();
        config.storage.api_issues_path = temp.path().join("issues.json").display().to_string();
        config.storage.llm_ledger_path = temp.path().join("ledger.jsonl").display().to_string();
        config.storage.trainer_output_path = temp.path().join("training").display().to_string();
        config.llm_ledger.enabled = true;
        let service = GailService::new(config).await.expect("service");
        crate::business_context::without_learning(async {
            assert!(
                service
                    .optional_audit_text(Some("private-source"))
                    .is_none()
            );
            assert!(
                !service
                    .json_for_audit(&json!({"content":"private-source"}))
                    .contains("private-source")
            );
            service
                .record_llm_interaction(LlmLedgerRecord {
                    request_id: "private-context".into(),
                    prompt_text: "private-source".into(),
                    ..LlmLedgerRecord::default()
                })
                .await;
        })
        .await;
        service
            .record_llm_interaction(LlmLedgerRecord {
                request_id: "ordinary-request".into(),
                prompt_text: "permitted-source".into(),
                ..LlmLedgerRecord::default()
            })
            .await;
        let ledger = temp.path().join("ledger.jsonl");
        for _ in 0..50 {
            if tokio::fs::read_to_string(&ledger)
                .await
                .unwrap_or_default()
                .contains("ordinary-request")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let contents = tokio::fs::read_to_string(ledger)
            .await
            .expect("ledger persisted");
        assert!(contents.contains("ordinary-request"));
        assert!(!contents.contains("private-source") && !contents.contains("private-context"));
    }

    fn single_slot_test_config(temp: &tempfile::TempDir, base_url: String) -> GailConfig {
        let mut config = GailConfig::default();
        config.storage.metrics_path = temp.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path =
            temp.path().join("adaptive.json").display().to_string();
        config.storage.api_issues_path = temp.path().join("api_issues.json").display().to_string();
        config.storage.llm_ledger_path = temp.path().join("llm_ledger.jsonl").display().to_string();
        config.storage.trainer_output_path = temp.path().join("training").display().to_string();
        config.providers = vec![ProviderProfile {
            name: "LlamaCppSingleSlot".to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen3-32b-centriq2400".to_string()),
            api_key: Some("token".to_string()),
            base_url: Some(base_url),
            max_concurrent_requests: Some(1),
            ..ProviderProfile::default()
        }];
        config
    }

    /// Poll the load tracker until a candidate reaches the expected
    /// in-flight/waiting counts, failing with the observed counts otherwise.
    async fn wait_for_candidate_load(
        service: &GailService,
        candidate_id: &str,
        in_flight: usize,
        waiting: usize,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let (current_in_flight, current_waiting) = {
                let tracker = service.inner.load_tracker.lock().await;
                (
                    tracker
                        .candidate_in_flight
                        .get(candidate_id)
                        .copied()
                        .unwrap_or(0),
                    tracker
                        .candidate_waiting
                        .get(candidate_id)
                        .copied()
                        .unwrap_or(0),
                )
            };
            if current_in_flight == in_flight && current_waiting == waiting {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "candidate load never reached in_flight={in_flight} waiting={waiting}; \
                 observed in_flight={current_in_flight} waiting={current_waiting}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn single_slot_direct_request(
        base_url: String,
        timeout_seconds: u64,
    ) -> ProviderCompletionRequest {
        ProviderCompletionRequest {
            provider: "openai".to_string(),
            model: Some("qwen3-32b-centriq2400".to_string()),
            api_key: Some("token".to_string()),
            access_token: None,
            base_url: Some(base_url),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: MessageContent::Text("Return a trading advisory.".to_string()),
                ..Default::default()
            }],
            system: None,
            max_tokens: Some(64),
            temperature: Some(0.2),
            timeout_seconds: Some(timeout_seconds),
            reasoning_effort: None,
            request_category: Some("trading_advisory".to_string()),
            workflow: Some("trading".to_string()),
            role: Some("assistant".to_string()),
            min_model_size_b: None,
            strict_no_downgrade: None,
            source: Some("gail_trading".to_string()),
            request_profile: Some("trading".to_string()),
            extensions: Default::default(),
        }
    }

    async fn mount_slow_chat_backend(delay: Duration) -> wiremock::MockServer {
        use wiremock::{
            Mock, MockServer, ResponseTemplate,
            matchers::{method, path},
        };
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "qwen3-32b-centriq2400"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(delay)
                    .set_body_json(json!({
                        "id": "chatcmpl-slow",
                        "object": "chat.completion",
                        "model": "qwen3-32b-centriq2400",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "{\"action\":\"hold\"}"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                    })),
            )
            .mount(&server)
            .await;
        server
    }

    /// Regression for the 28-29 Nov advisor starvation. The trading advisor
    /// (`advisor_early_quorum: 1`) and best-of-N fan-out abort straggler
    /// tasks. A straggler that had just won a freed candidate slot was parked
    /// in the `queue_wait` metrics write while holding a bare
    /// `LoadReservation`; aborting it there leaked the slot for the life of
    /// the process, so a `max_concurrent_requests: 1` candidate stayed full
    /// while its backend sat idle.
    #[tokio::test]
    async fn cancelled_queue_waiter_releases_the_slot_it_just_reserved() {
        let temp = tempfile::tempdir().expect("tempdir");
        let service = GailService::new(single_slot_test_config(
            &temp,
            "http://127.0.0.1:9/v1".to_string(),
        ))
        .await
        .expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        let candidate_id = candidate.candidate_id();

        let active = service
            .reserve_candidate_load(&candidate)
            .await
            .expect("first reservation");
        let waiter = {
            let service = service.clone();
            let candidate = candidate.clone();
            tokio::spawn(async move {
                service
                    .reserve_candidate_load_with_backpressure(&candidate)
                    .await
                    .is_some()
            })
        };
        wait_for_candidate_load(&service, &candidate_id, 1, 1).await;

        // Park the waiter in the metrics write that follows a successful
        // reservation, then free the active slot so the waiter claims it.
        let metrics_lock = service.inner.metrics.lock_for_test().await;
        active.release().await;
        wait_for_candidate_load(&service, &candidate_id, 1, 0).await;
        assert!(
            !waiter.is_finished(),
            "waiter should be parked in its post-reservation metrics write"
        );

        // The caller gives up on the straggler (quorum reached, round deadline
        // or client disconnect) exactly while it owns the slot.
        waiter.abort();
        assert!(waiter.await.expect_err("aborted").is_cancelled());
        drop(metrics_lock);

        wait_for_candidate_load(&service, &candidate_id, 0, 0).await;
        assert!(
            service.reserve_candidate_load(&candidate).await.is_some(),
            "the slot owned by the cancelled waiter must be reservable again"
        );
    }

    /// Cancelling `LoadReservationGuard::release()` while it waits for the
    /// tracker lock must still return the slot. The guard used to take its
    /// reservation before awaiting the lock, so Drop had nothing to release.
    #[tokio::test]
    async fn cancelled_guard_release_still_returns_the_slot() {
        let temp = tempfile::tempdir().expect("tempdir");
        let service = GailService::new(single_slot_test_config(
            &temp,
            "http://127.0.0.1:9/v1".to_string(),
        ))
        .await
        .expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        let candidate_id = candidate.candidate_id();
        let guard = service
            .reserve_candidate_load(&candidate)
            .await
            .expect("reservation");

        let tracker = service.inner.load_tracker.lock().await;
        let release = tokio::spawn(async move { guard.release().await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !release.is_finished(),
            "release should wait for the tracker"
        );
        release.abort();
        assert!(release.await.expect_err("aborted").is_cancelled());
        drop(tracker);

        wait_for_candidate_load(&service, &candidate_id, 0, 0).await;
    }

    /// Regression for `gail_requests_in_progress` /
    /// `gail_requests_unaccounted_total` climbing to 1850-2665: a
    /// `direct_complete` future dropped mid-flight (advisor straggler abort,
    /// HTTP client disconnect) never recorded a terminal outcome.
    #[tokio::test]
    async fn cancelled_direct_completion_is_accounted_and_releases_capacity() {
        let backend = mount_slow_chat_backend(Duration::from_secs(30)).await;
        let temp = tempfile::tempdir().expect("tempdir");
        let service = GailService::new(single_slot_test_config(&temp, backend.uri()))
            .await
            .expect("service");
        let request = single_slot_direct_request(backend.uri(), 60);
        let candidate = ProviderCandidate::from_profile(
            service
                .direct_provider_profile(&request)
                .expect("configured endpoint"),
        );
        let candidate_id = candidate.candidate_id();

        let in_flight = {
            let service = service.clone();
            tokio::spawn(async move { service.direct_complete(request).await })
        };
        wait_for_candidate_load(&service, &candidate_id, 1, 0).await;
        let during = service.metrics().prometheus_metrics().await;
        assert!(during.contains("gail_requests_in_progress 1"), "{during}");

        in_flight.abort();
        assert!(in_flight.await.expect_err("aborted").is_cancelled());

        wait_for_candidate_load(&service, &candidate_id, 0, 0).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let after = service.metrics().prometheus_metrics().await;
            if after.contains("gail_requests_in_progress 0\n") {
                assert!(
                    after.contains("gail_requests_received_total 1\n"),
                    "{after}"
                );
                assert!(
                    after.contains("gail_requests_unaccounted_total 0\n"),
                    "{after}"
                );
                assert!(after.contains("gail_requests_queued 0\n"), "{after}");
                assert!(
                    after.contains("gail_requests_cancelled_total 1\n"),
                    "{after}"
                );
                assert!(after.contains("gail_requests_failed_total 0\n"), "{after}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "cancelled request was never accounted:\n{after}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// A direct provider call must honour the request's timeout end to end.
    /// The adapter applies the timeout per HTTP attempt and retries timeouts,
    /// so a hung backend previously held the candidate slot for roughly
    /// `(retries + 1) * timeout_seconds` plus backoff.
    #[tokio::test]
    async fn direct_completion_timeout_bounds_adapter_retries() {
        let backend = mount_slow_chat_backend(Duration::from_secs(30)).await;
        let temp = tempfile::tempdir().expect("tempdir");
        let service = GailService::new(single_slot_test_config(&temp, backend.uri()))
            .await
            .expect("service");
        let request = single_slot_direct_request(backend.uri(), 1);
        let candidate = ProviderCandidate::from_profile(
            service
                .direct_provider_profile(&request)
                .expect("configured endpoint"),
        );

        let started = Instant::now();
        let error = service
            .direct_complete(request)
            .await
            .expect_err("hung backend must time out");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(2_500),
            "direct completion ignored its 1s timeout and took {elapsed:?}: {error}"
        );
        assert!(error.is_timeout(), "{error}");
        wait_for_candidate_load(&service, &candidate.candidate_id(), 0, 0).await;
        let after = service.metrics().prometheus_metrics().await;
        assert!(after.contains("gail_requests_in_progress 0\n"), "{after}");
        assert!(
            after.contains("gail_requests_timed_out_total 1\n"),
            "{after}"
        );
    }

    #[tokio::test]
    async fn load_reservation_guard_drop_releases_candidate_slot() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = GailConfig::default();
        config.storage.metrics_path = temp.path().join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path =
            temp.path().join("adaptive.json").display().to_string();
        config.storage.api_issues_path = temp.path().join("api_issues.json").display().to_string();
        config.storage.llm_ledger_path = temp.path().join("llm_ledger.jsonl").display().to_string();
        config.storage.trainer_output_path = temp.path().join("training").display().to_string();
        config.providers = vec![ProviderProfile {
            name: "LlamaCppQC00".to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen3-32b-centriq2400".to_string()),
            api_key: Some("token".to_string()),
            base_url: Some("http://192.168.1.60:18080/v1".to_string()),
            max_concurrent_requests: Some(1),
            ..ProviderProfile::default()
        }];
        let service = GailService::new(config).await.expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());

        let guard = service
            .reserve_candidate_load(&candidate)
            .await
            .expect("reserve load");
        drop(guard);

        let second = service
            .reserve_candidate_load(&candidate)
            .await
            .expect("candidate reservation should be released after guard drop");

        // A dispatch-time race must be handled by the caller's fallback
        // wave, not by entering the long queue wait intended for a candidate
        // that was already known to be busy during ranking.
        let race_started = Instant::now();
        assert!(
            service.reserve_candidate_load(&candidate).await.is_none(),
            "the single-slot candidate must reject the competing reservation"
        );
        assert!(
            race_started.elapsed() < Duration::from_secs(1),
            "a reservation race must return without queueing"
        );

        // The next request must remain pending without polling, then wake as
        // soon as the active reservation releases capacity.
        let waiting_service = service.clone();
        let waiting_candidate = candidate.clone();
        let waiter = tokio::spawn(async move {
            waiting_service
                .reserve_candidate_load_with_backpressure(&waiting_candidate)
                .await
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "waiter should queue at the limit");

        second.release().await;
        let queued_reservation = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("capacity release should wake the waiter")
            .expect("waiter task should complete")
            .expect("waiter should acquire released capacity");
        queued_reservation.release().await;
        let tracker = service.inner.load_tracker.lock().await;
        assert_eq!(
            tracker.candidate_waiting.get(&candidate.candidate_id()),
            None
        );
    }

    #[test]
    fn ranked_candidate_quota_backoff_detects_cached_quota_health() {
        let candidate = RankedCandidate {
            score: 1.0,
            health_ok: false,
            health_mode: Some("quota".to_string()),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                provider_type: "nvidia".to_string(),
                model: Some("moonshotai/kimi-k2-instruct-0905".to_string()),
                api_key: Some("token".to_string()),
                ..ProviderProfile::default()
            }),
        };
        assert!(ranked_candidate_is_in_quota_backoff(&candidate));
        assert!(ranked_candidate_is_in_provider_backoff(&candidate));
    }

    #[test]
    fn ranked_candidate_health_error_enters_provider_backoff() {
        let candidate = RankedCandidate {
            score: 1.0,
            health_ok: false,
            health_mode: Some("error".to_string()),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(ProviderProfile {
                provider_type: "openai".to_string(),
                model: Some("gail-inhouse:latest".to_string()),
                base_url: Some("http://192.168.1.66:18081/v1".to_string()),
                api_key: Some("token".to_string()),
                source: Some("ansible_llamacpp_trained".to_string()),
                ..ProviderProfile::default()
            }),
        };
        assert!(ranked_candidate_is_in_provider_backoff(&candidate));
    }

    #[test]
    fn trained_llamacpp_profiles_are_secondary_to_generic_routing() {
        let trained = ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("gail-inhouse:latest".to_string()),
            source: Some("ansible_llamacpp_trained".to_string()),
            ..ProviderProfile::default()
        };
        let primary = ProviderProfile {
            provider_type: "openai".to_string(),
            model: Some("qwen3.5:9b".to_string()),
            source: Some("ansible_llamacpp".to_string()),
            ..ProviderProfile::default()
        };

        assert!(is_trained_llamacpp_profile(&trained));
        assert!(!is_trained_llamacpp_profile(&primary));
        assert!(!is_trained_llamacpp_profile(&ProviderProfile::default()));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_nested_429_as_quota() {
        let bucket = runtime_failure_health_bucket(
            Some(r#"nvidia upstream error: {"status":429,"title":"Too Many Requests"}"#),
            Some(12),
        );
        assert_eq!(bucket.mode.as_deref(), Some("quota"));
        assert_eq!(bucket.ok, Some(false));
        assert_eq!(bucket.latency_ms, Some(12));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_502_as_upstream_backoff() {
        let message = "nvidia upstream error: error sending request for url (https://integrate.api.nvidia.com/v1/chat/completions)";
        let bucket = runtime_failure_health_bucket(Some(message), Some(34));
        assert_eq!(bucket.mode.as_deref(), Some("upstream"));
        assert!(message_indicates_provider_backoff(message));
    }

    #[test]
    fn orchestration_failure_status_maps_adaptive_backoff_to_503() {
        let message = "all suitable providers are currently in adaptive backoff; retry after the recorded mitigation window";
        assert_eq!(
            orchestration_failure_status(message),
            Some(StatusCode::SERVICE_UNAVAILABLE)
        );
    }

    #[test]
    fn orchestration_failure_status_keeps_transient_upstream_as_502() {
        let message = "nvidia upstream error: error sending request for url (https://integrate.api.nvidia.com/v1/chat/completions)";
        assert_eq!(
            orchestration_failure_status(message),
            Some(StatusCode::BAD_GATEWAY)
        );
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_ollama_saturation_as_local_backoff() {
        let message = "ollama upstream error: local Ollama request queue is saturated; backing off before retrying in 120s";
        let bucket = runtime_failure_health_bucket(Some(message), Some(2000));
        assert_eq!(bucket.mode.as_deref(), Some("ollama_saturated"));
        assert!(message_indicates_provider_backoff(message));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_model_retirement_as_missing_endpoint() {
        let message = r#"nvidia upstream error: {"detail":"The model 'deepseek-ai/deepseek-v3.2' has reached its end of life on 2026-05-04T00:00:00Z and is no longer available.","status":410,"title":"Gone"}"#;
        let bucket = runtime_failure_health_bucket(Some(message), Some(19));
        assert_eq!(bucket.mode.as_deref(), Some("missing_endpoint"));
        assert!(!message_indicates_transient_provider_failure(message));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_auth_failure_as_unconfigured() {
        let message = r#"nvidia upstream error: {"detail":"Authentication failed","status":401,"title":"Unauthorized"}"#;
        let bucket = runtime_failure_health_bucket(Some(message), Some(21));
        assert_eq!(bucket.mode.as_deref(), Some("unconfigured"));
        assert!(message_indicates_provider_backoff(message));
    }

    #[test]
    fn host_budget_ratio_and_overload_detection_work_for_shared_host() {
        let candidate = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "ollama".to_string(),
            model: Some("llama3.2".to_string()),
            host_group: Some("host-a".to_string()),
            host_cpu_budget: Some(16.0),
            host_ram_budget_mb: Some(65_536),
            host_vram_budget_mb: Some(24_576),
            ..ProviderProfile::default()
        });
        let safe = HostLoad {
            requests: 2,
            cpu: 10.0,
            ram_mb: 32_768,
            vram_mb: 12_000,
        };
        assert!(!host_budget_exceeded(&candidate, &safe));
        let overloaded = HostLoad {
            requests: 4,
            cpu: 18.0,
            ram_mb: 72_000,
            vram_mb: 20_000,
        };
        assert!(host_budget_ratio(&candidate, &overloaded) > 1.0);
        assert!(host_budget_exceeded(&candidate, &overloaded));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_resource_saturation() {
        let message =
            "candidate skipped because configured concurrency/resource budget is exhausted";
        let bucket = runtime_failure_health_bucket(Some(message), Some(5));
        assert_eq!(bucket.mode.as_deref(), Some("resource_saturated"));
        assert!(message_indicates_provider_backoff(message));
    }

    #[test]
    fn runtime_failure_health_bucket_classifies_nmc_constrained() {
        let message = "candidate skipped because NMC/Tracey telemetry reports constrained capacity (agent=tracey-1, host=node-a, status=healthy, mode=constrained, optimize_status=avoid, pressure_ratio=1.25)";
        let bucket = runtime_failure_health_bucket(Some(message), Some(7));
        assert_eq!(bucket.mode.as_deref(), Some("nmc_constrained"));
        assert!(message_indicates_provider_backoff(message));
    }

    #[test]
    fn dispatch_capacity_race_is_not_provider_failure() {
        assert!(is_dispatch_capacity_race(Some(
            "candidate capacity was unavailable at dispatch (reservation race; trying fallback candidates)"
        )));
        assert!(!is_dispatch_capacity_race(Some(
            "candidate capacity was unavailable at dispatch after 250ms of queue waiting"
        )));
        assert!(!is_dispatch_capacity_race(Some("connection refused")));
    }

    #[test]
    fn cached_health_ttl_keeps_ollama_transient_failures_short_lived() {
        let default_ttl = 1800.0;
        let timeout_ttl = cached_health_ttl_seconds(true, false, Some("timeout"), default_ttl);
        let upstream_ttl = cached_health_ttl_seconds(true, false, Some("upstream"), default_ttl);
        let saturation_ttl =
            cached_health_ttl_seconds(true, false, Some("ollama_saturated"), default_ttl);

        assert!(timeout_ttl >= 1.0 && timeout_ttl <= 120.0);
        assert!(upstream_ttl >= 1.0 && upstream_ttl <= 120.0);
        assert!(saturation_ttl >= 1.0 && saturation_ttl <= 120.0);
        assert_eq!(
            cached_health_ttl_seconds(false, false, Some("timeout"), default_ttl),
            default_ttl
        );
    }

    #[test]
    fn cached_health_ttl_keeps_ansible_llamacpp_restarts_short_lived() {
        let default_ttl = 1800.0;
        let local_ttl = cached_health_ttl_seconds(true, true, None, default_ttl);
        assert!(local_ttl >= 5.0 && local_ttl <= 120.0);
        assert_eq!(
            cached_health_ttl_seconds(false, true, Some("upstream"), default_ttl),
            local_ttl
        );
    }

    #[test]
    fn trained_ansible_llamacpp_profiles_use_short_health_ttl() {
        let candidate = ProviderCandidate::from_profile(ProviderProfile {
            source: Some("ansible_llamacpp_trained".to_string()),
            provider_type: "openai".to_string(),
            model: Some("gail-inhouse:latest".to_string()),
            base_url: Some("http://127.0.0.1:18081/v1".to_string()),
            ..ProviderProfile::default()
        });

        assert!(is_local_llamacpp_candidate(&candidate));
        assert!(
            cached_health_ttl_seconds(false, is_local_llamacpp_candidate(&candidate), None, 1800.0,)
                <= 120.0
        );
    }

    #[test]
    fn provider_family_backoff_does_not_throttle_all_ollama_endpoints_on_saturation() {
        let ollama = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "ollama".to_string(),
            model: Some("qwen2.5-coder:1.5b".to_string()),
            base_url: Some(
                "http://ollama-openai-compat.ollama.svc.cluster.local:11434".to_string(),
            ),
            ..ProviderProfile::default()
        });
        let nvidia = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "nvidia".to_string(),
            model: Some("minimaxai/minimax-m2.7".to_string()),
            ..ProviderProfile::default()
        });
        let saturation = "ollama upstream error: local Ollama request queue is saturated; backing off before retrying in 90s";
        let upstream = "nvidia upstream error: error sending request for url (https://integrate.api.nvidia.com/v1/chat/completions)";

        assert!(!error_should_backoff_provider_family(&ollama, saturation));
        assert!(error_should_backoff_provider_family(&nvidia, upstream));
    }

    #[test]
    fn classify_workload_prefers_solver_for_project_solver_workflows() {
        assert_eq!(
            classify_workload("project_solver", "planner"),
            WorkloadClass::Solver
        );
        assert_eq!(
            classify_workload("direct", "assistant"),
            WorkloadClass::Interactive
        );
        assert_eq!(
            classify_workload("trading", "assistant"),
            WorkloadClass::Trading
        );
        assert_eq!(
            classify_workload("direct", "trading"),
            WorkloadClass::Trading
        );
    }

    #[test]
    fn classify_workload_routes_generic_octobot_advisories_to_reserved_pool() {
        assert_eq!(
            classify_workload_with_context(
                "direct",
                "assistant",
                Some("trading_advisory"),
                None,
                None,
                None,
            ),
            WorkloadClass::Trading
        );
        assert_eq!(
            classify_workload_with_context(
                "direct",
                "assistant",
                None,
                Some("octobot_trading"),
                None,
                None,
            ),
            WorkloadClass::Trading
        );
    }

    #[test]
    fn classify_workload_routes_generic_solver_prompts_away_from_interactive_pool() {
        assert_eq!(
            classify_workload_with_context(
                "direct",
                "assistant",
                None,
                None,
                Some("refiner"),
                Some("Research the problem and propose a coding solution."),
            ),
            WorkloadClass::Solver
        );
        assert_eq!(
            classify_workload_with_context(
                "general",
                "general",
                None,
                None,
                Some("continuum"),
                Some("Create an execution plan for the planner."),
            ),
            WorkloadClass::Solver
        );
    }

    #[test]
    fn classify_workload_routes_approval_reviews_to_interactive_pool() {
        assert_eq!(
            classify_workload_with_context(
                "conductor_safe_approval",
                "reviewer",
                Some("approval_review"),
                None,
                Some("conductor"),
                Some("Return a safe JSON approval verdict."),
            ),
            WorkloadClass::Interactive
        );
    }

    #[test]
    fn configured_candidates_are_filtered_to_declared_workflow_roles() {
        let planner = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "ollama".to_string(),
            model: Some("planner".to_string()),
            roles: vec!["planner".to_string()],
            ..ProviderProfile::default()
        });
        let generalist = ProviderCandidate::from_profile(ProviderProfile {
            provider_type: "ollama".to_string(),
            model: Some("generalist".to_string()),
            roles: vec![
                "general".to_string(),
                "planner".to_string(),
                "reviewer".to_string(),
                "researcher".to_string(),
            ],
            ..ProviderProfile::default()
        });

        assert!(candidate_supports_role(&planner, "planner"));
        assert!(!candidate_supports_role(&planner, "researcher"));
        assert!(candidate_supports_role(&generalist, "researcher"));
    }

    #[test]
    fn configured_candidates_are_included_for_preferred_provider_fallback() {
        let request = CompletionRequest {
            request_id: None,
            workflow: Some("project_solver".to_string()),
            role: Some("planner".to_string()),
            preferred_provider: Some("openai".to_string()),
            preferred_model: Some("gpt-5.3-codex".to_string()),
            preferred_api_key: None,
            preferred_access_token: None,
            fallback_provider: None,
            fallback_model: None,
            fallback_api_key: None,
            fallback_access_token: None,
            base_url: None,
            include_configured: Some(false),
            selection_mode: None,
            max_candidates: None,
            messages: Vec::new(),
            system: None,
            max_tokens: None,
            temperature: None,
            timeout_seconds: None,
            reasoning_effort: None,
            request_category: None,
            source: None,
            request_profile: None,
            extensions: Default::default(),
        };
        assert!(should_include_configured_candidates(false, &request, true));
    }

    #[test]
    fn configured_candidates_respect_explicit_non_preferred_request_mode() {
        let request = CompletionRequest {
            request_id: None,
            workflow: Some("direct".to_string()),
            role: Some("assistant".to_string()),
            preferred_provider: None,
            preferred_model: None,
            preferred_api_key: None,
            preferred_access_token: None,
            fallback_provider: Some("ollama".to_string()),
            fallback_model: Some("llama3.2:3b".to_string()),
            fallback_api_key: None,
            fallback_access_token: None,
            base_url: None,
            include_configured: Some(false),
            selection_mode: None,
            max_candidates: Some(1),
            messages: Vec::new(),
            system: None,
            max_tokens: None,
            temperature: None,
            timeout_seconds: None,
            reasoning_effort: None,
            request_category: None,
            source: None,
            request_profile: None,
            extensions: Default::default(),
        };
        assert!(!should_include_configured_candidates(false, &request, true));
        assert!(should_include_configured_candidates(false, &request, false));
    }

    #[test]
    fn request_candidate_model_allowed_rejects_unconfigured_ollama_model_by_default() {
        let config = GailConfig {
            providers: vec![ProviderProfile {
                name: "ollama-native".to_string(),
                provider_type: "ollama".to_string(),
                model: Some("llama3.2:3b".to_string()),
                ..ProviderProfile::default()
            }],
            ..GailConfig::default()
        };
        assert!(!request_candidate_model_allowed_with_policy(
            &config,
            "ollama",
            Some("qwen2.5-coder:1.5b"),
            false,
        ));
        assert!(request_candidate_model_allowed_with_policy(
            &config,
            "ollama",
            Some("ollama/llama3.2:3b"),
            false,
        ));
    }

    #[test]
    fn request_candidate_model_allowed_can_permit_unconfigured_ollama_model() {
        let config = GailConfig {
            providers: vec![ProviderProfile {
                name: "ollama-native".to_string(),
                provider_type: "ollama".to_string(),
                model: Some("llama3.2:3b".to_string()),
                ..ProviderProfile::default()
            }],
            ..GailConfig::default()
        };
        assert!(request_candidate_model_allowed_with_policy(
            &config,
            "ollama",
            Some("qwen2.5-coder:1.5b"),
            true,
        ));
    }

    #[test]
    fn request_candidate_model_allowed_keeps_non_ollama_requests() {
        let config = GailConfig::default();
        assert!(request_candidate_model_allowed_with_policy(
            &config,
            "openai",
            Some("gpt-5.3-codex"),
            false,
        ));
    }

    #[test]
    fn configured_model_matches_request_for_exact_provider_and_model() {
        let config = GailConfig {
            providers: vec![ProviderProfile {
                name: "trained".to_string(),
                provider_type: "openai".to_string(),
                model: Some("gail-inhouse:latest".to_string()),
                base_url: Some("http://sm00:18081/v1".to_string()),
                ..ProviderProfile::default()
            }],
            ..GailConfig::default()
        };

        assert!(configured_model_matches_request(
            &config,
            "OPENAI",
            Some("GAIL-INHOUSE:LATEST"),
        ));
        assert!(!configured_model_matches_request(
            &config,
            "openai",
            Some("other-model"),
        ));
        assert!(!configured_model_matches_request(
            &config,
            "ollama",
            Some("gail-inhouse:latest"),
        ));
    }

    #[test]
    fn strict_model_policy_rejects_downgrade_and_floor_violations() {
        assert!(violates_strict_model_policy(
            true,
            Some(1.5),
            "qwen2.5-coder:1.5b",
            "qwen2.5-coder:0.5b"
        ));
        assert!(violates_strict_model_policy(
            true,
            Some(7.0),
            "llama3.2:3b",
            "llama3.2:3b"
        ));
        assert!(!violates_strict_model_policy(
            true,
            Some(1.5),
            "qwen2.5-coder:1.5b",
            "qwen2.5-coder:7b"
        ));
    }

    #[test]
    fn transient_backoff_probe_target_keeps_minimum_two_candidates_for_small_waves() {
        assert_eq!(transient_backoff_probe_target_with_config(1, 5, 2), 2,);
    }

    #[test]
    fn transient_backoff_probe_target_never_exceeds_remaining_candidates() {
        assert_eq!(transient_backoff_probe_target_with_config(4, 3, 8), 3,);
    }

    // --- Busy local llama.cpp hosts, ETA fallback and Retry-After ---------

    fn local_llamacpp_profile(name: &str, base_url: &str) -> ProviderProfile {
        ProviderProfile {
            name: name.to_string(),
            provider_type: "openai".to_string(),
            model: Some("qwen3.5:9b".to_string()),
            api_key: Some("llamacpp-local".to_string()),
            base_url: Some(base_url.to_string()),
            source: Some("ansible_llamacpp".to_string()),
            max_concurrent_requests: Some(1),
            ..ProviderProfile::default()
        }
    }

    fn isolated_test_config(temp: &std::path::Path, providers: Vec<ProviderProfile>) -> GailConfig {
        let mut config = GailConfig::default();
        config.storage.metrics_path = temp.join("metrics.json").display().to_string();
        config.storage.adaptive_schema_path = temp.join("adaptive.json").display().to_string();
        config.storage.api_issues_path = temp.join("api_issues.json").display().to_string();
        config.storage.llm_ledger_path = temp.join("llm_ledger.jsonl").display().to_string();
        config.storage.trainer_output_path = temp.join("training").display().to_string();
        config.storage.postgres_dsn = None;
        config.providers = providers;
        config
    }

    fn chat_completion_body(content: &str) -> Value {
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "qwen3.5:9b",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        })
    }

    async fn mount_llamacpp_models(server: &wiremock::MockServer) {
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/models"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(json!({"data": [{"id": "qwen3.5:9b"}]})),
            )
            .mount(server)
            .await;
    }

    /// Set how many of Gail's requests the load tracker shows in flight to
    /// `candidate`, as dispatch would.
    async fn set_gail_in_flight(
        service: &GailService,
        candidate: &ProviderCandidate,
        count: usize,
    ) {
        let mut tracker = service.inner.load_tracker.lock().await;
        if count == 0 {
            tracker
                .candidate_in_flight
                .remove(&candidate.candidate_id());
        } else {
            tracker
                .candidate_in_flight
                .insert(candidate.candidate_id(), count);
        }
    }

    async fn completion_posts(server: &wiremock::MockServer) -> usize {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path().ends_with("/chat/completions"))
            .count()
    }

    fn ranked_with_mode(base_url: &str, health_ok: bool, mode: Option<&str>) -> RankedCandidate {
        RankedCandidate {
            score: 1.0,
            health_ok,
            health_mode: mode.map(str::to_string),
            generation_tokens_per_second: None,
            candidate: ProviderCandidate::from_profile(local_llamacpp_profile("host", base_url)),
        }
    }

    fn eta(useful_ms: f64) -> CandidateDispatchEstimate {
        CandidateDispatchEstimate {
            estimated_completion_ms: useful_ms,
            estimated_useful_completion_ms: useful_ms,
            ..CandidateDispatchEstimate::default()
        }
    }

    fn interactive_request(text: &str) -> CompletionRequest {
        serde_json::from_value(json!({
            "workflow": "general",
            "role": "assistant",
            "include_configured": true,
            "messages": [{"role": "user", "content": text}],
        }))
        .expect("completion request")
    }

    #[test]
    fn busy_health_mode_is_transient_provider_backoff() {
        let busy = ranked_with_mode("http://192.168.1.68:18080/v1", false, Some("busy"));
        assert!(ranked_candidate_is_in_provider_backoff(&busy));
        assert!(
            ranked_candidate_is_transient_backoff(&busy),
            "a host busy with Gail's own work must be eligible for the transient probe"
        );
        let error = ranked_with_mode("http://192.168.1.68:18080/v1", false, Some("error"));
        assert!(!ranked_candidate_is_transient_backoff(&error));
    }

    #[test]
    fn busy_local_llamacpp_health_keeps_recorded_health_and_turns_generic_failures_busy() {
        let healthy = busy_local_llamacpp_health(
            HealthBucket {
                ok: Some(true),
                mode: Some("runtime_completion".to_string()),
                checked_at: Some(1.0),
                latency_ms: Some(900),
                message: Some("ok".to_string()),
            },
            1,
        );
        assert!(healthy.ok);
        assert_eq!(healthy.mode.as_deref(), Some("runtime_completion"));

        for generic in [None, Some("error"), Some("busy")] {
            let health = busy_local_llamacpp_health(
                HealthBucket {
                    ok: Some(false),
                    mode: generic.map(str::to_string),
                    checked_at: Some(1.0),
                    latency_ms: None,
                    message: Some("error sending request".to_string()),
                },
                2,
            );
            assert!(!health.ok);
            assert_eq!(health.mode.as_deref(), Some("busy"), "mode {generic:?}");
        }

        // A never-probed host is busy, not failed.
        let unknown = busy_local_llamacpp_health(HealthBucket::default(), 1);
        assert_eq!(unknown.mode.as_deref(), Some("busy"));

        // A specific failure recorded by a real request is kept.
        let missing = busy_local_llamacpp_health(
            HealthBucket {
                ok: Some(false),
                mode: Some("missing_endpoint".to_string()),
                checked_at: Some(1.0),
                latency_ms: None,
                message: Some("HTTP 404".to_string()),
            },
            1,
        );
        assert_eq!(missing.mode.as_deref(), Some("missing_endpoint"));
    }

    #[test]
    fn health_probe_failure_is_busy_requires_a_full_timeout_with_gail_work_in_flight() {
        let timeout = Duration::from_secs(30);
        let transport_failure = ProviderHealth {
            ok: false,
            status_code: None,
            latency_ms: None,
            message: Some("openai upstream error: error sending request".to_string()),
            mode: Some("error".to_string()),
        };
        assert!(health_probe_failure_is_busy(
            &transport_failure,
            Duration::from_secs(61),
            timeout,
            1
        ));
        // Nothing of Gail's is in flight: the timeout is a real failure.
        assert!(!health_probe_failure_is_busy(
            &transport_failure,
            Duration::from_secs(61),
            timeout,
            0
        ));
        // A fast failure (refused connection) is real even while busy.
        assert!(!health_probe_failure_is_busy(
            &transport_failure,
            Duration::from_millis(600),
            timeout,
            1
        ));
        // An HTTP answer, such as a missing READY marker, is real.
        let http_failure = ProviderHealth {
            status_code: Some(200),
            mode: Some("http".to_string()),
            ..transport_failure.clone()
        };
        assert!(!health_probe_failure_is_busy(
            &http_failure,
            Duration::from_secs(61),
            timeout,
            1
        ));
    }

    #[tokio::test]
    async fn probe_health_does_not_queue_a_completion_probe_behind_gail_work() {
        let server = wiremock::MockServer::start().await;
        mount_llamacpp_models(&server).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(chat_completion_body("READY")),
            )
            .mount(&server)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM01", &server.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());

        set_gail_in_flight(&service, &candidate, 1).await;
        let busy = service.probe_health(&candidate).await;
        assert!(!busy.ok);
        assert_eq!(busy.mode.as_deref(), Some("busy"));
        assert_eq!(
            completion_posts(&server).await,
            0,
            "the readiness completion must not queue behind Gail's own request"
        );
        assert!(
            service
                .inner
                .metrics
                .health_snapshot(candidate.candidate_id().as_str())
                .await
                .checked_at
                .is_none(),
            "a deferred probe must not record health"
        );
        let summaries = service.provider_summaries(true).await;
        assert_eq!(summaries[0]["health"]["mode"], "busy");
        assert_eq!(completion_posts(&server).await, 0);

        set_gail_in_flight(&service, &candidate, 0).await;
        let probed = service.probe_health(&candidate).await;
        assert!(probed.ok, "an idle host is probed as before: {probed:?}");
        assert_eq!(completion_posts(&server).await, 1);
    }

    #[tokio::test]
    async fn probe_timeout_while_gail_dispatches_is_busy_not_error() {
        let server = wiremock::MockServer::start().await;
        mount_llamacpp_models(&server).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_json(chat_completion_body("READY")),
            )
            .mount(&server)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM01", &server.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());

        // Gail dispatches to the host while the probe is queued there.
        let probing = {
            let service = service.clone();
            let candidate = candidate.clone();
            tokio::spawn(async move {
                service
                    .probe_health_within(&candidate, Duration::from_secs(1))
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        set_gail_in_flight(&service, &candidate, 1).await;
        let health = probing.await.expect("probe task");
        assert!(!health.ok);
        assert_eq!(health.mode.as_deref(), Some("busy"));
        let snapshot = service
            .inner
            .metrics
            .health_snapshot(candidate.candidate_id().as_str())
            .await;
        assert!(
            snapshot.checked_at.is_none(),
            "a probe that only measured Gail's queue must not be recorded: {snapshot:?}"
        );

        // The same timeout with nothing of Gail's in flight is still a failure.
        set_gail_in_flight(&service, &candidate, 0).await;
        let health = service
            .probe_health_within(&candidate, Duration::from_secs(1))
            .await;
        assert!(!health.ok);
        assert_eq!(health.mode.as_deref(), Some("error"));
    }

    fn ids(candidates: &[RankedCandidate]) -> Vec<String> {
        candidates
            .iter()
            .map(|item| item.candidate.candidate_id())
            .collect()
    }

    #[test]
    fn wave_dispatch_pool_keeps_healthy_over_budget_candidates_as_fallback() {
        // Production shape: sm01 is inside the budget but its health check
        // failed; sm00 is healthy but its pessimistic ETA is just over the
        // 900 s cap because one request is in flight.
        let sm01 = ranked_with_mode("http://192.168.1.68:18080/v1", false, Some("error"));
        let sm00 = ranked_with_mode("http://192.168.1.66:18080/v1", true, Some("http"));
        let estimates = HashMap::from([
            (sm01.candidate.candidate_id(), eta(283_519.0)),
            (sm00.candidate.candidate_id(), eta(909_250.0)),
        ]);
        let pool = wave_dispatch_pool(&[sm01, sm00.clone()], &estimates, Some(900));
        assert!(pool.remaining.is_empty());
        assert!(!pool.all_over_budget);
        assert_eq!(pool.skipped_over_budget, 1);
        assert_eq!(
            ids(&pool.over_budget_fallback),
            vec![sm00.candidate.candidate_id()],
            "the ETA estimate alone must not discard a healthy candidate"
        );
    }

    #[test]
    fn wave_dispatch_pool_prefers_healthy_candidates_inside_the_budget() {
        let fast = ranked_with_mode("http://192.168.1.68:18080/v1", true, Some("http"));
        let slow = ranked_with_mode("http://192.168.1.60:18080/v1", true, Some("http"));
        let estimates = HashMap::from([
            (fast.candidate.candidate_id(), eta(20_000.0)),
            (slow.candidate.candidate_id(), eta(2_000_000.0)),
        ]);
        let pool = wave_dispatch_pool(&[fast.clone(), slow.clone()], &estimates, Some(900));
        assert!(!pool.all_over_budget);
        assert_eq!(pool.skipped_over_budget, 1);
        assert_eq!(ids(&pool.remaining), vec![fast.candidate.candidate_id()]);
        assert_eq!(
            ids(&pool.over_budget_fallback),
            vec![slow.candidate.candidate_id()]
        );
    }

    #[test]
    fn wave_dispatch_pool_keeps_ranked_fallback_when_every_candidate_is_over_budget() {
        let a = ranked_with_mode("http://192.168.1.66:18080/v1", true, Some("http"));
        let b = ranked_with_mode("http://192.168.1.60:18080/v1", false, Some("error"));
        let estimates = HashMap::from([
            (a.candidate.candidate_id(), eta(1_000_000.0)),
            (b.candidate.candidate_id(), eta(1_000_000.0)),
        ]);
        let pool = wave_dispatch_pool(&[a.clone(), b], &estimates, Some(900));
        assert!(pool.all_over_budget);
        assert_eq!(ids(&pool.remaining), vec![a.candidate.candidate_id()]);
        assert!(pool.over_budget_fallback.is_empty());
    }

    #[test]
    fn wave_dispatch_pool_has_nothing_to_offer_only_when_every_candidate_backs_off() {
        let a = ranked_with_mode("http://192.168.1.66:18080/v1", false, Some("error"));
        let b = ranked_with_mode("http://192.168.1.68:18080/v1", false, Some("busy"));
        let estimates = HashMap::from([
            (a.candidate.candidate_id(), eta(10_000.0)),
            (b.candidate.candidate_id(), eta(2_000_000.0)),
        ]);
        let pool = wave_dispatch_pool(&[a, b], &estimates, Some(900));
        assert!(pool.remaining.is_empty());
        assert!(pool.over_budget_fallback.is_empty());
        assert!(!pool.all_over_budget);

        // Without a timeout cap the ETA never filters.
        let healthy = ranked_with_mode("http://192.168.1.60:18080/v1", true, Some("http"));
        let pool = wave_dispatch_pool(
            &[healthy],
            &HashMap::from([(String::new(), eta(f64::MAX))]),
            None,
        );
        assert_eq!(pool.remaining.len(), 1);
        assert_eq!(pool.skipped_over_budget, 0);
        assert!(!pool.all_over_budget);
    }

    #[test]
    fn adaptive_backoff_retry_after_uses_the_earliest_window_within_bounds() {
        assert_eq!(adaptive_backoff_retry_after_seconds([29.2, 12.1]), Some(13));
        assert_eq!(
            adaptive_backoff_retry_after_seconds([-4.0]),
            Some(ADAPTIVE_BACKOFF_RETRY_AFTER_MIN_SECONDS)
        );
        assert_eq!(
            adaptive_backoff_retry_after_seconds([1_800.0]),
            Some(ADAPTIVE_BACKOFF_RETRY_AFTER_MAX_SECONDS)
        );
        assert_eq!(adaptive_backoff_retry_after_seconds([f64::NAN]), None);
        assert_eq!(adaptive_backoff_retry_after_seconds(Vec::new()), None);

        // Recorded health expires after its TTL; load-derived backoff waits
        // one full TTL because Gail cannot predict when a slot frees.
        assert_eq!(
            backoff_candidate_window_seconds(Some("error"), Some(100.0), 30.0, 110.0),
            20.0
        );
        assert_eq!(
            backoff_candidate_window_seconds(Some("busy"), Some(100.0), 30.0, 200.0),
            30.0
        );
        assert_eq!(
            backoff_candidate_window_seconds(Some("timeout"), None, 30.0, 200.0),
            30.0
        );
    }

    #[tokio::test]
    async fn complete_falls_back_to_healthy_over_budget_candidate_instead_of_503() {
        // sm01 failed its health check (non-transient `error` backoff) and is
        // the only candidate inside the ETA budget; sm00 is healthy but its
        // learned latency puts it over the budget. Gail used to answer 503
        // "all suitable providers are currently in adaptive backoff" without
        // attempting either host.
        let sm01 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&sm01).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(wiremock::ResponseTemplate::new(500))
            .mount(&sm01)
            .await;
        let sm00 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&sm00).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(chat_completion_body("Hello from sm00.")),
            )
            .mount(&sm00)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppSM01", &sm01.uri()),
                local_llamacpp_profile("LlamaCppSM00", &sm00.uri()),
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let sm01_candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        let sm00_candidate = ProviderCandidate::from_profile(service.config().providers[1].clone());
        let metrics = service.metrics();
        metrics
            .record_health(
                &sm01_candidate.summary(None),
                HealthBucket {
                    ok: Some(false),
                    mode: Some("error".to_string()),
                    checked_at: None,
                    latency_ms: None,
                    message: Some("openai upstream error: error sending request".to_string()),
                },
            )
            .await
            .expect("record sm01 health");
        metrics
            .record_health(
                &sm00_candidate.summary(None),
                HealthBucket {
                    ok: Some(true),
                    mode: Some("runtime_completion".to_string()),
                    checked_at: None,
                    latency_ms: Some(120_000),
                    message: Some("ok".to_string()),
                },
            )
            .await
            .expect("record sm00 health");
        // 120 s of learned service time is over the 45 s interactive budget.
        metrics
            .record_result_with_context(
                &sm00_candidate.summary(None),
                "unknown",
                "unclassified",
                "general",
                "assistant",
                None,
                true,
                Some(120_000),
                None,
                0.9,
                None,
            )
            .await
            .expect("record sm00 latency");

        let response = service
            .complete(interactive_request("Say hello."))
            .await
            .expect("Gail must dispatch to the healthy host instead of returning 503");
        assert!(
            response.text.contains("Hello from sm00"),
            "unexpected response: {response:?}"
        );
        assert_eq!(completion_posts(&sm01).await, 0);
        assert_eq!(completion_posts(&sm00).await, 1);
    }

    #[tokio::test]
    async fn automation_keeps_probing_transient_backoff_before_over_budget_fallback() {
        // The over-budget fallback only replaces a 503. When a candidate
        // inside the budget is in transient backoff, automation requests
        // still probe it first, as before.
        let sm01 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&sm01).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(chat_completion_body(r#"{"verdict": "approve"}"#)),
            )
            .mount(&sm01)
            .await;
        let qc00 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&qc00).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(chat_completion_body(r#"{"verdict": "slow"}"#)),
            )
            .mount(&qc00)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppSM01", &sm01.uri()),
                local_llamacpp_profile("LlamaCppQC00", &qc00.uri()),
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let sm01_candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        let qc00_candidate = ProviderCandidate::from_profile(service.config().providers[1].clone());
        let metrics = service.metrics();
        metrics
            .record_health(
                &sm01_candidate.summary(None),
                HealthBucket {
                    ok: Some(false),
                    mode: Some("timeout".to_string()),
                    checked_at: None,
                    latency_ms: None,
                    message: Some("request timed out".to_string()),
                },
            )
            .await
            .expect("record sm01 health");
        metrics
            .record_health(
                &qc00_candidate.summary(None),
                HealthBucket {
                    ok: Some(true),
                    mode: Some("runtime_completion".to_string()),
                    checked_at: None,
                    latency_ms: Some(600_000),
                    message: Some("ok".to_string()),
                },
            )
            .await
            .expect("record qc00 health");
        metrics
            .record_result_with_context(
                &qc00_candidate.summary(None),
                "unknown",
                "unclassified",
                "project_solver",
                "reviewer",
                None,
                true,
                Some(600_000),
                None,
                0.9,
                None,
            )
            .await
            .expect("record qc00 latency");

        let request: CompletionRequest = serde_json::from_value(json!({
            "workflow": "project_solver",
            "role": "reviewer",
            "include_configured": true,
            "messages": [{
                "role": "user",
                "content": "Return only valid JSON with keys: verdict"
            }],
        }))
        .expect("completion request");
        let response = service
            .complete(request)
            .await
            .expect("the transient probe answers");
        assert!(
            response.text.contains("approve"),
            "unexpected response: {response:?}"
        );
        assert_eq!(completion_posts(&sm01).await, 1);
        assert_eq!(completion_posts(&qc00).await, 0);
    }

    #[tokio::test]
    async fn complete_adaptive_backoff_503_carries_retry_after() {
        let sm01 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&sm01).await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM01", &sm01.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        service
            .metrics()
            .record_health(
                &candidate.summary(None),
                HealthBucket {
                    ok: Some(false),
                    mode: Some("error".to_string()),
                    checked_at: None,
                    latency_ms: None,
                    message: Some("openai upstream error: error sending request".to_string()),
                },
            )
            .await
            .expect("record health");

        let error = service
            .complete(interactive_request("Say hello."))
            .await
            .expect_err("every candidate is in non-transient backoff");
        assert!(
            error.to_string().contains("adaptive backoff"),
            "unexpected error: {error}"
        );
        let retry_after = error
            .retry_after_seconds()
            .expect("the 503 must carry a retry hint");
        let local_ttl = local_llamacpp_health_ttl_seconds().ceil() as u64;
        assert!(
            (ADAPTIVE_BACKOFF_RETRY_AFTER_MIN_SECONDS..=local_ttl.max(5)).contains(&retry_after),
            "retry hint {retry_after}s should be the remaining local health window"
        );
        assert_eq!(completion_posts(&sm01).await, 0);
    }

    // ----- Agentic completions: native tool calls through orchestration -----

    fn tool_call(id: &str, arguments: &str) -> Value {
        json!({
            "id": id,
            "type": "function",
            "function": {"name": "lookup", "arguments": arguments}
        })
    }

    fn tool_call_reply(model: &str, call: Value) -> Value {
        json!({
            "id": "chatcmpl-tools",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null, "tool_calls": [call]},
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16}
        })
    }

    async fn chat_request_bodies(server: &wiremock::MockServer) -> Vec<Value> {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path().ends_with("/chat/completions"))
            .filter_map(|request| serde_json::from_slice::<Value>(&request.body).ok())
            // Gail's readiness probe is not part of the exchange under test.
            .filter(|body| !body.to_string().contains("You are a readiness probe"))
            .collect()
    }

    #[tokio::test]
    async fn best_of_n_accepts_empty_content_tool_calls_replies() {
        // Two candidates in one wave both answer with tool calls and no
        // text. Neither may count as an empty failure; the well-formed call
        // wins and is returned verbatim.
        let valid = wiremock::MockServer::start().await;
        mount_llamacpp_models(&valid).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(tool_call_reply(
                    "qwen3.5:9b",
                    tool_call("call_ok", r#"{"query":"gail"}"#),
                )),
            )
            .mount(&valid)
            .await;
        let malformed = wiremock::MockServer::start().await;
        mount_llamacpp_models(&malformed).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(1_500))
                    .set_body_json(tool_call_reply(
                        "qwen3.5:27b",
                        tool_call("call_bad", "{not json"),
                    )),
            )
            .mount(&malformed)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let mut second = local_llamacpp_profile("LlamaCppSecond", &malformed.uri());
        second.model = Some("qwen3.5:27b".to_string());
        let config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppFirst", &valid.uri()),
                second,
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let request: CompletionRequest = serde_json::from_value(json!({
            "workflow": "general",
            "role": "assistant",
            "include_configured": true,
            "selection_mode": "best",
            "max_candidates": 2,
            "messages": [{"role": "user", "content": "Look up gail."}],
            "extensions": {
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                    }
                }],
                "tool_choice": "auto"
            }
        }))
        .expect("completion request");

        let response = service
            .complete(request)
            .await
            .expect("a tool-call reply is a successful completion");

        assert_eq!(response.text, "");
        assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            response.tool_calls,
            Some(vec![tool_call("call_ok", r#"{"query":"gail"}"#)])
        );
        let bodies = chat_request_bodies(&valid).await;
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0]["tools"][0]["function"]["name"], "lookup");
        assert_eq!(bodies[0]["tool_choice"], "auto");
        assert!(
            bodies[0].get("response_format").is_none(),
            "native tools must not force a JSON grammar: {}",
            bodies[0]
        );
    }

    #[tokio::test]
    async fn orchestration_forwards_tool_history_natively() {
        let backend = wiremock::MockServer::start().await;
        mount_llamacpp_models(&backend).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(chat_completion_body("Gail is a gateway.")),
            )
            .mount(&backend)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM00", &backend.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let request: CompletionRequest = serde_json::from_value(json!({
            "workflow": "general",
            "role": "assistant",
            "include_configured": true,
            "messages": [
                {"role": "user", "content": "Look up gail."},
                {"role": "assistant", "content": null, "tool_calls": [tool_call("call_1", r#"{"query":"gail"}"#)]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Gail routes LLM calls."}
            ],
            "extensions": {"tools": [{"type": "function", "function": {"name": "lookup"}}]}
        }))
        .expect("completion request");

        let response = service.complete(request).await.expect("completion");

        assert_eq!(response.text, "Gail is a gateway.");
        assert_eq!(response.tool_calls, None);
        let bodies = chat_request_bodies(&backend).await;
        assert_eq!(bodies.len(), 1);
        let messages = bodies[0]["messages"].as_array().expect("messages");
        let assistant = messages
            .iter()
            .find(|message| message["role"] == "assistant")
            .expect("assistant turn");
        assert_eq!(assistant["content"], Value::Null);
        assert_eq!(assistant["tool_calls"][0]["id"], "call_1");
        let tool = messages
            .iter()
            .find(|message| message["role"] == "tool")
            .expect("tool turn");
        assert_eq!(tool["tool_call_id"], "call_1");
        assert_eq!(tool["content"], "Gail routes LLM calls.");
    }

    // ----- Per-provider workload allow-list -----

    fn solver_request(text: &str, max_candidates: usize) -> CompletionRequest {
        serde_json::from_value(json!({
            "workflow": "project_solver",
            "role": "planner",
            "include_configured": true,
            "max_candidates": max_candidates,
            "messages": [{"role": "user", "content": text}],
        }))
        .expect("completion request")
    }

    fn trading_only_profile(name: &str, base_url: &str) -> ProviderProfile {
        ProviderProfile {
            workloads: Some(vec!["trading".to_string(), "interactive".to_string()]),
            preferred: true,
            weight: 5.0,
            ..local_llamacpp_profile(name, base_url)
        }
    }

    async fn replying_backend(text: &str) -> wiremock::MockServer {
        let server = wiremock::MockServer::start().await;
        mount_llamacpp_models(&server).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(chat_completion_body(text)),
            )
            .mount(&server)
            .await;
        server
    }

    #[test]
    fn workload_labels_match_the_configuration_classes() {
        let labels = [
            WorkloadClass::Interactive,
            WorkloadClass::Solver,
            WorkloadClass::Trading,
        ]
        .map(WorkloadClass::label);
        assert_eq!(labels, crate::config::PROVIDER_WORKLOAD_CLASSES);
    }

    #[tokio::test]
    async fn workload_allow_list_inherits_by_endpoint() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![trading_only_profile(
                "LlamaCppN1SDP",
                "http://192.168.1.80:8080/v1",
            )],
        );
        let service = GailService::new(config).await.expect("service");
        // A request-built profile that only carries the endpoint URL.
        let by_url = ProviderProfile {
            provider_type: "openai".to_string(),
            base_url: Some("http://192.168.1.80:8080/v1/".to_string()),
            ..ProviderProfile::default()
        };
        assert!(!service.profile_allows_workload(&by_url, WorkloadClass::Solver));
        assert!(service.profile_allows_workload(&by_url, WorkloadClass::Trading));
        assert_eq!(
            service.profile_workload_labels(&by_url),
            vec!["interactive", "trading"]
        );
        let elsewhere = ProviderProfile {
            base_url: Some("http://192.168.1.81:8080/v1".to_string()),
            ..by_url
        };
        assert!(service.profile_allows_workload(&elsewhere, WorkloadClass::Solver));
    }

    #[tokio::test]
    async fn workload_allow_list_keeps_auto_routed_solver_work_off_restricted_provider() {
        let n1sdp = replying_backend("from n1sdp").await;
        let qc01 = replying_backend("from qc01").await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![
                trading_only_profile("LlamaCppN1SDP", &n1sdp.uri()),
                local_llamacpp_profile("LlamaCppQC01", &qc01.uri()),
            ],
        );
        let service = GailService::new(config).await.expect("service");

        for _ in 0..3 {
            let response = service
                .complete(solver_request("Plan the code solution.", 2))
                .await
                .expect("solver completion");
            assert!(response.text.contains("qc01"), "{response:?}");
        }
        assert_eq!(completion_posts(&n1sdp).await, 0);
    }

    #[tokio::test]
    async fn workload_allow_list_still_serves_the_classes_it_allows() {
        let n1sdp = replying_backend("from n1sdp").await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![trading_only_profile("LlamaCppN1SDP", &n1sdp.uri())],
        );
        let service = GailService::new(config).await.expect("service");

        let interactive = service
            .complete(interactive_request("Say hello."))
            .await
            .expect("interactive work is allowed");
        assert!(interactive.text.contains("n1sdp"));
        let posts_after_interactive = completion_posts(&n1sdp).await;

        // `gail-auto` keeps its implicit local fallback, so solver work is
        // not refused here; it simply never reaches the restricted host.
        if let Ok(response) = service
            .complete(solver_request("Plan the code solution.", 2))
            .await
        {
            assert!(!response.text.contains("n1sdp"), "{response:?}");
        }
        assert_eq!(completion_posts(&n1sdp).await, posts_after_interactive);
    }

    #[tokio::test]
    async fn workload_allow_list_applies_to_fallback_waves() {
        // qc01 ranks first and fails; the next wave must not fall back to
        // the restricted provider.
        let n1sdp = replying_backend("from n1sdp").await;
        let qc01 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&qc01).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(wiremock::ResponseTemplate::new(500))
            .mount(&qc01)
            .await;
        let temp = tempfile::tempdir().expect("tempdir");
        let mut n1sdp_profile = trading_only_profile("LlamaCppN1SDP", &n1sdp.uri());
        n1sdp_profile.preferred = false;
        n1sdp_profile.weight = 0.0;
        let qc01_profile = ProviderProfile {
            preferred: true,
            weight: 5.0,
            ..local_llamacpp_profile("LlamaCppQC01", &qc01.uri())
        };
        let config = isolated_test_config(temp.path(), vec![qc01_profile, n1sdp_profile]);
        let service = GailService::new(config).await.expect("service");

        let result = service
            .complete(solver_request("Plan the code solution.", 1))
            .await;

        if let Ok(response) = &result {
            assert!(!response.text.contains("n1sdp"), "{response:?}");
        }
        assert!(completion_posts(&qc01).await >= 1);
        assert_eq!(completion_posts(&n1sdp).await, 0);
    }

    #[tokio::test]
    async fn workload_allow_list_applies_to_explicit_model_routes() {
        // A bare model name or alias resolves to one configured profile's
        // endpoint plus the pool serving that model. The restricted replica
        // drops out; an allowed replica serves the request.
        let n1sdp = replying_backend("from n1sdp").await;
        let qc01 = replying_backend("from qc01").await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![
                trading_only_profile("LlamaCppN1SDP", &n1sdp.uri()),
                local_llamacpp_profile("LlamaCppQC01", &qc01.uri()),
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let explicit = |base_url: &str| -> CompletionRequest {
            serde_json::from_value(json!({
                "workflow": "project_solver",
                "role": "planner",
                "preferred_provider": "openai",
                "preferred_model": "qwen3.5:9b",
                "preferred_api_key": "llamacpp-local",
                "base_url": base_url,
                "include_configured": true,
                "selection_mode": "fastest",
                "max_candidates": 2,
                "messages": [{"role": "user", "content": "Plan the code solution."}],
            }))
            .expect("completion request")
        };

        let response = service
            .complete(explicit(&n1sdp.uri()))
            .await
            .expect("an allowed replica serves the model");
        assert!(response.text.contains("qc01"), "{response:?}");
        assert_eq!(completion_posts(&n1sdp).await, 0);

        // With no allowed replica left the request fails clearly.
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![trading_only_profile("LlamaCppN1SDP", &n1sdp.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let error = service
            .complete(explicit(&n1sdp.uri()))
            .await
            .expect_err("restricted-only model must be refused");
        assert!(matches!(error, GailError::BadRequest(_)), "{error}");
        assert!(error.to_string().contains("LlamaCppN1SDP"), "{error}");
        assert_eq!(completion_posts(&n1sdp).await, 0);
    }

    #[tokio::test]
    async fn workload_allow_list_applies_to_direct_completions() {
        let n1sdp = replying_backend(r#"{"action":"hold","confidence":0.5}"#).await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![trading_only_profile("LlamaCppN1SDP", &n1sdp.uri())],
        );
        let service = GailService::new(config).await.expect("service");
        let direct = |workflow: &str, category: Option<&str>| -> ProviderCompletionRequest {
            serde_json::from_value(json!({
                "provider": "openai",
                "model": "qwen3.5:9b",
                "api_key": "llamacpp-local",
                "base_url": n1sdp.uri(),
                "messages": [{"role": "user", "content": "BTC/USDT outlook?"}],
                "workflow": workflow,
                "role": "assistant",
                "request_category": category,
            }))
            .expect("direct request")
        };

        service
            .direct_complete(direct("trading", Some("trading_advisory")))
            .await
            .expect("trading is allowed on the advisor host");
        let posts_after_trading = completion_posts(&n1sdp).await;
        assert!(posts_after_trading >= 1);

        let error = service
            .direct_complete(direct("project_solver", None))
            .await
            .expect_err("solver work must be refused on the advisor host");
        assert!(matches!(error, GailError::BadRequest(_)), "{error}");
        assert!(error.to_string().contains("LlamaCppN1SDP"), "{error}");
        assert_eq!(completion_posts(&n1sdp).await, posts_after_trading);
    }

    // ----- Session affinity -----

    #[test]
    fn session_pick_leads_the_wave_without_growing_it() {
        let candidate = |name: &str, port: u16| {
            ProviderCandidate::from_profile(local_llamacpp_profile(
                name,
                &format!("http://127.0.0.1:{port}/v1"),
            ))
        };
        let wave = vec![candidate("a", 1), candidate("b", 2)];
        let ids = |wave: &[ProviderCandidate]| {
            wave.iter()
                .map(ProviderCandidate::candidate_id)
                .collect::<Vec<_>>()
        };

        let unchanged = prefer_session_candidate(wave.clone(), None);
        assert_eq!(ids(&unchanged), ids(&wave));

        let reordered = prefer_session_candidate(wave.clone(), Some(candidate("b", 2)));
        assert_eq!(
            ids(&reordered),
            vec![wave[1].candidate_id(), wave[0].candidate_id()]
        );

        let replaced = prefer_session_candidate(wave.clone(), Some(candidate("c", 3)));
        assert_eq!(replaced.len(), 2);
        assert_eq!(replaced[0].candidate_id(), candidate("c", 3).candidate_id());
        assert_eq!(replaced[1].candidate_id(), wave[0].candidate_id());
    }

    #[tokio::test]
    async fn turns_of_one_session_stay_on_one_endpoint() {
        let first = replying_backend("from first").await;
        let second = replying_backend("from second").await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppFirst", &first.uri()),
                local_llamacpp_profile("LlamaCppSecond", &second.uri()),
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let session = format!("session-{}", Uuid::new_v4());
        let turn = |text: &str| -> CompletionRequest {
            serde_json::from_value(json!({
                "workflow": "general",
                "role": "assistant",
                "source": "refiner",
                "include_configured": true,
                "max_candidates": 1,
                "messages": [{"role": "user", "content": text}],
                "extensions": {"prompt_cache_key": session}
            }))
            .expect("completion request")
        };

        let opening = service.complete(turn("Turn one.")).await.expect("turn one");
        for text in ["Turn two.", "Turn three.", "Turn four."] {
            let response = service.complete(turn(text)).await.expect("later turn");
            assert_eq!(response.text, opening.text, "the session moved endpoints");
        }
    }

    // ----- Trading replies are returned exactly as sent -----

    #[tokio::test]
    async fn leading_think_block_moves_to_reasoning_except_for_trading() {
        let content = "<think>\nweigh it\n</think>\n\n{\"action\":\"hold\",\"confidence\":0.5}";
        let backend = replying_backend(content).await;
        let temp = tempfile::tempdir().expect("tempdir");
        let config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM00", &backend.uri())],
        );
        let service = GailService::new(config).await.expect("service");

        let advisory: ProviderCompletionRequest = serde_json::from_value(json!({
            "provider": "openai",
            "model": "qwen3.5:9b",
            "api_key": "llamacpp-local",
            "base_url": backend.uri(),
            "messages": [{"role": "user", "content": "BTC/USDT outlook?"}],
            "workflow": "trading",
            "role": "assistant",
            "request_category": "trading_advisory",
            "request_profile": "trading",
            "source": "gail_trading",
        }))
        .expect("advisory request");
        let advice = service
            .direct_complete(advisory)
            .await
            .expect("trading advisory");
        assert_eq!(advice.text, content, "trading text must be unchanged");
        assert_eq!(advice.reasoning_content, None);

        let octobot: CompletionRequest = serde_json::from_value(json!({
            "workflow": "general",
            "role": "assistant",
            "source": "octobot",
            "include_configured": true,
            "messages": [{"role": "user", "content": "BTC/USDT outlook?"}],
        }))
        .expect("octobot request");
        let trading = service.complete(octobot).await.expect("trading completion");
        assert_eq!(trading.text, content, "trading text must be unchanged");
        assert_eq!(trading.reasoning_content, None);

        let interactive = service
            .complete(interactive_request("Should I hold?"))
            .await
            .expect("interactive completion");
        assert_eq!(interactive.text, "{\"action\":\"hold\",\"confidence\":0.5}");
        assert_eq!(interactive.reasoning_content.as_deref(), Some("weigh it"));
    }

    #[test]
    fn native_tools_follow_the_workload_list() {
        let config = GailConfig::default();
        assert_eq!(
            config.orchestration.native_tools_workloads,
            vec!["interactive".to_string(), "solver".to_string()]
        );
    }

    #[tokio::test]
    async fn workload_capabilities_gate_native_features() {
        let temp = tempfile::tempdir().expect("tempdir");
        let opted_in = ProviderProfile {
            native_tools_workloads: Some(vec!["trading".to_string()]),
            ..local_llamacpp_profile("LlamaCppOptIn", "http://192.168.1.90:8080/v1")
        };
        let config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppDefault", "http://192.168.1.91:8080/v1"),
                opted_in,
            ],
        );
        let service = GailService::new(config).await.expect("service");
        let default = service.config().providers[0].clone();
        let opted_in = service.config().providers[1].clone();

        let solver = service.workload_capabilities(&default, WorkloadClass::Solver);
        assert!(solver.native_tools && solver.json_schema && solver.thinking);
        let trading = service.workload_capabilities(&default, WorkloadClass::Trading);
        assert!(!trading.native_tools && !trading.json_schema && !trading.thinking);

        // A provider's own list replaces the default one.
        let trading = service.workload_capabilities(&opted_in, WorkloadClass::Trading);
        assert!(trading.native_tools);
        assert!(!trading.json_schema && !trading.thinking);
        assert!(
            !service
                .workload_capabilities(&opted_in, WorkloadClass::Solver)
                .native_tools
        );
    }

    // ----- Advisor maintenance windows -----

    /// SM01 is named `localhost` and SM00 `127.0.0.1`: two hosts, so a
    /// window on SM01 covers SM01 only. `state` opens a window on SM01
    /// before the service starts.
    async fn maintenance_service(
        sm01: &wiremock::MockServer,
        sm00: &wiremock::MockServer,
        state: Option<crate::advisor_maintenance::WindowState>,
    ) -> (
        GailService,
        crate::advisor_maintenance::AdvisorMaintenance,
        tempfile::TempDir,
    ) {
        let temp = tempfile::tempdir().expect("tempdir");
        let sm01_url = sm01.uri().replace("127.0.0.1", "localhost");
        let mut config = isolated_test_config(
            temp.path(),
            vec![
                local_llamacpp_profile("LlamaCppSM01", &sm01_url),
                local_llamacpp_profile("LlamaCppSM00", &sm00.uri()),
            ],
        );
        config.advisor_maintenance.allowed_endpoints = vec!["LlamaCppSM01".to_string()];
        let registry = crate::advisor_maintenance::AdvisorMaintenance::memory(&config, "serve");
        if let Some(state) = state {
            registry.memory_put_window(crate::advisor_maintenance::test_window(
                "w1",
                "LlamaCppSM01",
                state,
            ));
        }
        let service = GailService::new_with_advisor_maintenance(config, registry.clone())
            .await
            .expect("service");
        (service, registry, temp)
    }

    async fn sm01_health(service: &GailService) -> HealthBucket {
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        service
            .metrics()
            .health_snapshot(&candidate.candidate_id())
            .await
    }

    fn direct_to(base_url: &str) -> ProviderCompletionRequest {
        serde_json::from_value(json!({
            "provider": "openai",
            "model": "qwen3.5:9b",
            "api_key": "llamacpp-local",
            "base_url": base_url,
            "messages": [{"role": "user", "content": "BTC/USDT outlook?"}],
            "workflow": "trading",
            "role": "assistant",
            "request_category": "trading_advisory",
        }))
        .expect("direct request")
    }

    #[tokio::test]
    async fn serve_loads_maintenance_state_before_its_first_routing_decision() {
        let sm01 = replying_backend("Hello from sm01.").await;
        let sm00 = replying_backend("Hello from sm00.").await;
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = isolated_test_config(
            temp.path(),
            vec![local_llamacpp_profile("LlamaCppSM01", &sm01.uri())],
        );
        config.advisor_maintenance.allowed_endpoints = vec!["LlamaCppSM01".to_string()];
        let registry = crate::advisor_maintenance::AdvisorMaintenance::memory(&config, "serve");
        registry.memory_put_window(crate::advisor_maintenance::test_window(
            "w1",
            "LlamaCppSM01",
            crate::advisor_maintenance::WindowState::Absent,
        ));
        assert!(!registry.is_loaded());
        let service = GailService::new_with_advisor_maintenance(config, registry)
            .await
            .expect("service");
        // No sync was awaited by the test: construction loaded the window.
        assert!(service.advisor_maintenance().is_loaded());
        assert_eq!(
            service
                .advisor_maintenance()
                .exclusion_for_profile(&service.config().providers[0])
                .and_then(|excluded| excluded.state),
            Some(crate::advisor_maintenance::WindowState::Absent)
        );
        drop(sm00);
    }

    #[tokio::test]
    async fn gail_auto_routing_skips_an_endpoint_in_maintenance_without_penalty() {
        let sm01 = replying_backend("Hello from sm01.").await;
        let sm00 = replying_backend("Hello from sm00.").await;
        let (service, _registry, _temp) = maintenance_service(
            &sm01,
            &sm00,
            Some(crate::advisor_maintenance::WindowState::Absent),
        )
        .await;
        let response = service
            .complete(interactive_request("Say hello."))
            .await
            .expect("the other advisor answers");
        assert!(response.text.contains("Hello from sm00"), "{response:?}");
        assert!(
            sm01.received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "nothing (not even a health probe) is sent to the held-out host"
        );
        assert!(completion_posts(&sm00).await >= 1);
        assert_eq!(sm01_health(&service).await.ok, None, "no health recorded");
    }

    #[tokio::test]
    async fn teacher_calls_skip_an_endpoint_in_maintenance() {
        let sm01 = replying_backend("Hello from sm01.").await;
        let sm00 = replying_backend("Hello from sm00.").await;
        let (service, _registry, _temp) = maintenance_service(
            &sm01,
            &sm00,
            Some(crate::advisor_maintenance::WindowState::Absent),
        )
        .await;
        let response = crate::teacher_gateway::as_teacher_traffic(
            service.complete(interactive_request("Teach: say hello.")),
        )
        .await
        .expect("the other advisor teaches");
        assert!(response.text.contains("Hello from sm00"), "{response:?}");
        assert_eq!(completion_posts(&sm01).await, 0);
    }

    #[tokio::test]
    async fn direct_calls_to_an_endpoint_in_maintenance_fail_fast_without_penalty() {
        let sm01 = replying_backend(r#"{"action":"hold","confidence":0.5}"#).await;
        let sm00 = replying_backend(r#"{"action":"hold","confidence":0.5}"#).await;
        let (service, _registry, _temp) = maintenance_service(
            &sm01,
            &sm00,
            Some(crate::advisor_maintenance::WindowState::Draining),
        )
        .await;
        let sm01_url = service.config().providers[0].base_url.clone().unwrap();
        let started = std::time::Instant::now();
        let error = service
            .direct_complete(direct_to(&sm01_url))
            .await
            .expect_err("held out");
        assert!(
            crate::advisor_maintenance::is_maintenance_error(&error.to_string()),
            "{error}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "no timeout waited"
        );
        assert_eq!(completion_posts(&sm01).await, 0);
        assert_eq!(sm01_health(&service).await.ok, None, "no health recorded");
        // The other advisor is unaffected.
        service
            .direct_complete(direct_to(&sm00.uri()))
            .await
            .expect("sm00 serves");
    }

    #[tokio::test]
    async fn health_probes_skip_an_endpoint_in_maintenance() {
        let sm01 = replying_backend("ok").await;
        let sm00 = replying_backend("ok").await;
        let (service, _registry, _temp) = maintenance_service(
            &sm01,
            &sm00,
            Some(crate::advisor_maintenance::WindowState::Absent),
        )
        .await;
        let candidate = ProviderCandidate::from_profile(service.config().providers[0].clone());
        let health = service
            .probe_health_within(&candidate, Duration::from_secs(5))
            .await;
        assert!(!health.ok);
        assert_eq!(health.mode.as_deref(), Some("maintenance"));
        let summaries = service.provider_summaries(true).await;
        let sm01_summary = summaries
            .iter()
            .find(|summary| summary["name"] == "LlamaCppSM01")
            .expect("summary");
        assert_eq!(
            sm01_summary["health"]["mode"], "maintenance",
            "{sm01_summary}"
        );
        assert!(
            sm01.received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "nothing is sent to a stopped endpoint"
        );
        assert_eq!(sm01_health(&service).await.ok, None);
    }

    #[tokio::test]
    async fn calls_in_flight_are_counted_for_the_drain() {
        let sm01 = wiremock::MockServer::start().await;
        mount_llamacpp_models(&sm01).await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(chat_completion_body(r#"{"action":"hold"}"#))
                    .set_delay(Duration::from_millis(600)),
            )
            .mount(&sm01)
            .await;
        let sm00 = replying_backend("ok").await;
        let (service, registry, _temp) = maintenance_service(&sm01, &sm00, None).await;
        let sm01_url = service.config().providers[0].base_url.clone().unwrap();
        let call = {
            let service = service.clone();
            tokio::spawn(async move { service.direct_complete(direct_to(&sm01_url)).await })
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while registry.local_in_flight("LlamaCppSM01") == 0 {
            assert!(std::time::Instant::now() < deadline, "call never counted");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(registry.local_in_flight("LlamaCppSM01"), 1);
        call.await.expect("join").expect("served");
        assert_eq!(registry.local_in_flight("LlamaCppSM01"), 0);
    }
}
